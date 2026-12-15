import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from sam2.modeling.sam2_utils import LayerNorm2d


class GraspRegressionHead(nn.Module):
    def __init__(self, transformer_dim=256, feature_dim=32, num_grasps=32):
        super().__init__()
        self.num_grasps = num_grasps

        self.film_gamma = nn.Linear(transformer_dim, feature_dim)
        self.film_beta  = nn.Linear(transformer_dim, feature_dim)

        self.feat_norm = LayerNorm2d(feature_dim)

        self.spatial_queries = nn.Parameter(torch.randn(num_grasps, feature_dim) * 0.01)

        self.grasp_mlp = nn.Sequential(
            nn.Linear(feature_dim + transformer_dim + 2, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 5),
        )

        self.conf_head = nn.Sequential(
            nn.Linear(feature_dim + transformer_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, upscaled_embedding, mask_logit, grasp_token_out):
        B, C, H, W = upscaled_embedding.shape
        device = upscaled_embedding.device
        dtype = upscaled_embedding.dtype
        token = grasp_token_out.view(B, -1)

        # FiLM
        gamma = self.film_gamma(token).view(B, C, 1, 1)
        beta  = self.film_beta(token).view(B, C, 1, 1)
        feat = upscaled_embedding * (1 + gamma) + beta

        feat = self.feat_norm(feat)

        # Mask
        mask_binary = (mask_logit.squeeze(1) > 0).to(dtype).detach()
        mask_flat = mask_binary.view(B, 1, -1)
        feat_flat = feat.view(B, C, -1)

        cx_mask, cy_mask, bw, bh = self._mask_geometry(mask_binary, H, W)

        anchor_cx, anchor_cy = self._sample_anchors_from_mask(
            mask_binary, H, W, self.num_grasps
        )

        queries = self.spatial_queries.unsqueeze(0).expand(B, -1, -1)
        attn_logits = torch.bmm(queries.float(), feat_flat.float())

        attn_logits = attn_logits.masked_fill(mask_flat.float() < 0.5, float('-inf'))
        attn = torch.softmax(attn_logits, dim=-1)

        attn = torch.nan_to_num(attn, nan=0.0).to(dtype)

        pooled = torch.bmm(attn, feat_flat.transpose(1, 2))

        rel_x = (anchor_cx - cx_mask.unsqueeze(1)) / bw.unsqueeze(1).clamp(min=1e-4)
        rel_y = (anchor_cy - cy_mask.unsqueeze(1)) / bh.unsqueeze(1).clamp(min=1e-4)
        rel_pos = torch.stack([
            rel_x.clamp(-1, 1),
            rel_y.clamp(-1, 1)
        ], dim=-1).to(dtype)


        token_expand = token.unsqueeze(1).expand(B, self.num_grasps, -1)
        mlp_input = torch.cat([pooled, token_expand, rel_pos], dim=-1)

        mlp_input = torch.nan_to_num(mlp_input, nan=0.0)

        raw = self.grasp_mlp(mlp_input)

        dx = raw[:, :, 0].tanh() * 0.2
        dy = raw[:, :, 1].tanh() * 0.2

        cx = (anchor_cx + dx * bw.unsqueeze(1)).clamp(0, 1).unsqueeze(-1)
        cy = (anchor_cy + dy * bh.unsqueeze(1)).clamp(0, 1).unsqueeze(-1)

        cos_r = raw[:, :, 2:3].tanh()
        sin_r = raw[:, :, 3:4].tanh()
        width = raw[:, :, 4:5].sigmoid()

        conf_input = torch.cat([pooled, token_expand], dim=-1)
        conf_input = torch.nan_to_num(conf_input, nan=0.0)
        conf = self.conf_head(conf_input).sigmoid()

        return torch.cat([cx, cy, cos_r, sin_r, width, conf], dim=-1)

    @torch.no_grad()
    def _sample_anchors_from_mask(self, mask_binary, H, W, N):
        """
        在 mask 前景区域均匀采样 N 个锚点
        返回归一化坐标 [B, N], [B, N]
        """
        B = mask_binary.shape[0]
        device = mask_binary.device
        dtype = mask_binary.dtype

        anchor_cx = torch.zeros(B, N, device=device, dtype=dtype)
        anchor_cy = torch.zeros(B, N, device=device, dtype=dtype)

        for b in range(B):
            fg_coords = mask_binary[b].nonzero()  # [n_fg, 2] (y, x)

            if fg_coords.shape[0] == 0:
                # 没有前景，均匀分布在图像中心
                anchor_cx[b] = 0.5
                anchor_cy[b] = 0.5
                continue

            if fg_coords.shape[0] >= N:
                # FPS 式均匀采样
                indices = self._farthest_point_sample(fg_coords.float(), N)
                sampled = fg_coords[indices]
            else:
                # 前景像素不够，重复采样
                repeat = N // fg_coords.shape[0] + 1
                sampled = fg_coords.repeat(repeat, 1)[:N]

            anchor_cy[b] = sampled[:, 0].to(dtype) / H
            anchor_cx[b] = sampled[:, 1].to(dtype) / W

        return anchor_cx, anchor_cy  # [B, N], [B, N]

    @staticmethod
    def _farthest_point_sample(points, n_samples):
        """
        最远点采样，保证锚点分布均匀
        points: [N_total, 2]
        返回: [n_samples] indices
        """
        N = points.shape[0]
        device = points.device

        indices = torch.zeros(n_samples, dtype=torch.long, device=device)
        distances = torch.full((N,), float('inf'), device=device)

        # 从随机点开始
        idx = torch.randint(0, N, (1,), device=device).item()

        for i in range(n_samples):
            indices[i] = idx
            dist = torch.sum((points - points[idx:idx+1]) ** 2, dim=1)
            distances = torch.min(distances, dist)
            idx = torch.argmax(distances).item()

        return indices

    @torch.no_grad()
    def _mask_geometry(self, mask_binary, H, W):
        B = mask_binary.shape[0]
        device = mask_binary.device
        dtype = mask_binary.dtype

        y_grid = torch.arange(H, device=device).to(dtype) / H
        x_grid = torch.arange(W, device=device).to(dtype) / W
        yy, xx = torch.meshgrid(y_grid, x_grid, indexing='ij')

        total = mask_binary.sum(dim=[1, 2]).clamp(min=1e-6)
        cx = (mask_binary * xx).sum(dim=[1, 2]) / total
        cy = (mask_binary * yy).sum(dim=[1, 2]) / total

        proj_x = mask_binary.sum(dim=1)
        proj_y = mask_binary.sum(dim=2)
        x_idx = torch.arange(W, device=device).to(dtype)
        y_idx = torch.arange(H, device=device).to(dtype)

        has_x = (proj_x > 0)
        has_y = (proj_y > 0)
        x_min = torch.where(has_x, x_idx, x_idx.new_tensor(float(W))).min(dim=1)[0]
        x_max = torch.where(has_x, x_idx, x_idx.new_tensor(-1.0)).max(dim=1)[0]
        y_min = torch.where(has_y, y_idx, y_idx.new_tensor(float(H))).min(dim=1)[0]
        y_max = torch.where(has_y, y_idx, y_idx.new_tensor(-1.0)).max(dim=1)[0]

        bw = (x_max - x_min + 1) / W
        bh = (y_max - y_min + 1) / H

        return cx, cy, bw, bh