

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

        self.spatial_queries = nn.Parameter(
            torch.randn(num_grasps, feature_dim) * 0.01
        )

        self.grasp_mlp = nn.Sequential(
            nn.Linear(feature_dim + transformer_dim + 2, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 5),
        )

        self.conf_head = nn.Sequential(
            nn.Linear(feature_dim + transformer_dim + 2, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, upscaled_embedding, mask_logit, grasp_token_out):
        B, C, H, W = upscaled_embedding.shape
        dtype = upscaled_embedding.dtype

        token = grasp_token_out.view(B, -1)

        # ---------------- FiLM ----------------
        gamma = self.film_gamma(token).view(B, C, 1, 1)
        beta  = self.film_beta(token).view(B, C, 1, 1)
        feat = upscaled_embedding * (1 + gamma) + beta
        feat = self.feat_norm(feat)

        # ---------------- soft mask（关键改动）----------------
        mask_prob = torch.sigmoid(mask_logit)  # [B,1,H,W]
        mask_flat = mask_prob.view(B, 1, -1)

        feat_flat = feat.view(B, C, -1)

        # ---------------- 几何信息 ----------------
        cx_mask, cy_mask, bw, bh = self._mask_geometry(mask_prob, H, W)

        # ---------------- 向量化 anchor 采样（替代 FPS）----------------
        anchor_cx, anchor_cy = self._sample_anchors(mask_prob, H, W)

        # ---------------- attention（稳定版）----------------
        queries = self.spatial_queries.unsqueeze(0).expand(B, -1, -1)

        attn_logits = torch.bmm(queries, feat_flat)  # 不再 float()

        # 用 mask_prob 作为 bias（而不是 -inf）
        attn_logits = attn_logits + (mask_flat.log().clamp(min=-10))

        attn = torch.softmax(attn_logits, dim=-1)

        pooled = torch.bmm(attn, feat_flat.transpose(1, 2))

        # ---------------- 相对位置 ----------------
        bw = bw.clamp(min=0.05)
        bh = bh.clamp(min=0.05)

        rel_x = (anchor_cx - cx_mask.unsqueeze(1)) / bw.unsqueeze(1)
        rel_y = (anchor_cy - cy_mask.unsqueeze(1)) / bh.unsqueeze(1)

        rel_pos = torch.stack([
            rel_x.clamp(-1, 1),
            rel_y.clamp(-1, 1)
        ], dim=-1)

        # ---------------- MLP ----------------
        token_expand = token.unsqueeze(1).expand(B, self.num_grasps, -1)

        mlp_input = torch.cat([pooled, token_expand, rel_pos], dim=-1)

        raw = self.grasp_mlp(mlp_input)

        dx = raw[:, :, 0].tanh() * 0.3
        dy = raw[:, :, 1].tanh() * 0.3

        cx = (anchor_cx + dx * bw.unsqueeze(1)).clamp(0, 1).unsqueeze(-1)
        cy = (anchor_cy + dy * bh.unsqueeze(1)).clamp(0, 1).unsqueeze(-1)

        # ---------------- 旋转（修复）----------------
        cos_r = raw[:, :, 2:3]
        sin_r = raw[:, :, 3:4]

        norm = torch.sqrt(cos_r**2 + sin_r**2 + 1e-6)
        cos_r = cos_r / norm
        sin_r = sin_r / norm

        width = raw[:, :, 4:5].sigmoid()

        # ---------------- confidence（加入位置）----------------
        conf_input = torch.cat([pooled, token_expand, rel_pos], dim=-1)
        conf = self.conf_head(conf_input).sigmoid()

        return torch.cat([cx, cy, cos_r, sin_r, width, conf], dim=-1)

    # ------------------------------------------------------------
    # 向量化 anchor（关键优化）
    # ------------------------------------------------------------
    def _sample_anchors(self, mask_prob, H, W):
        B = mask_prob.shape[0]
        device = mask_prob.device

        mask_flat = mask_prob.view(B, -1)

        # 防止全0
        probs = mask_flat + 1e-6
        probs = probs / probs.sum(dim=-1, keepdim=True)

        idx = torch.multinomial(probs, self.num_grasps, replacement=True)

        y = (idx // W).float() / H
        x = (idx % W).float() / W

        return x, y

    # ------------------------------------------------------------
    # 改进 mask 几何（支持 soft mask）
    # ------------------------------------------------------------
    def _mask_geometry(self, mask, H, W):
        B = mask.shape[0]
        device = mask.device
        dtype = mask.dtype

        y_grid = torch.arange(H, device=device, dtype=dtype) / H
        x_grid = torch.arange(W, device=device, dtype=dtype) / W
        yy, xx = torch.meshgrid(y_grid, x_grid, indexing='ij')

        mass = mask.sum(dim=[2,3]).clamp(min=1e-6)

        cx = (mask * xx).sum(dim=[2,3]) / mass
        cy = (mask * yy).sum(dim=[2,3]) / mass

        # 用方差替代 bbox（更稳定）
        var_x = (mask * (xx - cx[:,None,None])**2).sum(dim=[2,3]) / mass
        var_y = (mask * (yy - cy[:,None,None])**2).sum(dim=[2,3]) / mass

        bw = torch.sqrt(var_x).clamp(min=0.05)
        bh = torch.sqrt(var_y).clamp(min=0.05)

        return cx, cy, bw, bh