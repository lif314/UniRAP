import torch
from torch import nn

class GeometricBBoxHead(nn.Module):
    def __init__(self, transformer_dim=256, feature_dim=32, use_residual=False):
        super().__init__()

        self.use_residual = use_residual
        # FiLM：token 只在这里用
        self.film_gamma = nn.Linear(transformer_dim, feature_dim)
        self.film_beta  = nn.Linear(transformer_dim, feature_dim)

        # 残差 MLP：只用 pooled_feat
        self.residual_mlp = nn.Sequential(
            nn.Linear(feature_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 4),
        )
        nn.init.zeros_(self.residual_mlp[-1].weight)
        nn.init.zeros_(self.residual_mlp[-1].bias)

    def forward(self, upscaled_embedding, mask_logit, bbox_token):
        B, C, H, W = upscaled_embedding.shape
        bbox_token = bbox_token.view(B, -1)

        # 1. 几何 bbox
        geo_bbox = self._mask_to_bbox(mask_logit)

        if not self.use_residual:
            return geo_bbox.clamp(0, 1)

        # 2. token 只做 FiLM 调制
        gamma = self.film_gamma(bbox_token).view(B, C, 1, 1)
        beta  = self.film_beta(bbox_token).view(B, C, 1, 1)
        modulated = upscaled_embedding * (1 + gamma) + beta

        # 3. mask 池化
        mask_w = (mask_logit > 0.5).to(upscaled_embedding.dtype)
        pooled = (modulated * mask_w).view(B, C, -1).sum(-1) / \
                (mask_w.view(B, 1, -1).sum(-1) + 1e-6)

        # 4. 残差
        residual = self.residual_mlp(pooled) * 0.001
        return (geo_bbox + residual).clamp(0, 1)

    @torch.no_grad()
    def _mask_to_bbox(self, mask_logit):
        """
        向量化：从 mask logit 提取精确外接矩形
        mask_logit: [B, 1, H, W]
        returns: [B, 4] (cx, cy, w, h) in [0, 1]
        """
        B, _, H, W = mask_logit.shape
        device = mask_logit.device

        mask = (mask_logit.squeeze(1) > 0).float()  # [B, H, W]

        # 沿 x/y 轴投影
        proj_y = mask.sum(dim=2)  # [B, H]  每行有多少前景
        proj_x = mask.sum(dim=1)  # [B, W]  每列有多少前景

        # 找到有前景的最小/最大索引
        y_idx = torch.arange(H, device=device).float()  # [H]
        x_idx = torch.arange(W, device=device).float()  # [W]

        # 用 mask 过滤：无前景的行/列设为极值
        has_y = (proj_y > 0)  # [B, H]
        has_x = (proj_x > 0)  # [B, W]

        # 最小值：无前景位置填 H 或 W（大数），取 min 时被忽略
        y_min = torch.where(has_y, y_idx.unsqueeze(0), torch.tensor(float(H), device=device)).min(dim=1)[0]
        y_max = torch.where(has_y, y_idx.unsqueeze(0), torch.tensor(-1.0, device=device)).max(dim=1)[0]
        x_min = torch.where(has_x, x_idx.unsqueeze(0), torch.tensor(float(W), device=device)).min(dim=1)[0]
        x_max = torch.where(has_x, x_idx.unsqueeze(0), torch.tensor(-1.0, device=device)).max(dim=1)[0]

        # 归一化
        cx = (x_min + x_max + 1) / (2 * W)
        cy = (y_min + y_max + 1) / (2 * H)
        w  = (x_max - x_min + 1) / W
        h  = (y_max - y_min + 1) / H

        # 处理无前景的情况
        no_mask = (mask.sum(dim=[1, 2]) < 1)
        cx = torch.where(no_mask, torch.tensor(0.5, device=device), cx)
        cy = torch.where(no_mask, torch.tensor(0.5, device=device), cy)
        w  = torch.where(no_mask, torch.tensor(0.0, device=device), w)
        h  = torch.where(no_mask, torch.tensor(0.0, device=device), h)

        return torch.stack([cx, cy, w, h], dim=-1)  # [B, 4]
