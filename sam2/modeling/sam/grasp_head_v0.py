"""
GraspRegressionHead — all fixes applied
========================================

Fix history
-----------
v0  Original — GroupNorm(1,C) before FiLM collapses features to zero.
v1  Added BatchNorm2d + token LayerNorm + film_norm kept → still broken in bf16.
v2  THIS FILE:
      • token normalisation: F.layer_norm cast to fp32 FIRST (bf16 blows up
        on 256-dim sum with std≈3; upcasting fixes it).
      • film_norm: DELETED.  GroupNorm after FiLM erases the modulation.
      • FiLM zero-init: kept (identity at step-0).
      • Attention temperature scaling: kept (÷√C before softmax).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# Debug utility
# ─────────────────────────────────────────────────────────────────────────────

def _dbg(tag: str, t: torch.Tensor, *, warn_zero: float = 1e-3) -> None:
    """One-line tensor stats.  Appends flags for NaN / Inf / collapsed std."""
    if not torch.is_tensor(t):
        print(f"[DBG] {tag}: not a tensor ({type(t)})")
        return
    f = t.detach().float()
    nan = torch.isnan(f).any().item()
    inf = torch.isinf(f).any().item()
    std = f.std().item()
    flags = (" ⚠ NAN" if nan else "") + (" ⚠ INF" if inf else "")
    if std < warn_zero and not nan:
        flags += " ⚠ COLLAPSED"
    print(
        f"[DBG] {tag:48s}"
        f"  shape={list(t.shape)}"
        f"  std={std:.4f}  mean={f.mean():.4f}"
        f"  min={f.min():.4f}  max={f.max():.4f}"
        f"  dtype={t.dtype}{flags}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Module
# ─────────────────────────────────────────────────────────────────────────────

class GraspRegressionHead(nn.Module):

    def __init__(
        self,
        transformer_dim: int = 256,
        feature_dim: int = 32,
        num_grasps: int = 32,
    ) -> None:
        super().__init__()
        self.num_grasps      = num_grasps
        self.transformer_dim = transformer_dim
        self.feature_dim     = feature_dim

        # Fix 1: BatchNorm2d — per-channel stats over (B,H,W).
        # GroupNorm(1,C) computed layer-norm stats that collapsed std≈0.12
        # features to zero.
        self.feat_norm = nn.BatchNorm2d(feature_dim)

        # FiLM projections
        self.film_gamma = nn.Linear(transformer_dim, feature_dim)
        self.film_beta  = nn.Linear(transformer_dim, feature_dim)
        # Fix 2: zero-init → FiLM is identity at step 0
        nn.init.zeros_(self.film_gamma.weight)
        nn.init.zeros_(self.film_gamma.bias)
        nn.init.zeros_(self.film_beta.weight)
        nn.init.zeros_(self.film_beta.bias)

        # Fix 4: NO film_norm after FiLM.
        # GroupNorm after FiLM collapsed modulation signal (std 45 → 0.05).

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
            nn.Linear(feature_dim + transformer_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    # ─────────────────────────────────────────────────────────────────────────

    def forward(
        self,
        upscaled_embedding: torch.Tensor,
        mask_logit:         torch.Tensor,
        grasp_token_out:    torch.Tensor,
        debug: bool = False,
    ) -> torch.Tensor:

        B, C, H, W = upscaled_embedding.shape
        dtype = upscaled_embedding.dtype

        # ── Fix 3: token LayerNorm in fp32 ───────────────────────────────────
        # bfloat16 LayerNorm on a 256-dim vector with std≈3 blows up:
        #   - bfloat16 has only 7 mantissa bits
        #   - summing 256 values (std≈3) accumulates ~30 ULP of rounding error
        #   - variance estimate becomes wildly wrong → output std jumps to 90+
        # Fix: upcast to fp32 before F.layer_norm, cast result back to dtype.
        # F.layer_norm with no weight/bias args uses weight=1, bias=0 (identity
        # affine), which is what we want — just normalise the scale.
        token_raw = grasp_token_out.view(B, -1)
        token = F.layer_norm(
            token_raw.float(),
            normalized_shape=[self.transformer_dim],
        ).to(dtype)

        debug=True
        if debug:
            _dbg("token_raw                         ", token_raw)
            _dbg("token  [target std ≈ 1.0]         ", token)

        # ── spatial feature norm ──────────────────────────────────────────────
        feat = self.feat_norm(upscaled_embedding)

        if debug:
            _dbg("upscaled_embedding                ", upscaled_embedding)
            _dbg("feat   after BN2d [target ≈ 1.0] ", feat)

        # ── FiLM ─────────────────────────────────────────────────────────────
        gamma = self.film_gamma(token).view(B, C, 1, 1)
        beta  = self.film_beta(token).view(B, C, 1, 1)
        feat  = feat * (1.0 + gamma) + beta
        # NO post-FiLM GroupNorm — it would erase the modulation.

        if debug:
            _dbg("gamma                             ", gamma)
            _dbg("beta                              ", beta)
            _dbg("feat   after FiLM                 ", feat)

        # ── mask ──────────────────────────────────────────────────────────────
        mask_binary = (mask_logit.squeeze(1) > 0).to(dtype).detach()
        mask_flat   = mask_binary.view(B, 1, -1)
        feat_flat   = feat.view(B, C, -1)

        if debug:
            fg_pct = mask_binary.float().mean().item() * 100
            _dbg("mask_binary                       ", mask_binary)
            print(f"[DBG] {'fg_ratio':48s}  {fg_pct:.2f}%")

        cx_mask, cy_mask, bw, bh = self._mask_geometry(mask_binary, H, W)
        anchor_cx, anchor_cy = self._sample_anchors_from_mask(
            mask_binary, H, W, self.num_grasps
        )

        if debug:
            _dbg("anchor_cx                         ", anchor_cx)
            _dbg("anchor_cy                         ", anchor_cy)

        # ── Fix 5: temperature-scaled attention ───────────────────────────────
        scale   = float(C) ** 0.5
        queries = self.spatial_queries.unsqueeze(0).expand(B, -1, -1)

        attn_logits = (
            torch.bmm(queries.float(), feat_flat.float()) / scale
        )
        attn_logits = attn_logits.masked_fill(
            mask_flat.float() < 0.5, float('-inf')
        )
        attn   = torch.softmax(attn_logits, dim=-1)
        attn   = torch.nan_to_num(attn, nan=0.0).to(dtype)
        pooled = torch.bmm(attn, feat_flat.transpose(1, 2))

        if debug:
            _dbg("attn_logits (post-mask)           ", attn_logits)
            _dbg("attn                              ", attn)
            _dbg("pooled     [target std > 0]       ", pooled)

        # ── relative positions ────────────────────────────────────────────────
        rel_x = (anchor_cx - cx_mask.unsqueeze(1)) / bw.unsqueeze(1).clamp(min=1e-4)
        rel_y = (anchor_cy - cy_mask.unsqueeze(1)) / bh.unsqueeze(1).clamp(min=1e-4)
        rel_pos = torch.stack(
            [rel_x.clamp(-1, 1), rel_y.clamp(-1, 1)], dim=-1
        ).to(dtype)

        # ── MLP ───────────────────────────────────────────────────────────────
        token_expand = token.unsqueeze(1).expand(B, self.num_grasps, -1)
        mlp_input    = torch.nan_to_num(
            torch.cat([pooled, token_expand, rel_pos], dim=-1), nan=0.0
        )

        if debug:
            _dbg("token_expand [target std ≈ 1]     ", token_expand)
            _dbg("mlp_input    [target std ≈ 1-2]   ", mlp_input)

        raw = self.grasp_mlp(mlp_input)

        if debug:
            _dbg("raw (grasp_mlp)                   ", raw)

        # ── decode ────────────────────────────────────────────────────────────
        dx    = raw[:, :, 0].tanh() * 0.2
        dy    = raw[:, :, 1].tanh() * 0.2
        cx    = (anchor_cx + dx * bw.unsqueeze(1)).clamp(0, 1).unsqueeze(-1)
        cy    = (anchor_cy + dy * bh.unsqueeze(1)).clamp(0, 1).unsqueeze(-1)
        cos_r = raw[:, :, 2:3].tanh()
        sin_r = raw[:, :, 3:4].tanh()
        width = raw[:, :, 4:5].sigmoid()

        conf_input = torch.nan_to_num(
            torch.cat([pooled, token_expand], dim=-1), nan=0.0
        )
        conf = self.conf_head(conf_input).sigmoid()

        if debug:
            _dbg("cx                                ", cx)
            _dbg("cy                                ", cy)
            _dbg("cos_r  [should vary; target std>0]", cos_r)
            _dbg("sin_r  [should vary; target std>0]", sin_r)
            _dbg("width  [should vary; target std>0]", width)
            _dbg("conf   [should vary; target std>0]", conf)

        output = torch.cat([cx, cy, cos_r, sin_r, width, conf], dim=-1)
        if debug:
            _dbg("OUTPUT (B, num_grasps, 6)         ", output)

        return output

    # ─────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _sample_anchors_from_mask(self, mask_binary, H, W, N):
        B, device, dtype = mask_binary.shape[0], mask_binary.device, mask_binary.dtype
        anchor_cx = torch.zeros(B, N, device=device, dtype=dtype)
        anchor_cy = torch.zeros(B, N, device=device, dtype=dtype)
        for b in range(B):
            fg = mask_binary[b].nonzero()
            if fg.shape[0] == 0:
                anchor_cx[b] = anchor_cy[b] = 0.5
                continue
            if fg.shape[0] >= N:
                idx     = self._farthest_point_sample(fg.float(), N)
                sampled = fg[idx]
            else:
                sampled = fg.repeat(N // fg.shape[0] + 1, 1)[:N]
            anchor_cy[b] = sampled[:, 0].to(dtype) / H
            anchor_cx[b] = sampled[:, 1].to(dtype) / W
        return anchor_cx, anchor_cy

    def _farthest_point_sample(self, points, n):
        N, device = points.shape[0], points.device
        idxs  = torch.zeros(n, dtype=torch.long, device=device)
        dists = torch.full((N,), float('inf'), device=device)
        cur   = torch.randint(0, N, (1,), device=device).item()
        for i in range(n):
            idxs[i] = cur
            dists   = torch.min(dists, ((points - points[cur:cur+1]) ** 2).sum(1))
            cur     = torch.argmax(dists).item()
        return idxs

    @torch.no_grad()
    def _mask_geometry(self, mask_binary, H, W):
        device, dtype = mask_binary.device, mask_binary.dtype
        yg = torch.arange(H, device=device, dtype=dtype) / H
        xg = torch.arange(W, device=device, dtype=dtype) / W
        yy, xx = torch.meshgrid(yg, xg, indexing='ij')
        tot = mask_binary.sum(dim=[1, 2]).clamp(min=1e-6)
        cx  = (mask_binary * xx).sum(dim=[1, 2]) / tot
        cy  = (mask_binary * yy).sum(dim=[1, 2]) / tot
        px  = mask_binary.sum(dim=1)
        py  = mask_binary.sum(dim=2)
        xi  = torch.arange(W, device=device, dtype=dtype)
        yi  = torch.arange(H, device=device, dtype=dtype)
        x_min = torch.where(px > 0, xi, xi.new_tensor(float(W))).min(1)[0]
        x_max = torch.where(px > 0, xi, xi.new_tensor(-1.0)     ).max(1)[0]
        y_min = torch.where(py > 0, yi, yi.new_tensor(float(H))).min(1)[0]
        y_max = torch.where(py > 0, yi, yi.new_tensor(-1.0)     ).max(1)[0]
        return cx, cy, (x_max - x_min + 1) / W, (y_max - y_min + 1) / H
