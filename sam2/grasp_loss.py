import torch
import torch.nn.functional as F


def grasp_heatmap_loss(grasp_pred, gt_grasp, mask_binary,
                       w_angle=2.0, w_width=1.0):
    """
    Args:
        grasp_pred:  [B, 4, H, W]  网络输出 (pos, cos2θ, sin2θ, width)
                     cos/sin 是 tanh 输出，值域 (-1, 1)，非单位向量
        gt_grasp:    [B, 4, H, W]  热图真值 (pos, cos2θ, sin2θ, width)
                     gt cos/sin 是单位向量（由 np.cos/sin 生成）
        mask_binary: [B, H, W]     前景 mask
    """
    pred_pos, pred_cos, pred_sin, pred_w = grasp_pred.unbind(dim=1)  # 各 [B, H, W]
    gt_pos,   gt_cos,  gt_sin,  gt_w   = gt_grasp.unbind(dim=1)



    m      = mask_binary.bool()           # [B, H, W]
    a_mask = (gt_pos > 0.01) & m         # [B, H, W]

    print(f"  gt_pos  : max={gt_pos.max():.4f} min={gt_pos.min():.4f} "
          f"mean={gt_pos.mean():.4f}")
    print(f"  pred_pos: max={pred_pos.max():.4f} min={pred_pos.min():.4f} "
          f"mean={pred_pos.mean():.4f}")
    print(f"  gt_pos in mask: max={gt_pos[m].max():.4f} "
          f"unique_vals={gt_pos[m].unique()[:5]}")

    # ── pos loss：mask 内所有像素 BCE ─────────────────────────────────────
    if m.sum() > 0:
        l_pos = F.mse_loss(pred_pos[m], gt_pos[m])
    else:
        l_pos = grasp_pred.sum() * 0.0

    # ── angle loss：pred 是 tanh 非单位向量，需除以模长做 cosine distance ──
    if a_mask.sum() > 0:
        pc = pred_cos[a_mask]   # [N]
        ps = pred_sin[a_mask]   # [N]
        gc = gt_cos  [a_mask]   # [N]  单位向量
        gs = gt_sin  [a_mask]   # [N]  单位向量

        # pred 模长归一化，eps 防止除零
        pred_norm = torch.sqrt(pc ** 2 + ps ** 2 + 1e-6)
        cos_sim   = (pc * gc + ps * gs) / pred_norm   # cosine similarity

        # clamp 防止数值误差导致 cos_sim > 1
        l_angle = (1.0 - cos_sim.clamp(-1.0, 1.0)).mean()

        l_width = F.smooth_l1_loss(pred_w[a_mask], gt_w[a_mask])
    else:
        l_angle = grasp_pred.sum() * 0.0
        l_width = grasp_pred.sum() * 0.0

    loss = l_pos + w_angle * l_angle + w_width * l_width

    return loss, {
        'l_pos':   l_pos.item(),
        'l_angle': l_angle.item(),
        'l_width': l_width.item(),
        'n_pos':   m.sum().item(),       # 用于诊断 mask 是否正常
        'n_angle': a_mask.sum().item(),  # 用于诊断 GT 是否正常
    }

def grasp_regression_loss_v0(pred, gt, gt_valid):
            B = pred.shape[0]
            total_loss = torch.tensor(0.0, device=pred.device)
            count = 0

            for b in range(B):
                valid = gt_valid[b] > 0.1
                g = gt[b][valid].float()
                n_gt = g.shape[0]
                p = pred[b].float()

                if p.isnan().any():
                    continue

                if n_gt < 1:
                    total_loss = total_loss + F.mse_loss(
                        p[:, 5], torch.zeros(p.shape[0], device=pred.device)
                    )
                    count += 1
                    continue

                with torch.no_grad():
                    cost_xy = torch.cdist(p[:, :2], g[:, :2], p=1)
                    cos_sim = (p[:, 2:3] @ g[:, 2:3].T + p[:, 3:4] @ g[:, 3:4].T).clamp(-1, 1)
                    cost_angle = 1 - cos_sim
                    cost_w = torch.cdist(p[:, 4:5], g[:, 4:5], p=1)

                    cost = 2.0 * cost_xy + cost_angle + 0.5 * cost_w
                    cost = torch.nan_to_num(cost, nan=1e4)
                    min_cost, min_idx = cost.min(dim=1)
                    is_matched = min_cost < 1.0

                matched_gt = g[min_idx]

                if is_matched.sum() > 0:
                    mp = p[is_matched]
                    mg = matched_gt[is_matched]

                    l_xy  = F.smooth_l1_loss(mp[:, :2], mg[:, :2])
                    l_cos = F.smooth_l1_loss(mp[:, 2], mg[:, 2])
                    l_sin = F.smooth_l1_loss(mp[:, 3], mg[:, 3])
                    l_w   = F.smooth_l1_loss(mp[:, 4], mg[:, 4])
                    l_conf_pos = F.mse_loss(mp[:, 5], torch.ones(mp.shape[0], device=pred.device))

                    l_reg = l_xy + 2.0 * (l_cos + l_sin) + l_w + l_conf_pos
                else:
                    l_reg = torch.tensor(0.0, device=pred.device)

                if (~is_matched).sum() > 0:
                    l_conf_neg = F.mse_loss(
                        p[~is_matched, 5],
                        torch.zeros((~is_matched).sum(), device=pred.device)
                    )
                else:
                    l_conf_neg = torch.tensor(0.0, device=pred.device)

                sample_loss = l_reg + l_conf_neg
                if sample_loss.isnan():
                    continue

                total_loss = total_loss + sample_loss
                count += 1

            return total_loss / max(count, 1)

# 全部替换 BCE → MSE
def grasp_regression_loss_v1(pred, gt, gt_valid):
    B = pred.shape[0]
    total_loss = torch.tensor(0.0, device=pred.device)
    count = 0

    for b in range(B):
        valid = gt_valid[b] > 0.1
        g = gt[b][valid].float()
        n_gt = g.shape[0]
        p = pred[b].float()

        if p.isnan().any():
            continue

        if n_gt < 1:
            total_loss = total_loss + F.mse_loss(
                p[:, 5], torch.zeros(p.shape[0], device=pred.device)
            )
            count += 1
            continue

        with torch.no_grad():
            cost_xy = torch.cdist(p[:, :2], g[:, :2], p=1)
            cos_sim = (p[:, 2:3] @ g[:, 2:3].T + p[:, 3:4] @ g[:, 3:4].T).clamp(-1, 1)
            cost_angle = 1 - cos_sim
            cost_w = torch.cdist(p[:, 4:5], g[:, 4:5], p=1)

            cost = 2.0 * cost_xy + cost_angle + 0.5 * cost_w
            cost = torch.nan_to_num(cost, nan=1e4)
            min_cost, min_idx = cost.min(dim=1)
            threshold = min_cost.median() + 0.5
            # is_matched = min_cost < 1.0
            is_matched = min_cost < threshold

        matched_gt = g[min_idx]

        if is_matched.sum() > 0:
            mp = p[is_matched]
            mg = matched_gt[is_matched]

            l_xy  = F.smooth_l1_loss(mp[:, :2], mg[:, :2])
            l_cos = F.smooth_l1_loss(mp[:, 2], mg[:, 2])
            l_sin = F.smooth_l1_loss(mp[:, 3], mg[:, 3])
            l_w   = F.smooth_l1_loss(mp[:, 4], mg[:, 4])
            l_conf_pos = F.mse_loss(mp[:, 5], torch.ones(mp.shape[0], device=pred.device))

            l_reg = l_xy + 2.0 * (l_cos + l_sin) + l_w + l_conf_pos
        else:
            l_reg = torch.tensor(0.0, device=pred.device)

        if (~is_matched).sum() > 0:
            l_conf_neg = F.mse_loss(
                p[~is_matched, 5],
                torch.zeros((~is_matched).sum(), device=pred.device)
            )
        else:
            l_conf_neg = torch.tensor(0.0, device=pred.device)

        sample_loss = l_reg + l_conf_neg
        if sample_loss.isnan():
            continue

        total_loss = total_loss + sample_loss
        count += 1

    return total_loss / max(count, 1)

def grasp_regression_loss_v2(pred, gt, gt_valid):
    B = pred.shape[0]
    total_loss = torch.tensor(0.0, device=pred.device)
    count = 0

    for b in range(B):
        valid = gt_valid[b] > 0.1
        g = gt[b][valid].float()           # [n_gt, 6]
        p = pred[b].float()                # [N_pred, 6]

        if p.isnan().any():
            continue

        if g.shape[0] < 1:
            # 空 mask：全部打负样本
            total_loss = total_loss + F.binary_cross_entropy(
                p[:, 5], torch.zeros(p.shape[0], device=pred.device)
            )
            count += 1
            continue

        # ── 匹配：固定阈值，避免自适应阈值的不稳定性 ──────────────────────
        with torch.no_grad():
            cost_xy    = torch.cdist(p[:, :2], g[:, :2], p=1)           # [N, n_gt]
            cos_sim    = (p[:, 2:3] @ g[:, 2:3].T
                          + p[:, 3:4] @ g[:, 3:4].T).clamp(-1, 1)
            cost_angle = 1 - cos_sim
            cost_w     = torch.cdist(p[:, 4:5], g[:, 4:5], p=1)

            cost = 2.0 * cost_xy + cost_angle + 0.5 * cost_w
            cost = torch.nan_to_num(cost, nan=1e4)

            min_cost, min_idx = cost.min(dim=1)                          # [N]
            is_matched = min_cost < 1.0                                  # 固定阈值

        matched_gt = g[min_idx]                                          # [N, 6]

        # ── 正样本 loss ────────────────────────────────────────────────────
        if is_matched.sum() > 0:
            mp = p[is_matched]
            mg = matched_gt[is_matched]

            l_xy = F.smooth_l1_loss(mp[:, :2], mg[:, :2])

            # cos(2θ)/sin(2θ) cosine distance
            l_angle = (1 - (mp[:, 2] * mg[:, 2] + mp[:, 3] * mg[:, 3])).mean()

            l_w = F.smooth_l1_loss(mp[:, 4], mg[:, 4])

            # BCE 替代 MSE，sigmoid 饱和区梯度更强
            l_conf_pos = F.binary_cross_entropy(
                mp[:, 5], torch.ones(mp.shape[0], device=pred.device)
            )
            l_reg = l_xy + 2.0 * l_angle + l_w + l_conf_pos
        else:
            l_reg = torch.tensor(0.0, device=pred.device)

        # ── 负样本 loss（加权平衡正负比例）────────────────────────────────
        if (~is_matched).sum() > 0:
            n_pos = max(is_matched.sum().item(), 1)
            n_neg = (~is_matched).sum().item()
            neg_weight = min(n_pos / n_neg, 1.0)                        # 降权负样本
            l_conf_neg = F.binary_cross_entropy(
                p[~is_matched, 5],
                torch.zeros((~is_matched).sum(), device=pred.device),
                weight=torch.full(((~is_matched).sum(),), neg_weight, device=pred.device)
            )
        else:
            l_conf_neg = torch.tensor(0.0, device=pred.device)

        sample_loss = l_reg + l_conf_neg
        if sample_loss.isnan():
            continue

        total_loss = total_loss + sample_loss
        count += 1

    return total_loss / max(count, 1)

from scipy.optimize import linear_sum_assignment

def grasp_regression_loss_v3(pred, gt, gt_valid):
    """
    pred:     [B, N_pred, 6]  (cx, cy, cos2θ, sin2θ, width, conf)
    gt:       [B, N_gt,   6]  (cx, cy, cos2θ, sin2θ, width, valid)
    gt_valid: [B, N_gt]
    """
    B = pred.shape[0]
    total_loss = torch.tensor(0.0, device=pred.device)
    count = 0

    for b in range(B):
        valid = gt_valid[b] > 0.1
        g = gt[b][valid].float()       # [n_gt, 6]
        p = pred[b].float()            # [N_pred, 6]
        n_gt   = g.shape[0]
        n_pred = p.shape[0]

        if p.isnan().any():
            continue

        # ── 无 GT：全部打负样本 ────────────────────────────────────────────
        if n_gt == 0:
            l_conf_neg = F.binary_cross_entropy(
                p[:, 5], torch.zeros(n_pred, device=pred.device)
            )
            total_loss = total_loss + l_conf_neg
            count += 1
            continue

        # ── 构建 cost matrix ───────────────────────────────────────────────
        with torch.no_grad():
            # 各项独立归一化到 [0,1]
            cost_xy = torch.cdist(p[:, :2], g[:, :2], p=2)          # [N_pred, n_gt]

            cos_sim    = (p[:, 2:3] @ g[:, 2:3].T
                          + p[:, 3:4] @ g[:, 3:4].T).clamp(-1, 1)
            cost_angle = (1 - cos_sim) / 2.0                         # → [0, 1]

            cost_w = torch.cdist(p[:, 4:5], g[:, 4:5], p=1)         # [N_pred, n_gt]

            cost = 2.0 * cost_xy + cost_angle + 0.5 * cost_w        # [N_pred, n_gt]
            cost_np = cost.cpu().numpy()

        # ── 匈牙利匹配：保证每个 GT 最多被匹配一次 ────────────────────────
        pred_ids, gt_ids = linear_sum_assignment(cost_np)
        # pred_ids, gt_ids: 长度 = min(N_pred, n_gt)

        pred_ids = torch.tensor(pred_ids, device=pred.device)
        gt_ids   = torch.tensor(gt_ids,   device=pred.device)

        # ── 匹配质量过滤：cost 过大的匹配丢弃 ────────────────────────────
        match_cost = cost[pred_ids, gt_ids]                          # [n_matched]
        valid_match = match_cost < 1.5                               # 宽松阈值，只去掉离谱的
        pred_ids = pred_ids[valid_match]
        gt_ids   = gt_ids[valid_match]

        matched_p  = p[pred_ids]                                     # [n_matched, 6]
        matched_g  = g[gt_ids]                                       # [n_matched, 6]

        # ── 正样本 loss ────────────────────────────────────────────────────
        if pred_ids.shape[0] > 0:
            l_xy = F.smooth_l1_loss(matched_p[:, :2], matched_g[:, :2])

            l_angle = (1 - (matched_p[:, 2] * matched_g[:, 2]
                            + matched_p[:, 3] * matched_g[:, 3])).mean()

            l_w = F.smooth_l1_loss(matched_p[:, 4], matched_g[:, 4])

            # conf 软标签：用匹配 cost 反映预测质量
            # cost 越小 → 质量越高 → conf 目标越接近 1
            with torch.no_grad():
                soft_conf = (1 - match_cost[valid_match].clamp(0, 1.5) / 1.5)
            l_conf_pos = F.binary_cross_entropy(matched_p[:, 5], soft_conf)

            l_pos = l_xy + 2.0 * l_angle + l_w + l_conf_pos
        else:
            l_pos = torch.tensor(0.0, device=pred.device)

        # ── 负样本 loss ────────────────────────────────────────────────────
        all_pred_ids = set(pred_ids.tolist())
        neg_mask = torch.tensor(
            [i not in all_pred_ids for i in range(n_pred)],
            device=pred.device
        )

        if neg_mask.sum() > 0:
            n_pos = max(pred_ids.shape[0], 1)
            n_neg = neg_mask.sum().item()
            # 负样本降权，避免压制正样本梯度
            neg_weight = min(n_pos / n_neg, 1.0)
            l_conf_neg = F.binary_cross_entropy(
                p[neg_mask, 5],
                torch.zeros(n_neg, device=pred.device),
                weight=torch.full((n_neg,), neg_weight, device=pred.device)
            )
        else:
            l_conf_neg = torch.tensor(0.0, device=pred.device)

        sample_loss = l_pos + l_conf_neg
        if sample_loss.isnan():
            continue

        total_loss = total_loss + sample_loss
        count += 1

    return total_loss / max(count, 1)