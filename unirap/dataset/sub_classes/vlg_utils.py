import random
import math
import numpy as np
import torch
from unirap.utils.grasp_utils import GraspRectangles
import cv2

def preprocess_bbox_center_padding(sample, frame_size, inds, target_size=768):
    """
    Preprocess bboxes with ResizeLongestSide + center PadToSquare.
    Returns normalized [cx, cy, w, h] in [0,1] on target_size coordinate.
    """
    H, W = frame_size
    T = len(inds)
    N_obj = len(sample['bbox'])

    scale = target_size * 1.0 / max(H, W)
    pad_left = (target_size - W * scale) / 2.0
    pad_top  = (target_size - H * scale) / 2.0

    bbox_tensor = torch.zeros(T, N_obj, 4, dtype=torch.float32)

    for o_idx, obj_bboxes in enumerate(sample['bbox']):
        for t_idx, i in enumerate(inds):
            x1, y1, x2, y2 = obj_bboxes[i]

            x1_new = (x1 * scale + pad_left) / target_size
            y1_new = (y1 * scale + pad_top) / target_size
            x2_new = (x2 * scale + pad_left) / target_size
            y2_new = (y2 * scale + pad_top) / target_size

            # convert to cx, cy, w, h
            cx = (x1_new + x2_new) / 2.0
            cy = (y1_new + y2_new) / 2.0
            w  = x2_new - x1_new
            h  = y2_new - y1_new

            bbox_tensor[t_idx, o_idx] = torch.tensor([cx, cy, w, h])
    return bbox_tensor


def preprocess_grasps_single(g, H, W, img_size=768):
    scale = img_size * 1.0 / max(H, W)
    new_h = int(H * scale + 0.5)  # 576
    new_w = int(W * scale + 0.5)  # 768

    scaled_pts = [p * scale for p in g]

    padh = img_size - new_h  # 192
    padw = img_size - new_w  # 0

    padded_pts = []
    for i in range(0, len(scaled_pts), 2):
        x = scaled_pts[i] + 0      # 左侧无填充
        y = scaled_pts[i+1] + 0    # 顶部无填充
        padded_pts.extend([x, y])

    p0, p1, p2, p3 = padded_pts[0:2], padded_pts[2:4], padded_pts[4:6], padded_pts[6:8]

    right_point = [(p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0]
    left_point = [(p0[0] + p3[0]) / 2.0, (p0[1] + p3[1]) / 2.0]

    theta = math.atan2(right_point[1] - left_point[1], right_point[0] - left_point[0])
    sin_t = math.sin(2.0 * theta)
    cos_t = math.cos(2.0 * theta)

    cx = (left_point[0] + right_point[0]) / 2.0 / img_size
    cy = (left_point[1] + right_point[1]) / 2.0 / img_size
    width = math.hypot(left_point[0] - right_point[0], left_point[1] - right_point[1])
    target_w = math.log((width+1e-6) / img_size)

    return [cx, cy, sin_t, cos_t, target_w]

# regression grasp format
def preprocess_grasp_padding_leftup(sample, frame_size, inds, N_g_max=10, target_size=768):
    """
    DETR-compatible grasp preprocessing
    """
    H, W = frame_size
    T = len(inds)
    N_obj = len(sample['grasps'])

    scale = target_size * 1.0 / max(H, W)
    grasp_tensor = torch.zeros(T, N_obj, N_g_max, 5, dtype=torch.float32)

    for o_idx, obj_grasps in enumerate(sample['grasps']):
        for t_idx, i in enumerate(inds):
            frame_grasps = obj_grasps[i]

            if len(frame_grasps) > N_g_max:
                sampled_grasps = random.sample(frame_grasps, N_g_max)
            else:
                sampled_grasps = frame_grasps
            for g_idx, g in enumerate(sampled_grasps):
                cx, cy, sin_t, cos_t, width = preprocess_grasps_single(g, H, W, target_size)
                grasp_tensor[t_idx, o_idx, g_idx] = torch.tensor([
                    cx,
                    cy,
                    sin_t,
                    cos_t,
                    width
                ], dtype=torch.float32)

    return grasp_tensor


def numpy_to_torch(s):
    if len(s.shape) == 2:
        return torch.from_numpy(np.expand_dims(s, 0).astype(np.float32))
    else:
        return torch.from_numpy(s.astype(np.float32))

def preprocess_grasp_resize(sample, frame_size, inds, target_size=768):
    grasps = []

    for obj_grasps in sample['grasps']:
        obj_grasps_list = []
        for i in inds:
            frame_grasps = obj_grasps[i]
            gtbbs = GraspRectangles.load_from_realvlg_metadata(frame_grasps)
            # TODO Add crop size
            crop_size = target_size
            pos_img, ang_img, width_img = gtbbs.draw((crop_size, crop_size))
            pos_img = cv2.resize(pos_img, (target_size, target_size), interpolation=cv2.INTER_NEAREST)
            ang_img = cv2.resize(ang_img, (target_size, target_size), interpolation=cv2.INTER_NEAREST)
            width_img = cv2.resize(width_img, (target_size, target_size), interpolation=cv2.INTER_NEAREST)

            width_img = np.clip(width_img, 0.0, target_size / 2) / (target_size / 2)

            pos = numpy_to_torch(pos_img)
            cos = numpy_to_torch(np.cos(2*ang_img))
            sin = numpy_to_torch(np.sin(2*ang_img))
            width = numpy_to_torch(width_img)
            # print("pos shape: ", pos.shape) # [1, H, W]
            obj_grasps_list.append(torch.cat([pos, cos, sin, width], dim=0)) # [4, H, W]

        if len(obj_grasps_list) > 0:
            grasps.append(obj_grasps_list)

    if len(grasps) == 0:
        # 返回空tensor或抛出异常
        return torch.zeros((len(inds), 0, 4, target_size, target_size))

    # # [T, N_obj, 4, H, W]
    grasp_tensor = torch.stack([torch.stack(g, dim=0) for g in grasps], dim=0).transpose(0, 1)
    # print("grasp_tensor shape: ", grasp_tensor.shape) # [T, N_obj, 4, H, W]
    return grasp_tensor


# def preprocess_grasp_center_padding(sample, frame_size, inds, target_size=768):
#     """
#     Preprocess grasps with ResizeLongestSide + center PadToSquare.
#     Returns normalized [pos, cos(2*theta), sin(2*theta), width] on target_size.
#     """
#     H, W = frame_size
#     T = len(inds)
#     N_obj = len(sample['grasps'])

#     scale = target_size * 1.0 / max(H, W)
#     pad_left = (target_size - W * scale) / 2.0
#     pad_top  = (target_size - H * scale) / 2.0

#     grasps = []

#     for obj_grasps in sample['grasps']:
#         obj_grasps_list = []
#         for t_idx, i in enumerate(inds):
#             frame_grasps = obj_grasps[i]
#             gtbbs = GraspRectangles.load_from_realvlg_metadata(frame_grasps, scale, pad_left, pad_top)
#             # draw to target_size
#             pos_img, ang_img, width_img = gtbbs.draw((target_size, target_size))

#             # normalize width
#             width_img = np.clip(width_img, 0.0, target_size / 2) / (target_size / 2)

#             # convert to torch
#             pos = numpy_to_torch(pos_img)          # [1,H,W]
#             cos = numpy_to_torch(np.cos(2*ang_img))  # [1,H,W]
#             sin = numpy_to_torch(np.sin(2*ang_img))  # [1,H,W]
#             width = numpy_to_torch(width_img)        # [1,H,W]

#             obj_grasps_list.append(torch.cat([pos, cos, sin, width], dim=0))  # [4,H,W]

#         if len(obj_grasps_list) > 0:
#             grasps.append(obj_grasps_list)

#     if len(grasps) == 0:
#         return torch.zeros((len(inds), 0, 4, target_size, target_size))

#     # [T, N_obj, 4, H, W]
#     grasp_tensor = torch.stack([torch.stack(g, dim=0) for g in grasps], dim=0).transpose(0, 1)
#     return grasp_tensor


import numpy as np
import torch
import torch.nn.functional as F
from skimage.draw import polygon

def process_single_grasp_(grasp, scale, pad_left, pad_top):
    pts = np.array(grasp).reshape(4, 2).astype(np.float32)

    # scale + pad
    pts[:, 0] = pts[:, 0] * scale + pad_left
    pts[:, 1] = pts[:, 1] * scale + pad_top

    # -------- contact points --------
    p0, p1, p2, p3 = pts
    c1 = (p1 + p2) / 2
    c2 = (p0 + p3) / 2

    dx, dy = c2 - c1
    angle = np.arctan2(dy, dx)
    width = np.linalg.norm([dx, dy])
    return pts, angle, width

def preprocess_grasp_center_padding(sample, frame_size, inds, target_size=192):
    """
    - scale + center pad
    - rasterize rotated rectangle
    - generate pos / cos / sin / width
    Returns:
        [T, N_obj, 4, H, W]
    """
    H, W = frame_size
    T = len(inds)
    N_obj = len(sample['grasps'])

    scale = target_size * 1.0 / max(H, W)
    pad_left = (target_size - W * scale) / 2.0
    pad_top  = (target_size - H * scale) / 2.0

    grasps = []
    for obj_grasps in sample['grasps']:
        obj_grasps_list = []
        for t_idx, i in enumerate(inds):
            frame_grasps = obj_grasps[i]
            pos_map = np.zeros((target_size, target_size), dtype=np.float32)
            ang_map = np.zeros((target_size, target_size), dtype=np.float32)
            width_map = np.zeros((target_size, target_size), dtype=np.float32)

            for g in frame_grasps:
                pts, angle, length = process_single_grasp_(g, scale, pad_left, pad_top)

                # rasterize polygon
                rr, cc = polygon(pts[:, 1], pts[:, 0], shape=(target_size, target_size))

                pos_map[rr, cc] = 1.0
                ang_map[rr, cc] = angle
                width_map[rr, cc] = length

            width_map = np.clip(width_map, 0.0, target_size / 2) / (target_size / 2)

            grasp_gt = torch.from_numpy(
                np.stack([pos_map, np.cos(2*ang_map), np.sin(2*ang_map), width_map])).float()

            obj_grasps_list.append(grasp_gt)

        if len(obj_grasps_list) > 0:
            grasps.append(obj_grasps_list)

    if len(grasps) == 0:
        return torch.zeros((T, 0, 4, target_size, target_size))

    grasp_tensor = torch.stack([torch.stack(g, dim=0) for g in grasps], dim=0).transpose(0, 1)
    return grasp_tensor

def process_single_grasp_center_padding(grasp, scale, pad_left, pad_top):
    pts = np.array(grasp).reshape(4, 2).astype(np.float32)

    pts[:, 0] = pts[:, 0] * scale + pad_left
    pts[:, 1] = pts[:, 1] * scale + pad_top

    p0, p1, p2, p3 = pts
    c1 = (p1 + p2) / 2
    c2 = (p0 + p3) / 2

    dx, dy = c2 - c1
    angle = np.arctan2(dy, dx)
    width = np.linalg.norm([dx, dy])

    cx = (p0[0] + p1[0] + p2[0] + p3[0]) / 4.0
    cy = (p0[1] + p1[1] + p2[1] + p3[1]) / 4.0

    return cx, cy, angle, width


def preprocess_grasp_center_padding_regression(sample, frame_size, inds, target_size=192, max_grasps=100):
    """
    回归版本的 GT 处理
    Returns:
        grasp_tensor: [T, N_obj, max_grasps, 6]  (cx, cy, cos2θ, sin2θ, width, valid)
    """
    H, W = frame_size
    T = len(inds)
    N_obj = len(sample['grasps'])

    scale = target_size * 1.0 / max(H, W)
    pad_left = (target_size - W * scale) / 2.0
    pad_top  = (target_size - H * scale) / 2.0

    all_grasps = []

    for obj_grasps in sample['grasps']:
        obj_frames = []

        for t_idx, i in enumerate(inds):
            frame_grasps = obj_grasps[i]

            grasps_this_frame = []
            for g in frame_grasps:
                cx, cy, angle, width = process_single_grasp_center_padding(g, scale, pad_left, pad_top)

                cx_norm = cx / target_size
                cy_norm = cy / target_size
                w_norm = np.clip(width, 0.0, target_size / 2) / (target_size / 2)

                grasp_vec = [
                    cx_norm,
                    cy_norm,
                    np.cos(2 * angle),
                    np.sin(2 * angle),
                    w_norm,
                    1.0,  # valid
                ]
                grasps_this_frame.append(grasp_vec)

            # padding 到 max_grasps
            N = len(grasps_this_frame)
            if N >= max_grasps:
                grasps_this_frame = grasps_this_frame[:max_grasps]
            else:
                grasps_this_frame += [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * (max_grasps - N)

            obj_frames.append(torch.tensor(grasps_this_frame, dtype=torch.float32))

        if len(obj_frames) > 0:
            all_grasps.append(torch.stack(obj_frames, dim=0))  # [T, max_grasps, 6]

    if len(all_grasps) == 0:
        return torch.zeros((T, 0, max_grasps, 6))

    # [N_obj, T, max_grasps, 6] → [T, N_obj, max_grasps, 6]
    grasp_tensor = torch.stack(all_grasps, dim=0).transpose(0, 1)
    return grasp_tensor


def draw_gaussian_vectorized(pos_map, cos_map, sin_map, width_map,
                              cx, cy, cos2t, sin2t, norm_w, sigma=2.0):
    H, W   = pos_map.shape
    radius = int(3 * sigma)
    x0, x1 = max(0, int(cx)-radius), min(W, int(cx)+radius+1)
    y0, y1 = max(0, int(cy)-radius), min(H, int(cy)+radius+1)

    if x0 >= x1 or y0 >= y1:
        return

    yy  = np.arange(y0, y1)[:, None]
    xx  = np.arange(x0, x1)[None, :]
    val = np.exp(-((xx-cx)**2 + (yy-cy)**2) / (2*sigma**2))

    update = val > pos_map[y0:y1, x0:x1]
    pos_map  [y0:y1, x0:x1] = np.where(update, val,    pos_map  [y0:y1, x0:x1])
    cos_map  [y0:y1, x0:x1] = np.where(update, cos2t,  cos_map  [y0:y1, x0:x1])
    sin_map  [y0:y1, x0:x1] = np.where(update, sin2t,  sin_map  [y0:y1, x0:x1])
    width_map[y0:y1, x0:x1] = np.where(update, norm_w, width_map[y0:y1, x0:x1])


def preprocess_grasp_center_padding_gaussian(sample, frame_size, inds,
                                             target_size=192, sigma=2.0):
    H, W = frame_size
    T    = len(inds)
    SZ   = target_size

    scale    = SZ * 1.0 / max(H, W)
    pad_left = (SZ - W * scale) / 2.0
    pad_top  = (SZ - H * scale) / 2.0

    all_objs = []

    for obj_grasps in sample['grasps']:
        obj_frames = []

        for frame_idx in inds:
            frame_grasps = obj_grasps[frame_idx]

            pos_map   = np.zeros((SZ, SZ), dtype=np.float32)
            cos_map   = np.zeros((SZ, SZ), dtype=np.float32)
            sin_map   = np.zeros((SZ, SZ), dtype=np.float32)
            width_map = np.zeros((SZ, SZ), dtype=np.float32)

            for g in frame_grasps:
                pts = np.array(g).reshape(4, 2).astype(np.float32)
                pts[:, 0] = pts[:, 0] * scale + pad_left
                pts[:, 1] = pts[:, 1] * scale + pad_top

                p0, p1, p2, p3 = pts
                c1    = (p1 + p2) / 2
                c2    = (p0 + p3) / 2
                dx,dy = c2 - c1
                angle = np.arctan2(dy, dx)
                width = np.linalg.norm([dx, dy])
                cx,cy = (c1 + c2) / 2

                if not (0 <= cx < SZ and 0 <= cy < SZ):
                    continue

                cos2t  = float(np.cos(2 * angle))
                sin2t  = float(np.sin(2 * angle))
                norm_w = float(np.clip(width, 0.0, SZ/2) / (SZ/2))

                # ── sigma 固定，不跟随 width ──────────────────────────
                # 高斯只标记抓取中心点附近，不代表整个抓取范围
                # radius = 3*sigma = 6px，足够表达位置不确定性
                draw_gaussian_vectorized(
                    pos_map, cos_map, sin_map, width_map,
                    cx, cy, cos2t, sin2t, norm_w,
                    sigma=sigma   # 固定 sigma=2.0
                )

            obj_frames.append(
                torch.from_numpy(
                    np.stack([pos_map, cos_map, sin_map, width_map])
                ).float()
            )

        if obj_frames:
            all_objs.append(torch.stack(obj_frames, dim=0))

    if not all_objs:
        return torch.zeros(T, 0, 4, SZ, SZ)

    return torch.stack(all_objs, dim=0).transpose(0, 1).contiguous()


def preprocess_contacts(sample, frame_size, inds, N_c_max=10, target_size=768):
    """
    DETR-compatible contact preprocessing
    """
    H, W = frame_size
    T = len(inds)
    N_obj = len(sample['contact_points'])

    scale = target_size * 1.0 / max(H, W)

    contact_tensor = torch.zeros(T, N_obj, N_c_max, 4, dtype=torch.float32)

    for o_idx, obj_contacts in enumerate(sample['contact_points']):
        for t_idx, i in enumerate(inds):
            frame_contacts = obj_contacts[i]
            if len(frame_contacts) > N_c_max:
                sampled_grasps = random.sample(frame_contacts, N_c_max)
            else:
                sampled_grasps = frame_contacts
            for c_idx, c in enumerate(sampled_grasps):
                x1, y1, x2, y2 = c
                x1 = x1 * scale / target_size
                y1 = y1 * scale / target_size
                x2 = x2 * scale / target_size
                y2 = y2 * scale / target_size

                contact_tensor[t_idx, o_idx, c_idx] = torch.tensor(
                    [x1, y1, x2, y2],
                    dtype=torch.float32
                )

    return contact_tensor

def check_bbox_and_grasps(obj, size=None):
    if size is None:
        size = obj.get("image_size_hw")
    if not size or len(size) != 2 or None in size:
        return False, [], []
    h, w = size

    bbox = obj.get("bbox", [])
    if len(bbox) == 4:
        x1, y1, x2, y2 = bbox
        if x1 >= x2 or y1 >= y2 or x1 < 0 or y1 < 0 or x2 > w or y2 > h:
            return False, [], []
    else:
        return False, [], []

    margin_w, margin_h = w * 0.05, h * 0.05

    grasps = obj.get("grasps", [])
    valid_grasps = []
    for g in grasps:
        if len(g) == 8:
            coords = np.array(g).reshape(4, 2)
            if not (np.any(coords[:, 0] < -margin_w) or np.any(coords[:, 0] > w + margin_w) or
                    np.any(coords[:, 1] < -margin_h) or np.any(coords[:, 1] > h + margin_h)):
                valid_grasps.append(g)

    # if len(valid_grasps) > n_grasp:
    #     valid_grasps = random.sample(valid_grasps, n_grasp)

    contacts = obj.get("contact_points", [])
    valid_contacts = []
    for c in contacts:
        if len(c) == 4:
            if not (-margin_w <= c[0] <= w + margin_w and -margin_h <= c[1] <= h + margin_h and
                    -margin_w <= c[2] <= w + margin_w and -margin_h <= c[3] <= h + margin_h):
                continue

            dist_sq = (c[0] - c[2])**2 + (c[1] - c[3])**2
            if dist_sq < 1e-6: # 距离平方小于 1e-6 视为重合
                continue

            valid_contacts.append(c)

    # if len(valid_contacts) > n_grasp:
    #     valid_contacts = random.sample(valid_contacts, n_grasp)

    is_valid = len(valid_grasps) > 0 and len(valid_contacts) > 0
    return is_valid, valid_grasps, valid_contacts