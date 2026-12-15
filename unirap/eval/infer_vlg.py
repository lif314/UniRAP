# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import argparse
import copy
import io
import random

import cv2
import imageio.v3 as iio
import nncore
import numpy as np
import torch
from nncore.ops import bbox_iou
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from unirap.dataset.hybrid import DATASETS
from unirap.dataset.utils import process_masks, process_vision_info
from tools.local_runtime import load_complete
from unirap.utils.io import load_frames
from unirap.utils.transforms_sam import PreprocessResizePadMaskCenter, get_sam2_transform
from unirap.utils.visualizer import Visualizer, random_color
from sam2.modeling.sam2_utils import get_next_point, sample_box_points

from shapely.geometry import box,Polygon
from unirap.constants import REF_TOKEN

REF_IMAGE_SEGMENT_PROMPTS = [
    f'Please segment the object denoted by {REF_TOKEN}.',
    f'Segment the region marked by {REF_TOKEN} in the image.',
    f'Provide the segmentation mask for the area represented by {REF_TOKEN}.',
    f'Identify and segment the boundaries of the region {REF_TOKEN}.',
    f'Extract the pixel-level mask for the region indicated by {REF_TOKEN}.',
    f'Outline and segment the area labeled {REF_TOKEN} in the photo.',
    f'Generate a segmentation map for the region shown as {REF_TOKEN}.',
    f'Isolate the object outlined by {REF_TOKEN} using segmentation.',
    f'Perform a precise segmentation of the region marked with {REF_TOKEN}.',
    f'Delineate the mask for the region labeled as {REF_TOKEN} in the picture.',
    f'Create a binary mask for the area represented by {REF_TOKEN}.',
    f'Provide a streamlined segmentation of the region outlined by {REF_TOKEN}.',
    f'Execute segmentation for the region in the picture marked by {REF_TOKEN}.',
    f'Give the segmentation results for the region represented by {REF_TOKEN}.',
    f'Highlight and segment the area indicated by {REF_TOKEN} in the image.',
    f'Output a simple segmentation mask for the area labeled {REF_TOKEN}.',
    f'Trace and segment the region shown as {REF_TOKEN} in several layers.',
    f'Provide a clear segmentation mask of the region marked with {REF_TOKEN}.',
    f'Map out the segment for the region represented by {REF_TOKEN} in the photo.',
    f'Generate a clear and accurate segmentation for the region outlined by {REF_TOKEN}.',
    f'Describe the precise mask of the region {REF_TOKEN} through segmentation.',
    f'Offer a technical segmentation analysis of the region {REF_TOKEN}.',
    f'Produce a mask for the region highlighted by {REF_TOKEN} in the picture.',
    f'Show the segmentation rundown of the region denoted by {REF_TOKEN}.'
]


def compute_giou(boxA, boxB):
    """Generalized IoU"""
    assert len(boxA) == 4 and len(boxB) == 4, "Invalid bbox format"
    boxA = box(*boxA)
    boxB = box(*boxB)
    inter = boxA.intersection(boxB).area
    union = boxA.union(boxB).area
    iou = inter / union if union > 0 else 0
    # Enclosing box
    x_min = min(boxA.bounds[0], boxB.bounds[0])
    y_min = min(boxA.bounds[1], boxB.bounds[1])
    x_max = max(boxA.bounds[2], boxB.bounds[2])
    y_max = max(boxA.bounds[3], boxB.bounds[3])
    enclosing = box(x_min, y_min, x_max, y_max)
    giou = iou - (enclosing.area - union) / enclosing.area
    return giou


def compute_ciou(boxA, boxB):
    """Complete IoU (approximation)"""
    boxA = np.array(boxA)
    boxB = np.array(boxB)

    # IoU
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    union = areaA + areaB - inter
    iou = inter / union if union > 0 else 0

    # Center distance
    centerA = [(boxA[0] + boxA[2]) / 2, (boxA[1] + boxA[3]) / 2]
    centerB = [(boxB[0] + boxB[2]) / 2, (boxB[1] + boxB[3]) / 2]
    center_dist = np.sum((np.array(centerA) - np.array(centerB)) ** 2)

    # Enclosing diagonal
    x_min = min(boxA[0], boxB[0])
    y_min = min(boxA[1], boxB[1])
    x_max = max(boxA[2], boxB[2])
    y_max = max(boxA[3], boxB[3])
    c = (x_max - x_min) ** 2 + (y_max - y_min) ** 2

    ciou = iou - center_dist / (c + 1e-7)
    return ciou

# ==========================================================
# Convert (x, y, theta, width) → 8 corner points representation
# ==========================================================
def rect_to_points8(x: float, y: float, theta: float, width: float, gripper_depth: float = 40.0) -> np.ndarray:
    """Convert grasp parameters (x, y, theta, width) into 8-point rectangle coordinates."""
    theta_rad = np.deg2rad(theta)
    dx = (width / 2) * np.cos(theta_rad)
    dy = (width / 2) * np.sin(theta_rad)
    dz = gripper_depth / 2

    points = np.array([
        x - dx - dz * np.sin(theta_rad), y - dy + dz * np.cos(theta_rad),
        x + dx - dz * np.sin(theta_rad), y + dy + dz * np.cos(theta_rad),
        x + dx + dz * np.sin(theta_rad), y + dy - dz * np.cos(theta_rad),
        x - dx + dz * np.sin(theta_rad), y - dy - dz * np.cos(theta_rad)
    ])
    return points


# ==========================================================
# Convert 8 corner points → (x, y, theta, width)
# ==========================================================
def points8_to_rect(points8: np.ndarray):
    """Convert 8 points [x0, y0, ..., x3, y3] back into (x, y, theta, width)."""
    if points8.shape[0] != 8:
        raise ValueError("points8 should have 8 elements (4 points × 2 coords).")

    corners = points8.reshape(4, 2)
    x = np.mean(corners[:, 0])
    y = np.mean(corners[:, 1])

    c1 = np.mean(corners[[1, 2]], axis=0)
    c2 = np.mean(corners[[0, 3]], axis=0)
    width = np.linalg.norm(c1 - c2)

    dx = corners[1, 0] - corners[0, 0]
    dy = corners[1, 1] - corners[0, 1]
    theta = np.rad2deg(np.arctan2(dy, dx))

    return x, y, theta, width

# ==========================================================
# Compute IoU and angular difference
# ==========================================================
def compute_iou(points1, points2):
    """Compute IoU between two grasp rectangles defined by 8-point coordinates."""
    poly1 = Polygon(points1.reshape(4, 2))
    poly2 = Polygon(points2.reshape(4, 2))
    if not poly1.is_valid or not poly2.is_valid:
        return 0.0
    inter_area = poly1.intersection(poly2).area
    union_area = poly1.union(poly2).area
    return inter_area / union_area if union_area > 0 else 0.0


def angular_diff(pred_theta, gt_theta):
    """
    Compute angular difference (degrees) between predicted and ground-truth θ.
    The comparison uses cosine and sine values to ensure robustness to:
      - radians vs degrees
      - periodicity (θ and θ+180° equivalence)
      - negative/positive angle conventions
    """

    # Automatically detect whether the value is in radians
    if abs(pred_theta) <= np.pi and abs(gt_theta) <= np.pi:
        pred_rad, gt_rad = pred_theta, gt_theta
    else:
        pred_rad, gt_rad = np.deg2rad(pred_theta), np.deg2rad(gt_theta)

    # Convert to 2D unit vectors
    v_pred = np.array([np.cos(pred_rad), np.sin(pred_rad)])
    v_gt = np.array([np.cos(gt_rad), np.sin(gt_rad)])

    # Compute cosine similarity and clamp for numerical stability
    cos_sim = np.clip(np.dot(v_pred, v_gt), -1.0, 1.0)

    # Convert to angular difference in degrees
    angle_diff = np.rad2deg(np.arccos(cos_sim))

    # Fold into [0, 90] range because θ and θ+180° represent the same gripper orientation
    if angle_diff > 90:
        angle_diff = 180 - angle_diff

    return angle_diff

def f_measure(pred_mask, gt_mask):
    if hasattr(pred_mask, 'cpu'):
        pred_mask = pred_mask.cpu().numpy()
    if hasattr(gt_mask, 'cpu'):
        gt_mask = gt_mask.cpu().numpy()

    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, np.logical_not(gt)).sum()
    fn = np.logical_and(np.logical_not(pred), gt).sum()
    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    f1 = 2 * precision * recall / (precision + recall + 1e-7)
    return f1

def s_measure(pred_mask, gt_mask, alpha=0.5):
    if hasattr(pred_mask, 'cpu'):
        pred_mask = pred_mask.cpu().numpy()
    if hasattr(gt_mask, 'cpu'):
        gt_mask = gt_mask.cpu().numpy()

    pred = pred_mask.astype(np.float32)
    gt = gt_mask.astype(np.float32)
    fg = pred * gt
    bg = (1 - pred) * (1 - gt)
    u_fg = fg.mean()
    u_bg = bg.mean()
    So = alpha * u_fg + (1 - alpha) * u_bg
    h, w = pred.shape
    h_mid, w_mid = h // 2, w // 2
    regions = [
        (0, h_mid, 0, w_mid),
        (0, h_mid, w_mid, w),
        (h_mid, h, 0, w_mid),
        (h_mid, h, w_mid, w),
    ]
    Ss = 0
    for (r0, r1, c0, c1) in regions:
        pred_r = pred[r0:r1, c0:c1]
        gt_r = gt[r0:r1, c0:c1]
        u_r = pred_r.mean()
        gt_mean_r = gt_r.mean()
        Ss += 2 * u_r * gt_mean_r / (u_r ** 2 + gt_mean_r ** 2 + 1e-7)
    Ss /= 4.0
    S = alpha * So + (1 - alpha) * Ss
    return S

def get_min_box(tensor, min_area=10):
    binary_img = tensor.cpu().numpy().astype(np.uint8) * 255

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_img, connectivity=8)

    filtered_img = np.zeros_like(binary_img)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            filtered_img[labels == i] = 255

    coords = np.column_stack(np.where(filtered_img > 0))
    if coords.shape[0] == 0:
        return

    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    box = torch.Tensor([[x_min, y_min, x_max, y_max]])
    return box


def compute_iou_volume(pred, gt):
    pred_flat = pred.view(-1)
    gt_flat = gt.view(-1)
    intersection = (pred_flat & gt_flat).sum().float()
    union = (pred_flat | gt_flat).sum().float()
    return (intersection / (union + 1e-6)).item()


def compute_f_score_volume(pred, gt):
    pred_flat = pred.view(-1)
    gt_flat = gt.view(-1)
    tp = (pred_flat & gt_flat).sum().float()
    fp = (pred_flat & ~gt_flat).sum().float()
    fn = (~pred_flat & gt_flat).sum().float()
    precision = tp / (tp + fp + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    return (2 * precision * recall / (precision + recall + 1e-6)).item()


def compute_j_and_f_volume(pred, gt):
    assert pred.shape == gt.shape, (pred.shape, gt.shape)
    j = compute_iou_volume(pred, gt)
    f = compute_f_score_volume(pred, gt)
    return j, f, (j + f) / 2


def collate(batch):
    return batch[0]


class EvalDataset(Dataset):

    def __init__(self, annos, sam2_transform, sample_frames):
        super().__init__()
        self.annos = annos
        self.sam2_transform = sam2_transform
        self.sample_frames = sample_frames

    def __len__(self):
        return len(self.annos)

    def __getitem__(self, idx):
        anno = copy.deepcopy(self.annos[idx])

        frames, paths, _ = load_frames(anno['frames'], sample_frames=self.sample_frames, sample_for_llm_only=True)
        frame_size = frames.shape[1:3]

        assert len(anno['samples']) == 1
        sample = anno['samples'][0]

        if sample['type'] == 'query':
            media = 'image' if 'image' in anno['data_type'] else 'video'
            query = sample['query'].strip('.')
            query = query[0].lower() + query[1:]
            for key in ('the ', 'an ', 'a '):
                if query.startswith(key):
                    query = query[len(key):]
            question = f'Please segment the {query} in this {media}.'
        elif sample['type'] == 'sentence':
            question = f"{sample['query']} Please provide the segmentation mask."
        elif sample['type'] == 'visual_ref_sentence':
            question = random.choice(REF_IMAGE_SEGMENT_PROMPTS)
        elif sample['type'] == 'explanatory':
            question = f"{sample['query']} Please provide the segmentation mask and explain why."
        elif sample['type'] == 'question':
            question = f"{sample['query']} Please answer the question and provide the segmentation mask."
        elif sample['type'] == 'description':
            question = f"Please segment the object according to the description: {sample['query']}"
        else:
            raise KeyError(f'unknown sample type: {sample}')

        messages = [{
            'role':
            'user',
            'content': [{
                'type': 'video',
                'video': paths,
                'min_pixels': 128 * 28 * 28,
                'max_pixels': 256 * 28 * 28 * int(self.sample_frames / len(paths))
            }, {
                'type': 'text',
                'text': question
            }]
        }]

        text = processor.apply_chat_template(messages, add_generation_prompt=True)

        images, videos, kwargs = process_vision_info(messages, return_video_kwargs=True)

        data = processor(text=[text], images=images, videos=videos, return_tensors='pt', **kwargs)

        data['frames'] = [self.sam2_transform(frames)]
        data['frame_size'] = [frame_size]

        data['question'] = question
        data['raw_frames'] = frames
        data['anno'] = copy.deepcopy(self.annos[idx])

        return data

def to_serializable(obj):
    """Recursively convert numpy types to native Python types."""
    if isinstance(obj, dict):
        return {k: to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [to_serializable(v) for v in obj]
    elif isinstance(obj, np.generic):  # np.float32, np.int64 等
        return obj.item()
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, help='Evaluate the first N samples of this shard')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--split', required=True)
    parser.add_argument('--model_path', required=True)
    parser.add_argument('--seg_pred_path', required=True)
    parser.add_argument('--vis_pred_path')
    parser.add_argument('--sample_frames', type=int, default=16)
    parser.add_argument('--chunk', type=int, default=1)
    parser.add_argument('--index', type=int, default=0)
    parser.add_argument('--device', default="cuda:0")
    parser.add_argument('--dtype', default='bfloat16')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--dump', type=int, default=-1)
    parser.add_argument('--dump_thr', type=float, default=-1)
    args = parser.parse_args()
    if not 0 <= args.index < args.chunk or (args.limit is not None and args.limit < 1):
        parser.error('Invalid shard or limit')
    if args.dump > 0 and not args.vis_pred_path:
        parser.error('--vis_pred_path is required when dumping images')
    return args


if __name__ == '__main__':
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    annos = DATASETS.get(args.dataset).load_annos(split=args.split)
    annos = [annos[i::args.chunk] for i in range(args.chunk)][args.index]

    annos = annos[:args.limit]
    if not annos:
        raise ValueError('No samples found. Check data paths, split and shard.')
    nncore.mkdir(args.seg_pred_path)
    model, processor, _ = load_complete(args.model_path, args.device, getattr(torch, args.dtype))
    device = next(model.parameters()).device

    sam2_transform = get_sam2_transform(model.config.sam2_image_size)

    dataset = EvalDataset(annos, sam2_transform, args.sample_frames)
    data_loader = DataLoader(dataset, collate_fn=collate, num_workers=args.workers)

    mask_transform = PreprocessResizePadMaskCenter(model.config.sam2_image_size)


    collected = []
    for i, data in enumerate(nncore.ProgressBar(data_loader)):
        anno, question, frames = data.pop('anno'), data.pop('question'), data.pop('raw_frames')

        sample, frame_size = anno['samples'][0], data['frame_size'][0]

        data = data.to(device)
        data['frames'] = [data['frames'][0].to(model.sam2.dtype)]

        if args.dataset == 'visual_ref_graspnet_vlg':
            label_mask = []
            masks = process_masks(sample, frame_size, [0])
            label_mask.append(masks)
            label_mask = torch.stack([torch.stack(o) for t in label_mask for o in t]).transpose(0, 1)
            assert label_mask.shape[2:] == frame_size
            label_mask = mask_transform(label_mask)
            label_mask = label_mask > 0

            print(f"label_mask shape: {label_mask.shape}")

            if label_mask.size(1) == 1:
                data_types = [random.choice(['point', 'box'])]
                # data_types = ['point']
                print("data type: ", data_types[0])
            else:
                point_inds = random.sample(list(range(label_mask.size(1))), round(label_mask.size(1) / 2))
                data_types = ['point' if idx in point_inds else 'box' for idx in range(label_mask.size(1))]

            point_coords, point_labels, point_frames = [], [], []
            prompt_frame_idx = 0
            for obj_idx in range(label_mask.size(1)):
                sample_pool = label_mask.any(dim=(-1, -2))[:, obj_idx].nonzero()[:, 0].tolist()
                area = label_mask[prompt_frame_idx, None, obj_idx, None]
                point_frames.append(prompt_frame_idx)

                if 'point' in data_types[obj_idx]:
                    obj_point_coords, obj_point_labels = get_next_point(area, None, 'uniform', positive_only=True)
                    assert (obj_point_labels == 1).all(), obj_point_labels
                elif 'box' in data_types[obj_idx]:
                    obj_point_coords, obj_point_labels = sample_box_points(area, noise=-1)
                    assert ((obj_point_labels == 2) + (obj_point_labels == 3)).all(), obj_point_labels
                else:
                    raise ValueError(f"unknown data type: {data_types[obj_idx]}")

                point_coords.append(obj_point_coords)
                point_labels.append(obj_point_labels)

            point_frames = [torch.LongTensor(point_frames)]
            data['point_coords'] = [[p.to(device) for p in point_coords]]
            data['point_labels'] = [[p.to(device) for p in point_labels]]
            data['point_frames'] = [[p.to(device) for p in point_frames]]


        try:
            output_ids = model.generate(
                **data,
                do_sample=False,
                temperature=None,
                top_k=None,
                top_p=None,
                repetition_penalty=None,
                max_new_tokens=512)

            assert data.input_ids.size(0) == output_ids.size(0) == 1
            output_ids = output_ids[0, data.input_ids.size(1):]

            if output_ids[-1] == processor.tokenizer.eos_token_id:
                output_ids = output_ids[:-1]

            response = processor.decode(output_ids, clean_up_tokenization_spaces=False)

            assert len(model.seg) >= 1, (len(model.seg), response, output_ids)

            if args.verbose:
                print()
                print(frames.size())
                print(question)
                print(response)
                print(len(model.seg))
                print()
        except Exception as e:
            raise RuntimeError(f'Inference failed on sample {i}, shard {args.index}') from e

        assert model.seg[0].size(0) == 1
        assert model.seg[0].size(1) == frames.size(0) == len(anno['frames'])

        if any(
                key in args.dataset
                for key in ('revos', 'sequence_graspnet_vlg', 'mevis', 'ref_youtube_vos', 'ref_davis17', 'ref_sav', 'groundmore')):
            out = model.seg[0][0].to(torch.uint8)
            out[out > 0] = 255
            out = out.numpy()
            for frm_idx in range(model.seg[0].size(1)):
                path = nncore.join(args.seg_pred_path, anno['vid'], sample['qid'],
                                   nncore.pure_name(anno['frames'][frm_idx]) + '.png')
                nncore.imwrite(out[frm_idx], path)
        elif any(key in args.dataset for key in ('graspnet_vlg', 'cornell_vlg','visual_ref_graspnet_vlg')):
            masks = process_masks(sample, frame_size, [0])
            assert len(masks) == 1  # one <seg> token
            assert len(masks[0]) == model.seg[0][0].size(0) == 1  # one frame
            keep = masks[0][0] != -1
            mask = masks[0][0].bool()
            pred = model.seg[0][0][0].bool()

            f1 = f_measure(pred, mask)
            s = s_measure(pred, mask)

            assert keep.size() == mask.size() == pred.size()
            inter = ((mask * pred) * keep).sum().item()
            union = ((mask + pred) * keep).sum().item()
            iou = 1 if union == 0 else inter / union
            out = dict(vid=anno['vid'], qid=sample['qid'], question=question, response=response, inter=inter, union=union, iou=iou,
                       f1=f1, s=s)

            if 'boxes' in sample:
                assert len(sample['boxes']) == 1, sample['boxes']
                box = get_min_box(pred)
                out['hit'] = False if box is None else bbox_iou(box, torch.Tensor(sample['boxes'][0])).item() >= 0.5


            pred_bbox = model.bbox[0][0][0].detach().cpu().float().numpy()
            gt_bbox = sample["bbox"][0][0]
            box_giou = compute_giou(gt_bbox, pred_bbox)
            box_ciou = compute_ciou(gt_bbox, pred_bbox)
            out['box_giou'] = box_giou
            out['box_ciou'] = box_ciou

            pred_grasp_list = model.grasp_pose[0][0][0].detach().cpu().float().numpy()
            gt_grasp_list = sample["grasps"][0][0]

            # Compare with all GT grasps and keep the best IoU match
            best_iou, best_angle = 0.0, 999
            for gt_points in gt_grasp_list:
                gt_points = np.array(gt_points)
                for pred_points in pred_grasp_list:
                    iou = compute_iou(pred_points, gt_points)
                    _, _, pred_theta, _ = points8_to_rect(pred_points)
                    _, _, gt_theta, _ = points8_to_rect(gt_points)
                    angle_diff = angular_diff(pred_theta, gt_theta)
                    if iou > best_iou:
                        best_iou = iou
                        best_angle = angle_diff

            is_correct = int(best_iou > 0.25 and best_angle < 30)

            out['grasp_iou'] = best_iou
            out['grasp_acc'] = is_correct

            collected.append(out)
        else:
            raise KeyError(f'unknown dataset: {args.dataset}')

        if args.dump > 0 and i % args.dump == 0:
            if 'masks' in sample and 'mask_type' in sample and args.dump_thr > 0:
                num_masks = len(sample['masks']) if sample['mask_type'] == 'image' else len(sample['masks'][0])

                if num_masks != frames.size(0):
                    print(f"Skip incorrect ground truth: {num_masks} {frames.size(0)}")
                    continue

                masks = process_masks(sample, frame_size, range(frames.size(0)))

                jf_scores = []
                for k in range(len(masks)):
                    mask = torch.stack(masks[k]).bool()
                    pred = model.seg[0][k].bool()
                    _, _, jf_score = compute_j_and_f_volume(pred, mask)
                    jf_scores.append(jf_score)

                jf_mean = sum(jf_scores) / len(jf_scores)
                if jf_mean < args.dump_thr:
                    continue

                jf_str = f'_{jf_mean:.3f}'
            else:
                jf_str = ''

            colors = [random_color(rgb=True, maximum=1) for _ in range(model.seg[0].size(0))]

            sample_inds = np.linspace(0, frames.size(0) - 1, 6, dtype=int)

            gifs, jpgs = [], []
            for frm_idx in range(frames.size(0)):
                vis = Visualizer(frames[frm_idx].numpy())

                for obj_idx in range(model.seg[0].size(0)):
                    fig = vis.draw_binary_mask_with_number(
                        model.seg[0][obj_idx, frm_idx].bool().numpy(), color=colors[obj_idx], alpha=0.3)

                    vis.draw_box(box_coord=model.bbox[0][obj_idx, frm_idx].detach().cpu().float().numpy(), edge_color=colors[obj_idx])


                    # print("model.grasp_pose[0]: ", model.grasp_pose[0][obj_idx][frm_idx].shape)
                    grasp_list = model.grasp_pose[0][frm_idx][obj_idx].detach().cpu().float().numpy()
                    # grasp_list = sample["grasps"][0][0]
                    # grasp_list = sample["grasps"][frm_idx][0]
                    rand_indices = np.random.choice(len(grasp_list), min(10, len(grasp_list)), replace=False)
                    # for k in range(len(grasp_list)):
                    for k in rand_indices:
                        curr_box = np.array(grasp_list[k]).reshape(4,2)

                        closed_box = np.vstack([curr_box, curr_box[0]])
                        all_x = closed_box[:,0]
                        all_y = closed_box[:,1]
                        vis.draw_line(all_x, all_y, color="green", linewidth=1)

                        p0, p1, p2, p3 = curr_box
                        c1 = (p1 + p2) / 2
                        c2 = (p0 + p3) / 2

                        vis.draw_line([c1[0], c2[0]], [c1[1], c2[1]], color='red', linewidth=1)

                buffer = io.BytesIO()
                fig.save(buffer)
                buffer.seek(0)
                gif = iio.imread(buffer)
                gifs.append(gif)

                if frm_idx in sample_inds:
                    buffer = io.BytesIO()
                    fig.save(buffer)
                    buffer.seek(0)
                    jpg = Image.open(buffer).convert('RGB')
                    jpgs.append(jpg)
                    buffer.close()

            nncore.mkdir(args.vis_pred_path)
            nncore.mkdir(args.seg_pred_path)

            name = f"{args.index}_{i}_{anno['vid'].replace('/', '_')}"

            # 1: gif video with masks
            iio.imwrite(nncore.join(args.vis_pred_path, f'{name}{jf_str}.gif'), gifs, duration=100, loop=0)

            ws, hs = zip(*(jpg.size for jpg in jpgs))
            img = Image.new('RGB', (sum(ws), max(hs)), color=(255, 255, 255))

            offset = 0
            for jpg in jpgs:
                img.paste(jpg, (offset, 0))
                offset += jpg.width

            # 2: jpg video with masks
            img.save(nncore.join(args.vis_pred_path, f'{name}{jf_str}.jpg'))

    if any(key in args.dataset for key in ('graspnet_vlg', 'cornell_vlg','visual_ref_graspnet_vlg')):
        nncore.dump(to_serializable(collected), nncore.join(args.seg_pred_path, f'output_{args.index}.json'))
