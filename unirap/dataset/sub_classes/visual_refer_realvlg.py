# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import copy
import random
import warnings
from collections import defaultdict

import nncore
import os
import numpy as np
import termplotlib as tpl
import torch
from PIL import Image
from torch.utils.data import Dataset

from sam2.modeling.sam2_utils import get_next_point, sample_box_points
from unirap.constants import REF_TOKEN, SEG_TOKEN
from unirap.dataset.hybrid import DATASETS
from unirap.dataset.utils import build_obj_to_frame_idx, process_masks
from unirap.utils.io import load_frames, load_frames_with_stride

from unirap.utils.transforms_sam import PreprocessResizePadMaskCenter

from .vlg_utils import (
    check_bbox_and_grasps,
    preprocess_bbox_center_padding,
    preprocess_grasp_center_padding_regression,
    preprocess_contacts
)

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

SEG_SENTENCE_PROMPTS = [
    '{} Please provide the segmentation mask.',
    '{} Please respond with the segmentation mask.',
    '{} Output the segmentation mask.',
    '{} Give me the segmentation results directly.',
    '{} Segment the target directly.',
]

SEG_RESPONSES = [
    f'The target is {SEG_TOKEN}.',
    f'The segmentation result is {SEG_TOKEN}.',
    f'Sure, the segmentation mask is {SEG_TOKEN}.',
    f'Sure, it is {SEG_TOKEN}.',
    f'{SEG_TOKEN}.',
]

class VisualRefRealVLGDataset(Dataset):

    def __init__(self, processor, model_args, data_args, training_args, repeat=1):
        super().__init__()

        raw_annos = self.load_annos()

        annos = []
        for anno in raw_annos:
            min_frames, max_frames = data_args.min_video_frames, data_args.max_video_frames
            if min_frames >= 0 and 'frames' in anno and len(anno['frames']) < min_frames:
                continue
            if max_frames >= 0 and 'frames' in anno and len(anno['frames']) > max_frames:
                continue
            annos.append(anno)

        if training_args.local_rank in (0, -1):
            print(f'[{self.SOURCE}]')

            d = [len(a['frames']) for a in annos]
            d, _ = torch.Tensor(d).sort()
            n, r = min(d.size(0), 10), d.flip(0)
            print(f'Top-{n} max number of frames: {[round(r[i].item(), 1) for i in range(n)]}')
            print(f'Top-{n} min number of frames: {[round(d[i].item(), 1) for i in range(n)]}')
            print(f'Average number of frames ({d.size(0)} samples): {round(d.mean().item(), 1)}')

            print('Number of frames histogram:')
            counts, edges = np.histogram(d)
            labels = [f'{edges[i]:.2f} - {edges[i + 1]:.2f}' for i in range(len(edges) - 1)]
            fig = tpl.figure()
            fig.barh(counts, labels)
            fig.show()

        self.annos = annos
        self.raw_length = len(raw_annos)
        self.processor = processor
        self.model_args = model_args
        self.data_args = data_args
        self.training_args = training_args
        self.repeat = repeat


        self.mask_transform = PreprocessResizePadMaskCenter(model_args.sam2_image_size)

    def __len__(self):
        return len(self.annos) * self.repeat

    def __getitem__(self, idx):
        idx = idx % len(self.annos)

        anno = copy.deepcopy(self.annos[idx])

        if anno['frames'][0] is None:
            # case 1: ref_sav dataset
            frames, paths, inds = load_frames_with_stride(
                anno['video_path'],
                every_n_frames=4,
                sample_frames=self.data_args.sample_frames,
                sample_type=self.data_args.sample_type,
                sample_for_llm_only=self.data_args.sample_for_llm_only,
                num_threads=self.data_args.num_threads)
        else:
            # case 2: other datasets
            frames, paths, inds = load_frames(
                anno['frames'],
                sample_frames=self.data_args.sample_frames,
                sample_type=self.data_args.sample_type,
                sample_for_llm_only=self.data_args.sample_for_llm_only)

        frame_size = frames.shape[1:3]

        sample_frames = int(self.data_args.sample_frames.split(',')[-1])
        pixels_factor = max(1, min(int(sample_frames / len(paths)), sample_frames))

        messages = [{
            'role':
            'user',
            'content': [{
                'type': 'video',
                'video': paths,
                'num_threads': self.data_args.num_threads,
                'min_pixels': 128 * 28 * 28,
                'max_pixels': 256 * 28 * 28 * pixels_factor
            }]
        }]

        if isinstance(anno['samples'], dict):
            # special case for instance/semantic segmentation datasets
            masks = [np.array(Image.open(path)) for path in anno['samples']['masks']]
            oids = [oid for oid in np.unique(np.stack(masks)).tolist() if oid not in self.IGNORE_OIDS]
            assert len(oids) > 0, 'empty oids'
            oids = random.sample(oids, min(self.data_args.max_conv_turns, len(oids)))
            samples = []
            for oid in oids:
                sample = dict(type='query', query=self.CLASSES[oid], mask_type='image', masks=masks, oids=[[oid]])
                samples.append(sample)
        elif len(anno['samples']) > 1:
            samples = random.sample(anno['samples'], min(self.data_args.max_conv_turns, len(anno['samples'])))
        else:
            samples = anno['samples']

        label_mask = []
        bbox_tensor = None
        grasp_tensor = None
        contact_tensor = None

        for sample in samples:
            if sample['type'] == 'sentence':
                question = random.choice(SEG_SENTENCE_PROMPTS).format(sample['query'])
                response = random.choice(SEG_RESPONSES)
            elif sample['type'] == 'visual_ref_sentence':
                question = random.choice(REF_IMAGE_SEGMENT_PROMPTS)
                response = random.choice(SEG_RESPONSES)
            if len(messages) == 1:
                messages[0]['content'].append({'type': 'text', 'text': question})
            else:
                messages.append({'role': 'user', 'content': question})

            messages.append({'role': 'assistant', 'content': response})

            masks = process_masks(sample, frame_size, inds)
            label_mask.append(masks)

            if 'bbox' in sample:
                bbox_tensor = preprocess_bbox_center_padding(sample, frame_size, inds, target_size=self.model_args.sam2_image_size)       # [T, N_obj, 4]
            if 'grasps' in sample:
                grasp_tensor = preprocess_grasp_center_padding_regression(sample, frame_size, inds, target_size=self.model_args.sam2_image_size)   # [T, N_obj, N_g, 5]
            if 'contact_points' in sample:
                contact_tensor = preprocess_contacts(sample, frame_size, inds, target_size=self.model_args.sam2_image_size) # [T, N_obj, N_g, 4]

        # label_mask: num_turns * num_turn_obj * num_sampled_frames * height * width
        label_mask = torch.stack([torch.stack(o) for t in label_mask for o in t]).transpose(0, 1)
        assert label_mask.shape[2:] == frame_size
        # label_mask = F.resize(label_mask, (self.model_args.sam2_image_size, self.model_args.sam2_image_size))
        label_mask = self.mask_transform(label_mask)
        label_mask = label_mask > 0

        # label_mask: num_sampled_frames * num_objs * sam2_image_size * sam2_image_size
        if (label_mask == 0).all():
            warnings.warn(f"{anno['source']} {idx} has empty mask")

        if label_mask.size(1) == 1:
            data_types = [random.choice(['point', 'box'])]
        else:
            point_inds = random.sample(list(range(label_mask.size(1))), round(label_mask.size(1) / 2))
            data_types = ['point' if idx in point_inds else 'box' for idx in range(label_mask.size(1))]

        point_coords, point_labels, point_frames = [], [], []
        for obj_idx in range(label_mask.size(1)):
            sample_pool = label_mask.any(dim=(-1, -2))[:, obj_idx].nonzero()[:, 0].tolist()
            prompt_frame_idx = random.choice(sample_pool)
            area = label_mask[prompt_frame_idx, None, obj_idx, None]
            point_frames.append(prompt_frame_idx)

            if 'point' in data_types[obj_idx]:
                obj_point_coords, obj_point_labels = get_next_point(area, None, 'uniform', positive_only=True)
                assert (obj_point_labels == 1).all(), obj_point_labels
            elif 'box' in data_types[obj_idx]:
                obj_point_coords, obj_point_labels = sample_box_points(area)
                assert ((obj_point_labels == 2) + (obj_point_labels == 3)).all(), obj_point_labels
            else:
                raise ValueError(f"unknown data type: {data_types[obj_idx]}")

            point_coords.append(obj_point_coords)
            point_labels.append(obj_point_labels)

        point_frames = [torch.LongTensor(point_frames)]

        if self.data_args.max_num_objects > 0 and label_mask.size(1) > self.data_args.max_num_objects:
            raise ValueError(f'number of masks exceeds limit: {label_mask.size(1)} > {self.data_args.max_num_objects}')

        label_obj_to_frame_idx = build_obj_to_frame_idx(label_mask, self.model_args.sam2_batch_mode)

        meta = dict(
            messages=messages,
            frames=frames,
            frame_size=frame_size,
            label_obj_to_frame_idx=label_obj_to_frame_idx,
            label_mask=label_mask,
            label_bbox=bbox_tensor, # [T, num_objs, 4]
            label_grasp_pose=grasp_tensor, #  [T, num_objs, num_grasps_i, 5]
            label_grasp_contact=contact_tensor, # [T, num_objs, num_grasps_i, 4]
            point_coords=point_coords,
            point_labels=point_labels,
            point_frames=point_frames)

        return meta


@DATASETS.register(name='visual_ref_cornell_vlg')
class VisualRefCornellVLGDataset(VisualRefRealVLGDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/Cornell_VLG'
    SOURCE = 'visual_ref_cornell_vlg'

    @classmethod
    def load_annos(self, split='train'):
        json_dir = os.path.join(self.DATA_ROOT, "metadata")
        json_paths = nncore.ls(json_dir, ext='json', join_path=True, sort=True)
        annos = []

        for json_path in json_paths:
            vid = nncore.pure_name(json_path)
            if not os.path.exists(json_path):
                continue

            data_list = nncore.load(json_path)
            if not data_list:
                continue

            for obj in data_list:
                is_valid, valid_grasps, valid_contacts = check_bbox_and_grasps(obj)
                if not is_valid:
                    continue

                image_path = nncore.join(self.DATA_ROOT, obj.get("image_path", ""))
                mask_path = nncore.join(self.DATA_ROOT, obj.get("mask_path", ""))
                if not os.path.exists(image_path) or not os.path.exists(mask_path):
                    continue

                anno = dict(
                    source=self.SOURCE,
                    data_type='seg_image',
                    frames=[image_path],
                    vid=vid,
                    samples=[]
                 )
                sample = dict(
                    qid=obj.get("object_id", ""),
                    type='visual_ref_sentence',
                    query=obj.get("description", ""),
                    mask_type='image_sep',
                    masks=[[mask_path]],
                    bbox=[[obj.get("bbox", [])]], # [x1, y1, x2, y2]
                    grasps=[[valid_grasps]], # N*[x1,y1, ..., x4, y4]
                    contact_points=[[valid_contacts]], # N*[x1,y1,x2,y2]
                )
                anno['samples'].append(sample)

                if len(anno['samples']) > 0:
                    annos.append(anno)

        return annos


@DATASETS.register(name='visual_ref_jacquard_vlg')
class VisualRefJacquardVLGDataset(VisualRefRealVLGDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/Jacquard_VLG'
    SOURCE = 'visual_ref_jacquard_vlg'

    @classmethod
    def load_annos(self, split='train'):
        metadata_filter_dir = os.path.join(self.DATA_ROOT, "metadata")
        # json_paths = nncore.ls(json_dir, ext='json', join_path=True, sort=True)
        # json_paths = nncore.ls(metadata_filter_dir, ext='json', recursive=True, join_path=True, sort=True)
        import glob

        json_paths = glob.glob(os.path.join(metadata_filter_dir, "**", "*.json"), recursive=True)
        json_paths.sort()
        annos = []

        for json_path in json_paths:
            vid = nncore.pure_name(json_path)
            if not os.path.exists(json_path):
                continue

            data_item = nncore.load(json_path)
            if not data_item:
                continue

            description = data_item.get("name", "")
            if not description:
                continue

            for obj in data_item.get("annos", []):
                is_valid, valid_grasps, valid_contacts = check_bbox_and_grasps(obj, size=(1024, 1024))
                if not is_valid:
                    continue

                image_path = nncore.join(self.DATA_ROOT, obj.get("image_path", ""))
                mask_path = nncore.join(self.DATA_ROOT, obj.get("mask_path", ""))
                if not os.path.exists(image_path) or not os.path.exists(mask_path):
                    continue

                anno = dict(
                    source=self.SOURCE,
                    data_type='seg_image',
                    frames=[image_path],
                    vid=vid,
                    samples=[]
                 )
                sample = dict(
                    qid=obj.get("index", ""),
                    type='visual_ref_sentence',
                    query=description,
                    mask_type='image_sep',
                    masks=[[mask_path]],
                    bbox=[[obj.get("bbox", [])]], # [x1, y1, x2, y2]
                    grasps=[[valid_grasps]], # N*[x1,y1, ..., x4, y4]
                    contact_points=[[valid_contacts]], # N*[x1,y1,x2,y2]
                )
                anno['samples'].append(sample)

                if len(anno['samples']) > 0:
                    annos.append(anno)

        return annos

@DATASETS.register(name='visual_ref_vmrd_vlg')
class VisualRefVMRDVLGDataset(VisualRefRealVLGDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/VMRD_VLG'
    SOURCE = 'visual_ref_vmrd_vlg'

    @classmethod
    def load_annos(self, split='train'):
        json_dir = os.path.join(self.DATA_ROOT, "metadata_filter")
        json_paths = nncore.ls(json_dir, ext='json', join_path=True, sort=True)
        annos = []

        for json_path in json_paths:
            vid = nncore.pure_name(json_path)
            if not os.path.exists(json_path):
                continue

            data_list = nncore.load(json_path)
            if not data_list:
                continue

            for obj in data_list:
                is_valid, valid_grasps, valid_contacts = check_bbox_and_grasps(obj)
                if not is_valid:
                    continue

                image_path = nncore.join(self.DATA_ROOT, obj.get("image_path", ""))
                mask_path = nncore.join(self.DATA_ROOT, obj.get("mask_path", ""))
                if not os.path.exists(image_path) or not os.path.exists(mask_path):
                    continue

                anno = dict(
                    source=self.SOURCE,
                    data_type='seg_image',
                    frames=[image_path],
                    vid=vid,
                    samples=[]
                 )
                sample = dict(
                    qid=obj.get("object_id", ""),
                    type='visual_ref_sentence',
                    query=obj.get("description", ""),
                    mask_type='image_sep',
                    masks=[[mask_path]],
                    bbox=[[obj.get("bbox", [])]], # [x1, y1, x2, y2]
                    grasps=[[valid_grasps]], # N*[x1,y1, ..., x4, y4]
                    contact_points=[[valid_contacts]], # N*[x1,y1,x2,y2]
                )
                anno['samples'].append(sample)

                if len(anno['samples']) > 0:
                    annos.append(anno)

        return annos

@DATASETS.register(name='visual_ref_ocid_vlg')
class VisualRefOCIDVLGDataset(VisualRefRealVLGDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/OCID_VLG'
    SOURCE = 'visual_ref_ocid_vlg'

    @classmethod
    def load_annos(self, split='train'):
        json_dir = os.path.join(self.DATA_ROOT, "metadata_filter")
        json_paths = nncore.ls(json_dir, ext='json', join_path=True, sort=True)
        annos = []

        for json_path in json_paths:
            vid = nncore.pure_name(json_path)
            if not os.path.exists(json_path):
                continue

            data_list = nncore.load(json_path)
            if not data_list:
                continue

            for obj in data_list:
                is_valid, valid_grasps, valid_contacts = check_bbox_and_grasps(obj)
                if not is_valid:
                    continue

                image_path = nncore.join(self.DATA_ROOT, obj.get("image_path", ""))
                mask_path = nncore.join(self.DATA_ROOT, obj.get("mask_path", ""))
                if not os.path.exists(image_path) or not os.path.exists(mask_path):
                    continue

                anno = dict(
                    source=self.SOURCE,
                    data_type='seg_image',
                    frames=[image_path],
                    vid=vid,
                    samples=[]
                 )
                sample = dict(
                    qid=obj.get("object_id", ""),
                    type='visual_ref_sentence',
                    query=obj.get("description", ""),
                    mask_type='image_id',
                    masks=[[mask_path]],
                    bbox=[[obj.get("bbox", [])]], # [x1, y1, x2, y2]
                    grasps=[[valid_grasps]], # N*[x1,y1, ..., x4, y4]
                    contact_points=[[valid_contacts]], # N*[x1,y1,x2,y2]
                )
                anno['samples'].append(sample)

                if len(anno['samples']) > 0:
                    annos.append(anno)

        return annos

@DATASETS.register(name='visual_ref_graspnet_vlg')
class VisualRefGraspNetVLGDataset(VisualRefRealVLGDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/GraspNet_VLG'
    SOURCE = 'visual_ref_graspnet_vlg'

    @classmethod
    def load_annos(self, split='train'):
        split_ranges = {
            "train": range(0, 100),
            "seen": range(100, 130),
            "similar": range(130, 160),
            "novel": range(160, 190),
        }

        target_split = split if split in split_ranges else "seen"
        scene_range = split_ranges[target_split]

        camera_mode = "kinect"
        metadata_filter_dir = os.path.join(self.DATA_ROOT, "metadata_filter", camera_mode)

        annos = []

        for scene_id in scene_range:
            scene_name = f"scene_{scene_id:04d}"
            scene_dir = os.path.join(metadata_filter_dir, scene_name)

            if not os.path.exists(scene_dir):
                continue

            if target_split == "train":
                # For training, load all JSON files in the scene directory
                json_paths = nncore.ls(scene_dir, ext='json', join_path=True, sort=True)
            else:
                # For evaluation splits, only load the first frame (0000.json)
                specific_json = os.path.join(scene_dir, "0000.json")
                json_paths = [specific_json] if os.path.exists(specific_json) else []

            for json_path in json_paths:
                image_name = nncore.pure_name(json_path)
                data_list = nncore.load(json_path)

                if not data_list:
                    continue

                for obj in data_list:
                    is_valid, valid_grasps, valid_contacts = check_bbox_and_grasps(obj)
                    if not is_valid:
                        continue

                    image_path = nncore.join(self.DATA_ROOT, obj.get("image_path", ""))
                    mask_path = nncore.join(self.DATA_ROOT, obj.get("mask_path", ""))
                    if not os.path.exists(image_path) or not os.path.exists(mask_path):
                        continue

                    # Maintain the framework's standard format
                    anno = dict(
                        source=self.SOURCE,
                        data_type='seg_image',
                        frames=[image_path],
                        vid=f"{scene_name}_{image_name}",
                        samples=[]
                    )

                    sample = dict(
                        qid=obj.get("object_id", ""),
                        type='visual_ref_sentence',
                        query=obj.get("description", ""),
                        mask_type='image_sep',
                        masks=[[mask_path]],
                        bbox=[[obj.get("bbox", [])]], # [x1, y1, x2, y2]
                        grasps=[[valid_grasps]], # N*[x1,y1, ..., x4, y4]
                        contact_points=[[valid_contacts]], # N*[x1,y1,x2,y2]
                    )
                    anno['samples'].append(sample)

                if len(anno['samples']) > 0:
                    annos.append(anno)
        return annos