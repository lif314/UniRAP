# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import copy
import random
import re
import warnings
from collections import OrderedDict, defaultdict

import nncore
import math
import os
import numpy as np
import termplotlib as tpl
import torch
import torchvision.transforms.functional as F
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset

from unirap.constants import SEG_TOKEN
from unirap.dataset.hybrid import DATASETS
from unirap.dataset.utils import build_obj_to_frame_idx, process_masks
from unirap.utils.io import load_frames, load_frames_with_stride
from .utils import REFER
from unirap.utils.transforms_sam import PreprocessResizePadMaskCenter

from .vlg_utils import (
    check_bbox_and_grasps,
    preprocess_bbox_center_padding,
    # preprocess_grasp_padding_leftup,
    # preprocess_grasp_resize,
    # preprocess_grasp_center_padding,
    preprocess_grasp_center_padding_regression,
    preprocess_grasp_center_padding_gaussian,
    preprocess_contacts
)

SEG_EXPLANATORY_PROMPTS = [
    '{} Please provide the segmentation mask and explain why.',
    '{} Respond with the segmentation mask and explain the reason.',
    '{} Output the segmentation mask and give some explanations.',
    '{} Provide the segmentation mask while answering the question.',
    '{} Segment the relevant target and answer the question.',
]

SEG_SENTENCE_PROMPTS = [
    '{} Please provide the segmentation mask.',
    '{} Please respond with the segmentation mask.',
    '{} Output the segmentation mask.',
    '{} Give me the segmentation results directly.',
    '{} Segment the target directly.',
]

SEG_QUESTION_PROMPTS = [
    '{} Please answer the question and provide the segmentation mask.',
    '{} Please associate your answer with the segmentation mask.',
    '{} Answer the question and provide the corresponding segmentation mask.',
    '{} Give me the answer and segment the target.',
    '{} Provide a short answer while segmenting the relevant object.',
]

SEG_DESCRIPTION_PROMPTS = [
    'Please segment the object according to the description: {}',
    'Segment the target according to the description: {}',
    'Analyze the following sentences and provide the corresponding segmentation mask: {}',
    'Given the description: {} Output the corresponding segmentation mask.',
    'Segment the target according to the description: {}',
]

SEG_IMAGE_QUERY_PROMPTS = [
    'Can you segment the {} in this image?',
    'Please segment the {} in this image.',
    'Can you find the {} in the image?',
    'Segment the {} in the image.',
    'Track the {} in this image.',
    'Where is the {} in this image? Please respond with the segmentation mask.',
    'What is the {}? Please output the segmentation mask.',
]

SEG_VIDEO_QUERY_PROMPTS = [
    'Can you segment the {} in this video?',
    'Please segment the {} in this video.',
    'Can you find the {} in the video?',
    'Segment the {} in the video.',
    'Track the {} in this video.',
    'Where is the {} in this video? Please respond with the segmentation mask.',
    'What is the {}? Please output the segmentation mask.',
]

SEG_RESPONSES = [
    f'The target is {SEG_TOKEN}.',
    f'The segmentation result is {SEG_TOKEN}.',
    f'Sure, the segmentation mask is {SEG_TOKEN}.',
    f'Sure, it is {SEG_TOKEN}.',
    f'{SEG_TOKEN}.',
]

# Robotic Perception & Manipulation Prompts
SEG_ROBOTIC_PROMPTS = [
    'Please segment the object according to the description: {}',
    'Give me the mask for grasping according to the description: {}',
    'Grasp the object according to the description: {}',
    'Pick up the object according to the description: {}',
    'Segment and locate the target according to the description: {}',
    'Give me the segmentation according to the description: {}',
    'Prepare to grasp according to the description: {}',
    'Identify and pick up according to the description: {}',
]

# Optional: Specialized Responses for Robotics
SEG_ROBOTIC_RESPONSES = [
    f'The object to be grasped is {SEG_TOKEN}.',
    f'Target locked. The segmentation for the grasp is {SEG_TOKEN}.',
    f'Found it. Here is the mask for manipulation: {SEG_TOKEN}.',
    f'The robot should target this area: {SEG_TOKEN}.'
]

class RealVLGDataset(Dataset):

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

        # self.mask_transform = PreprocessResizePadMask(model_args.sam2_image_size)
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
            if sample['type'] == 'query':
                if isinstance(sample['query'], tuple):
                    obj, par = sample['query']
                    query = f'{obj} {par}' if random.random() < 0.5 else f'{par} of the {obj}'
                else:
                    query = sample['query'].strip('.')
                query = query[0].lower() + query[1:]
                for key in ('the ', 'an ', 'a '):
                    if query.startswith(key):
                        query = query[len(key):]
                template = SEG_IMAGE_QUERY_PROMPTS if 'image' in anno['data_type'] else SEG_VIDEO_QUERY_PROMPTS
                question = random.choice(template).format(query)
                response = random.choice(SEG_RESPONSES)
            elif sample['type'] == 'sentence':
                question = random.choice(SEG_SENTENCE_PROMPTS).format(sample['query'])
                response = random.choice(SEG_RESPONSES)
            elif sample['type'] == 'robotic':
                question = random.choice(SEG_ROBOTIC_PROMPTS).format(sample['query'])
                response = random.choice(SEG_ROBOTIC_RESPONSES)
            elif sample['type'] == 'explanatory':
                question = random.choice(SEG_EXPLANATORY_PROMPTS).format(sample['query'])
                response = random.choice(SEG_RESPONSES) + ' ' + sample['answer']
            elif sample['type'] == 'question':
                question = random.choice(SEG_QUESTION_PROMPTS).format(sample['query'])
                response = f"{sample['answer']} {SEG_TOKEN}."
            elif sample['type'] == 'description':
                question = random.choice(SEG_DESCRIPTION_PROMPTS).format(sample['query'])
                response = random.choice(SEG_RESPONSES)
            else:
                raise KeyError(f'unknown sample type: {sample}')

            if len(messages) == 1:
                messages[0]['content'].append({'type': 'text', 'text': question})
            else:
                messages.append({'role': 'user', 'content': question})

            messages.append({'role': 'assistant', 'content': response})

            masks = process_masks(sample, frame_size, inds)
            label_mask.append(masks)

            if 'bbox' in sample:
                # bbox_tensor = preprocess_bbox_resize(sample, frame_size, inds, target_size=self.model_args.sam2_image_size)       # [T, N_obj, 4]
                # bbox_tensor = preprocess_bbox_leftup_padding(sample, frame_size, inds, target_size=self.model_args.sam2_image_size)       # [T, N_obj, 4]
                bbox_tensor = preprocess_bbox_center_padding(sample, frame_size, inds, target_size=self.model_args.sam2_image_size)       # [T, N_obj, 4]
            if 'grasps' in sample:
                # grasp_tensor = preprocess_grasp_resize(sample, frame_size, inds, target_size=self.model_args.sam2_image_size)   # [T, N_obj, N_g, 5]
                # grasp_tensor = preprocess_grasp_center_padding(sample, frame_size, inds, target_size=self.model_args.sam2_grasp_map_size)   # [T, N_obj, N_g, 5]
                # grasp_tensor = preprocess_grasp_center_padding_gaussian(sample, frame_size, inds, target_size=self.model_args.sam2_grasp_map_size)   # [T, N_obj, N_g, 5]
                grasp_tensor = preprocess_grasp_center_padding_regression(sample, frame_size, inds, target_size=self.model_args.sam2_image_size)   # [T, N_obj, N_g, 5]
            else:
                grasp_tensor = torch.zeros((len(inds), 0, 0, 5), dtype=torch.float32)
            if 'contact_points' in sample:
                contact_tensor = preprocess_contacts(sample, frame_size, inds, target_size=self.model_args.sam2_image_size) # [T, N_obj, N_g, 4]
            else:
                contact_tensor = torch.zeros((len(inds), 0, 0, 4), dtype=torch.float32)

        # label_mask: num_turns * num_turn_obj * num_sampled_frames * height * width
        label_mask = torch.stack([torch.stack(o) for t in label_mask for o in t]).transpose(0, 1)
        assert label_mask.shape[2:] == frame_size
        # print("Original label_mask shape:", label_mask.shape) # torch.Size([1, 1, 480, 640])
        # label_mask = F.resize(label_mask, (self.model_args.sam2_image_size, self.model_args.sam2_image_size))
        label_mask = self.mask_transform(label_mask) # [T, num_objs, sam2_image_size, sam2_image_size]
        # print("Transformed label_mask shape:", label_mask.shape) # torch.Size([1, 1, 768, 768])
        label_mask = label_mask > 0

        # label_mask: num_sampled_frames * num_objs * sam2_image_size * sam2_image_size
        if (label_mask == 0).all():
            warnings.warn(f"{anno['source']} {idx} has empty mask")

        # print(f"label_mask.shape: {label_mask.shape}") # [1, 1, 768, 768]
        # print(f"label_bbox.shape: {bbox_tensor.shape}") # [1, num_objs, 4]
        # print(f"label_grasp.shape: {grasp_tensor.shape}") # [1, num_objs, num_grasps_i, 5]
        # print(f"label_contact.shape: {contact_tensor.shape}") # [1, num_objs, num_contacts_i, 4]

        if self.data_args.max_num_objects > 0 and label_mask.size(1) > self.data_args.max_num_objects:
            raise ValueError(f'number of masks exceeds limit: {label_mask.size(1)} > {self.data_args.max_num_objects}')

        label_obj_to_frame_idx = build_obj_to_frame_idx(label_mask, self.model_args.sam2_batch_mode)

        # print("frames.shape:", frames.shape)
        meta = dict(
            messages=messages,
            frames=frames, # [T,H,W,3]
            frame_size=frame_size,
            label_obj_to_frame_idx=label_obj_to_frame_idx,
            label_mask=label_mask, # [T,num_objs,H,W]
            label_bbox=bbox_tensor, # [T, num_objs, 4]
            label_grasp_pose=grasp_tensor, #  [T, num_objs, num_grasps_i, 5]
            label_grasp_contact=contact_tensor, # [T, num_objs, num_grasps_i, 4]
        )
        return meta


@DATASETS.register(name='cornell_vlg')
class CornellVLGDataset(RealVLGDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/Cornell_VLG'
    SOURCE = 'cornell_vlg'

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
                    type='description',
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


@DATASETS.register(name='jacquard_vlg')
class JacquardVLGDataset(RealVLGDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/Jacquard_VLG'
    SOURCE = 'jacquard_vlg'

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
                    type='robotic',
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

@DATASETS.register(name='vmrd_vlg')
class VMRDVLGDataset(RealVLGDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/VMRD_VLG'
    SOURCE = 'vmrd_vlg'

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
                    type='description',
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

@DATASETS.register(name='ocid_vlg')
class OCIDVLGDataset(RealVLGDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/OCID_VLG'
    SOURCE = 'ocid_vlg'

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
                    type='description',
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

@DATASETS.register(name='graspnet_vlg')
class GraspNetVLGDataset(RealVLGDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/GraspNet_VLG'
    SOURCE = 'graspnet_vlg'

    @classmethod
    def load_annos(self, split='train'):
        split_ranges = {
            "train": range(0, 100),
            "seen": range(100, 130),
            "similar": range(130, 160),
            "novel": range(160, 190),
        }

        scene_range = split_ranges[split]

        camera_mode = "kinect"
        metadata_filter_dir = os.path.join(self.DATA_ROOT, "metadata_filter", camera_mode)

        annos = []

        for scene_id in scene_range:
            scene_name = f"scene_{scene_id:04d}"
            scene_dir = os.path.join(metadata_filter_dir, scene_name)

            if not os.path.exists(scene_dir):
                continue

            if split == "train":
                # For training, load all JSON files in the scene directory
                json_paths = nncore.ls(scene_dir, ext='json', join_path=True, sort=True)
            else:
                # For evaluation splits, only load the first frame (0000.json)
                # specific_json = os.path.join(scene_dir, "0000.json")
                # json_paths = [specific_json] if os.path.exists(specific_json) else []
                json_paths = nncore.ls(scene_dir, ext='json', join_path=True, sort=True)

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
                        type='description',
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

@DATASETS.register(name='sequence_graspnet_vlg')
class SequenceGraspNetVLGDataset(RealVLGDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/GraspNet_VLG'
    SOURCE = 'sequence_graspnet_vlg'
    NUM_FRAMES = 8

    @classmethod
    def load_annos(cls, split='train'):
        split_ranges = {
            "train":   range(0,   100),
            "seen":    range(100, 130),
            "similar": range(130, 160),
            "novel":   range(160, 190),
        }

        scene_range = split_ranges[split]
        camera_mode = "kinect"
        metadata_filter_dir = os.path.join(cls.DATA_ROOT, "metadata_filter", camera_mode)

        annos = []

        for scene_id in scene_range:
            scene_name = f"scene_{scene_id:04d}"
            scene_dir  = os.path.join(metadata_filter_dir, scene_name)

            if not os.path.exists(scene_dir):
                continue

            json_paths = nncore.ls(scene_dir, ext='json', join_path=True, sort=True)

            # ── 收集每个 object_id 在所有帧中的数据 ──────────────────────
            # obj_tracks: {object_id: [(image_name, image_path, mask_path, obj_dict), ...]}
            obj_tracks = defaultdict(list)

            for json_path in json_paths:
                image_name = nncore.pure_name(json_path)   # e.g. "0000"
                data_list  = nncore.load(json_path)

                if not data_list:
                    continue

                for obj in data_list:
                    is_valid, valid_grasps, valid_contacts = check_bbox_and_grasps(obj)
                    if not is_valid:
                        continue

                    image_path = nncore.join(cls.DATA_ROOT, obj.get("image_path", ""))
                    mask_path  = nncore.join(cls.DATA_ROOT, obj.get("mask_path",  ""))
                    if not os.path.exists(image_path) or not os.path.exists(mask_path):
                        continue

                    object_id = obj.get("object_id", "")
                    obj_tracks[object_id].append((
                        image_name, image_path, mask_path,
                        obj, valid_grasps, valid_contacts
                    ))

            # ── 对每个 object_id 构造一条视频序列 anno ────────────────────
            for object_id, track in obj_tracks.items():
                # 按帧名排序（json_paths 已排序，但防御性再排一次）
                track.sort(key=lambda x: x[0])

                n = len(track)
                if n == 0:
                    continue

                # ---------- 采样策略 ----------
                if split == 'train':
                    # 训练：帧数不足时重复采样，足够时随机不放回采 NUM_FRAMES 帧
                    if n < cls.NUM_FRAMES:
                        # 随机有放回补齐，但保持有序
                        chosen_indices = sorted(
                            random.choices(range(n), k=cls.NUM_FRAMES)
                        )
                    else:
                        chosen_indices = sorted(
                            random.sample(range(n), cls.NUM_FRAMES)
                        )
                else:
                    # 评估：均匀采样，保证可复现
                    if n <= cls.NUM_FRAMES:
                        # 全部帧（不足时重复）
                        step = 1
                        chosen_indices = [
                            min(i * n // cls.NUM_FRAMES, n - 1)
                            for i in range(cls.NUM_FRAMES)
                        ] if n < cls.NUM_FRAMES else list(range(n))
                    else:
                        # 均匀间隔取 NUM_FRAMES 帧
                        chosen_indices = [
                            i * (n - 1) // (cls.NUM_FRAMES - 1)
                            for i in range(cls.NUM_FRAMES)
                        ]

                selected = [track[i] for i in chosen_indices]

                # ---------- 组装 anno ----------
                frames     = [item[1] for item in selected]   # image paths
                masks      = [[item[2]] for item in selected] # [[mask_path], ...]
                bboxes     = [[item[3].get("bbox", [])] for item in selected]
                grasps     = [[item[4]] for item in selected]
                contacts   = [[item[5]] for item in selected]

                # query / description：取第一帧的描述（同一 object_id 描述相同）
                query = selected[0][3].get("description", "")

                anno = dict(
                    source=cls.SOURCE,
                    data_type='seg_video',          # <── 视频类型
                    frames=frames,                  # List[str], 长度 = NUM_FRAMES
                    vid=f"{scene_name}_{object_id}",
                    samples=[dict(
                        qid=object_id,
                        type='description',
                        query=query,
                        mask_type='image_sep',      # 每帧独立 mask
                        masks=masks,                # List[List[str]], T x 1
                        bbox=bboxes,                # List[List[bbox]], T x 1
                        grasps=grasps,              # List[List[N*8]], T x 1
                        contact_points=contacts,    # List[List[N*4]], T x 1
                    )]
                )
                annos.append(anno)

        return annos

@DATASETS.register(name='vlg_paco_lvis')
class VLG_PACOLVISDataset(RealVLGDataset):

    ANNO_PATH_TRAIN = 'data/lisa/vlpart/paco/annotations/paco_lvis_v1_train.json'
    ANNO_PATH_VALID = 'data/lisa/vlpart/paco/annotations/paco_lvis_v1_val.json'

    DATA_ROOT_TRAIN = 'data/lisa/coco'
    DATA_ROOT_VALID = 'data/lisa/coco'

    SOURCE = 'vlg_paco_lvis'

    @classmethod
    def load_annos(self, split='train'):
        if split == 'train':
            api = COCO(self.ANNO_PATH_TRAIN)
            data_root = self.DATA_ROOT_TRAIN
        else:
            api = COCO(self.ANNO_PATH_VALID)
            data_root = self.DATA_ROOT_VALID

        classes = api.loadCats(api.getCatIds())
        class_map = dict()

        for cat in classes:
            name = cat['name'].strip().split(':')
            assert len(name) in (1, 2)

            if len(name) == 1:
                name = name[0].split('_(')[0]
            else:
                name = name[0].split('_(')[0], name[1].split('_(')[0]

            class_map[cat['id']] = name

        img_ids = api.getImgIds()

        annos = []
        for img_id in img_ids:
            img = api.loadImgs([img_id])[0]

            ann_ids = api.getAnnIds(imgIds=img['id'])
            anns = api.loadAnns(ann_ids)

            anno = dict(
                source=self.SOURCE,
                data_type='seg_image',
                frames=[nncore.join(data_root, img['file_name'])],
                vid=nncore.pure_name(img['file_name']),
                samples=[])
            for ann in anns:
                box = ann['bbox']
                sample = dict(
                    type='query',
                    query=class_map[ann['category_id']],
                    mask_type='rle',
                    masks=[[[ann['segmentation']]]],
                    bbox=[[[box[0], box[1], box[0] + box[2], box[1] + box[3]]]], # [x1, y1, x2, y2]
                    height=img['height'],
                    width=img['width'])
                anno['samples'].append(sample)

            if len(anno['samples']) > 0:
                annos.append(anno)

        return annos


@DATASETS.register(name='vlg_pascal_part')
class VLG_PASCALPartDataset(VLG_PACOLVISDataset):

    ANNO_PATH_TRAIN = 'data/lisa/vlpart/pascal_part/train.json'

    DATA_ROOT_TRAIN = 'data/lisa/vlpart/pascal_part/VOCdevkit/VOC2010/JPEGImages'

    SOURCE = 'vlg_pascal_part'


@DATASETS.register(name='vlg_refcoco')
class VLG_RefCOCODataset(RealVLGDataset):

    DATASET = 'refcoco'
    SPLITBY = 'unc'

    ANNO_ROOT = 'data/lisa/refer_seg'

    DATA_ROOT = 'data/lisa/refer_seg/images/mscoco/images/train2014'

    SOURCE = 'vlg_refcoco'

    @classmethod
    def load_annos(self, split='train'):
        api = REFER(self.ANNO_ROOT, dataset=self.DATASET, splitBy=self.SPLITBY)

        ref_ids = api.getRefIds(split=split)
        refs = api.loadRefs(ref_ids=ref_ids)

        img_to_refs = defaultdict(list)
        for ref in refs:
            img_to_refs[ref['image_id']].append(ref)

        img_ids = api.getImgIds(ref_ids=ref_ids)
        assert set(img_ids) == set(img_to_refs.keys()), (len(img_ids), len(img_to_refs))

        annos = []
        for img_id, refs in img_to_refs.items():
            img = api.Imgs[img_id]

            anno = dict(
                source=self.SOURCE,
                data_type='seg_image',
                frames=[nncore.join(self.DATA_ROOT, img['file_name'])],
                vid=nncore.pure_name(img['file_name']),
                samples=[])

            for ref in refs:
                ann = api.refToAnn[ref['ref_id']]
                seg = ann['segmentation']
                box = ann['bbox']

                for sent in ref['sentences']:
                    sample = dict(qid=sent['sent_id'], type='query', query=sent['sent'])
                    sample['mask_type'] = 'rle'
                    sample['masks'] = [[[seg]]] if isinstance(seg[0], list) else [[seg]]
                    sample['bbox'] = [[[box[0], box[1], box[0] + box[2], box[1] + box[3]]]] # [x1, y1, x2, y2]
                    sample['height'] = img['height']
                    sample['width'] = img['width']
                    assert any(any(o is not None for o in m) for m in sample['masks'][0])
                    anno['samples'].append(sample)

            if len(anno['samples']) > 0:
                annos.append(anno)

        if split != 'train':
            annos = [[{k: [s] if k == 'samples' else v for k, v in a.items()} for s in a['samples']] for a in annos]
            annos = nncore.flatten(annos)

        return annos


@DATASETS.register(name='vlg_refcoco+')
class VLG_RefCOCOPlusDataset(VLG_RefCOCODataset):

    DATASET = 'refcoco+'
    SPLITBY = 'unc'

    SOURCE = 'vlg_refcoco+'


@DATASETS.register(name='vlg_refcocog')
class VLG_RefCOCOGDataset(VLG_RefCOCODataset):

    DATASET = 'refcocog'
    SPLITBY = 'umd'

    SOURCE = 'vlg_refcocog'


@DATASETS.register(name='vlg_refclef')
class VLG_RefClefDataset(VLG_RefCOCODataset):

    DATASET = 'refclef'
    SPLITBY = 'unc'

    DATA_ROOT = 'data/lisa/refer_seg/images/saiapr_tc-12'

    SOURCE = 'vlg_refclef'
