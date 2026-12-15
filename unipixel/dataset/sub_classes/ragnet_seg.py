# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import copy
import random
import re
import os
import warnings
from collections import OrderedDict, defaultdict

import nncore
import numpy as np
import termplotlib as tpl
import torch
import torchvision.transforms.functional as F
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset

from unipixel.constants import SEG_TOKEN
from unipixel.dataset.hybrid import DATASETS
from unipixel.dataset.utils import build_obj_to_frame_idx, process_masks
from unipixel.utils.io import load_frames, load_frames_with_stride
from .utils import REFER

from unipixel.utils.transforms import PreprocessResizePadMaskCenter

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
    'Given the description: {} Where is the described object in this video?',
    'Find the object according to the description: {}',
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

AFFORDANCE_QUESTION_LIST = [
    "Can you segment the affordance map of {} in this image?",
    "Please segment the affordance map of {} in this image.",
    "What is the affordance map of {} in this image? Please respond with segmentation mask.",
    "What is the affordance map of {} in this image? Please output segmentation mask.",
]

AFFORDANCE_ANSWER_LIST = [
    f"It is {SEG_TOKEN}.",
    f"Sure, {SEG_TOKEN}.",
    f"Sure, it is {SEG_TOKEN}.",
    f"Sure, the affordance map is {SEG_TOKEN}.",
    f"{SEG_TOKEN}.",
]

REASON_AFFORDANCE_ANSWER_LIST = [
    f'The target is {SEG_TOKEN}.',
    f"It is {SEG_TOKEN}.",
    f"The affordance map is {SEG_TOKEN}.",
    f'The segmentation result is {SEG_TOKEN}.',
    f"The segmentation mask is {SEG_TOKEN}.",
    f"{SEG_TOKEN}.",
]

class RAGSegmentationDataset(Dataset):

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
            elif sample['type'] == 'explanatory':
                question = random.choice(SEG_EXPLANATORY_PROMPTS).format(sample['query'])
                response = random.choice(SEG_RESPONSES) + ' ' + sample['answer']
            elif sample['type'] == 'question':
                question = random.choice(SEG_QUESTION_PROMPTS).format(sample['query'])
                response = f"{sample['answer']} {SEG_TOKEN}."
            elif sample['type'] == 'description':
                question = random.choice(SEG_DESCRIPTION_PROMPTS).format(sample['query'])
                response = random.choice(SEG_RESPONSES)
            elif sample['type'] == 'affordance':
                question = random.choice(AFFORDANCE_QUESTION_LIST).format(sample['query'])
                response = random.choice(AFFORDANCE_ANSWER_LIST)
            elif sample['type'] == 'reason_affordance':
                question = sample['question']
                seg_response = random.choice(REASON_AFFORDANCE_ANSWER_LIST)
                response = f"{sample['answer']} {seg_response}."
            else:
                raise KeyError(f'unknown sample type: {sample}')

            if len(messages) == 1:
                messages[0]['content'].append({'type': 'text', 'text': question})
            else:
                messages.append({'role': 'user', 'content': question})

            messages.append({'role': 'assistant', 'content': response})

            masks = process_masks(sample, frame_size, inds)
            label_mask.append(masks)

        # label_mask: num_turns * num_turn_obj * num_sampled_frames * height * width
        label_mask = torch.stack([torch.stack(o) for t in label_mask for o in t]).transpose(0, 1)
        assert label_mask.shape[2:] == frame_size
        # label_mask = F.resize(label_mask, (self.model_args.sam2_image_size, self.model_args.sam2_image_size))
        label_mask = self.mask_transform(label_mask)
        label_mask = label_mask > 0

        # label_mask: num_sampled_frames * num_objs * sam2_image_size * sam2_image_size
        if (label_mask == 0).all():
            warnings.warn(f"{anno['source']} {idx} has empty mask")

        if self.data_args.max_num_objects > 0 and label_mask.size(1) > self.data_args.max_num_objects:
            raise ValueError(f'number of masks exceeds limit: {label_mask.size(1)} > {self.data_args.max_num_objects}')

        label_obj_to_frame_idx = build_obj_to_frame_idx(label_mask, self.model_args.sam2_batch_mode)

        meta = dict(
            messages=messages,
            frames=frames,
            frame_size=frame_size,
            label_obj_to_frame_idx=label_obj_to_frame_idx,
            label_mask=label_mask)

        return meta

# aff_seg_data="handal||openx||egoobjects||graspnet||rlbench"
@DATASETS.register(name='ragnet_openx')
class RAGNetOpenXDataset(RAGSegmentationDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/RAGNet'
    SOURCE = 'ragnet_openx'

    @classmethod
    def load_annos(self, split='train'):
        json_path = nncore.join(self.DATA_ROOT, "data", "openx_train.json")
        data_list = nncore.load(json_path)
        annos = []
        for obj in data_list:
            image_path = nncore.join(self.DATA_ROOT, obj.get("frame_path", ""))
            mask_path = nncore.join(self.DATA_ROOT, obj.get("mask_path", ""))
            if not os.path.exists(image_path) or not os.path.exists(mask_path):
                continue

            vid = obj.get("vid")
            anno = dict(
                source=self.SOURCE,
                data_type='seg_image',
                frames=[image_path],
                vid=f"openx_{vid}",
                samples=[]
                )
            sample = dict(
                qid=vid,
                type='affordance',
                query=obj.get("task_object_class", ""),
                mask_type='image_sep',
                masks=[[mask_path]],
            )
            anno['samples'].append(sample)

            if len(anno['samples']) > 0:
                annos.append(anno)
        return annos


# aff_seg_data="handal||openx||egoobjects||graspnet||rlbench"
@DATASETS.register(name='ragnet_rlbench')
class RAGNetRLBenchDataset(RAGSegmentationDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/RAGNet'
    SOURCE = 'ragnet_rlbench'

    @classmethod
    def load_annos(self, split='train'):
        json_path = nncore.join(self.DATA_ROOT, "data", "rlbench_train.json")
        data_list = nncore.load(json_path)
        annos = []
        for obj in data_list:
            image_path = nncore.join(self.DATA_ROOT, obj.get("frame_path", ""))
            mask_path = nncore.join(self.DATA_ROOT, obj.get("mask_path", ""))
            if not os.path.exists(image_path) or not os.path.exists(mask_path):
                continue

            vid = nncore.pure_name(image_path)
            anno = dict(
                source=self.SOURCE,
                data_type='seg_image',
                frames=[image_path],
                vid=f"rlbench_{vid}",
                samples=[]
                )
            sample = dict(
                qid=vid,
                type='affordance',
                query=obj.get("task_object_class", ""),
                mask_type='image_sep',
                masks=[[mask_path]],
            )
            anno['samples'].append(sample)

            if len(anno['samples']) > 0:
                annos.append(anno)
        return annos


# aff_seg_data="handal||openx||egoobjects||graspnet||rlbench"
@DATASETS.register(name='ragnet_egoobjects')
class RAGNetEgoDataset(RAGSegmentationDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/RAGNet'
    SOURCE = 'ragnet_egoobjects'

    @classmethod
    def load_annos(self, split='train'):
        json_path = nncore.join(self.DATA_ROOT, "data", "egoobjects_train.json")
        data_list = nncore.load(json_path)
        annos = []
        for obj in data_list:
            image_path = nncore.join(self.DATA_ROOT, obj.get("frame_path", ""))
            mask_path = nncore.join(self.DATA_ROOT, obj.get("mask_path", ""))
            if not os.path.exists(image_path) or not os.path.exists(mask_path):
                continue

            vid = nncore.pure_name(image_path)
            anno = dict(
                source=self.SOURCE,
                data_type='seg_image',
                frames=[image_path],
                vid=f"egoobj_{vid}",
                samples=[]
                )
            sample = dict(
                qid=vid,
                type='affordance',
                query=obj.get("task_object_class", ""),
                mask_type='image_sep',
                masks=[[mask_path]],
            )
            anno['samples'].append(sample)

            if len(anno['samples']) > 0:
                annos.append(anno)
        return annos

# aff_seg_data="handal||openx||egoobjects||graspnet||rlbench"
@DATASETS.register(name='ragnet_handal')
class RAGNetHandalDataset(RAGSegmentationDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/RAGNet'
    SOURCE = 'ragnet_handal'

    @classmethod
    def load_annos(self, split='train'):
        if split == "train":
            json_path = nncore.join(self.DATA_ROOT, "data", "handal_train_filtered.json")
        elif split == "test":
            json_path = nncore.join(self.DATA_ROOT, "data", "handal_test_filtered.json")
        elif split == "test_mini":
            json_path = nncore.join(self.DATA_ROOT, "data", "handal_val_mini_filtered.json")

        data_list = nncore.load(json_path)
        annos = []
        for obj in data_list:
            image_path = nncore.join(self.DATA_ROOT, obj.get("frame_path", ""))

            mask_path = nncore.join(self.DATA_ROOT, obj.get("mask_path", ""))

            if not os.path.exists(image_path) or not os.path.exists(mask_path):
                continue

            vid = nncore.pure_name(image_path)
            anno = dict(
                source=self.SOURCE,
                data_type='seg_image',
                frames=[image_path],
                vid=f"handal_{vid}",
                samples=[]
                )
            sample = dict(
                qid=vid,
                type='affordance',
                query=obj.get("task_object_class", ""),
                mask_type='image_sep',
                masks=[[mask_path]],
            )
            anno['samples'].append(sample)

            if len(anno['samples']) > 0:
                annos.append(anno)
        return annos

# aff_seg_data="handal||openx||egoobjects||graspnet||rlbench"
@DATASETS.register(name='ragnet_graspnet')
class RAGNetGraspNetDataset(RAGSegmentationDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/RAGNet'
    SOURCE = 'ragnet_graspnet'
    # No GT Mask Ids
    IGNORE_IDS = ["32"]

    @classmethod
    def load_annos(self, split='train'):
        if split == 'train':
            json_path = nncore.join(self.DATA_ROOT, "data", "graspnet_train.json")
        elif split == 'val_seen':
            json_path = nncore.join(self.DATA_ROOT, "data", "graspnet_test_seen_val_list.json")
        elif split == 'val_novel':
            json_path = nncore.join(self.DATA_ROOT, "data", "graspnet_test_novel_val_list.json")
        else:
            print(f"No {split} for RAGNet-GraspNet!!!")

        data_list = nncore.load(json_path)
        annos = []
        for obj in data_list:
            image_path = nncore.join(self.DATA_ROOT, obj.get("frame_path", ""))
            mask_path = nncore.join(self.DATA_ROOT, obj.get("mask_path", ""))
            if not os.path.exists(image_path) or not os.path.exists(mask_path):
                continue

            vid = nncore.pure_name(image_path)
            graspnet_object_id = obj.get("graspnet_object_id", None)
            if str(graspnet_object_id) in self.IGNORE_IDS:
                continue

            anno = dict(
                source=self.SOURCE,
                data_type='seg_image',
                frames=[image_path],
                vid=f"graspnet_{vid}",
                samples=[]
                )
            sample = dict(
                qid=str(graspnet_object_id) if graspnet_object_id else vid,
                type='affordance',
                query=obj.get("task_object_class", ""),
                mask_type='image_id' if graspnet_object_id else "image_sep",
                masks=[[mask_path]],
            )
            anno['samples'].append(sample)

            if len(anno['samples']) > 0:
                annos.append(anno)
        return annos

# reason_aff_data="handal_hard_reasoning||egoobjects_easy_reasoning||egoobjects_hard_reasoning"
@DATASETS.register(name='ragnet_handal_reasoning')
class RAGNetHandalReasoningDataset(RAGSegmentationDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/RAGNet'
    SOURCE = 'ragnet_handal_reasoning'

    @classmethod
    def load_annos(self, split='train'):
        if split == 'train':
            json_path = nncore.join(self.DATA_ROOT, "data", "handal_hard_reasoning_train_filter.json")
        elif split == 'val_easy':
            json_path = nncore.join(self.DATA_ROOT, "data", "handal_easy_reasoning_val_filter.json")
        elif split == 'val_hard':
            json_path = nncore.join(self.DATA_ROOT, "data", "handal_hard_reasoning_val_filter.json")

        data_list = nncore.load(json_path)
        annos = []
        for obj in data_list:
            image_path = nncore.join(self.DATA_ROOT, obj.get("frame_path", ""))
            mask_path = nncore.join(self.DATA_ROOT, obj.get("mask_path", ""))
            if not os.path.exists(image_path) or not os.path.exists(mask_path):
                continue

            vid = nncore.pure_name(image_path)
            anno = dict(
                source=self.SOURCE,
                data_type='seg_image',
                frames=[image_path],
                vid=f"handal_hard_{vid}",
                samples=[]
                )
            sample = dict(
                qid=vid,
                type='reason_affordance',
                query=obj.get("task_object_class", ""),
                question=obj.get("question", ""),
                answer=obj.get("answer", ""),
                mask_type='image_sep',
                masks=[[mask_path]],
            )
            anno['samples'].append(sample)

            if len(anno['samples']) > 0:
                annos.append(anno)
        return annos


# reason_aff_data="handal_hard_reasoning||egoobjects_easy_reasoning||egoobjects_hard_reasoning"
@DATASETS.register(name='ragnet_ego_easy_reasoning')
class RAGNetEgoEasyReasoningDataset(RAGSegmentationDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/RAGNet'
    SOURCE = 'ragnet_ego_easy_reasoning'

    @classmethod
    def load_annos(self, split='train'):
        json_path = nncore.join(self.DATA_ROOT, "data", "egoobjects_easy_reasoning_train.json")
        data_list = nncore.load(json_path)
        annos = []
        for obj in data_list:
            image_path = nncore.join(self.DATA_ROOT, obj.get("frame_path", ""))
            mask_path = nncore.join(self.DATA_ROOT, obj.get("mask_path", ""))
            if not os.path.exists(image_path) or not os.path.exists(mask_path):
                continue

            vid = nncore.pure_name(image_path)
            anno = dict(
                source=self.SOURCE,
                data_type='seg_image',
                frames=[image_path],
                vid=f"ego_easy_{vid}",
                samples=[]
                )
            sample = dict(
                qid=vid,
                type='reason_affordance',
                query=obj.get("task_object_class", ""),
                question=obj.get("question", ""),
                answer=obj.get("answer", ""),
                mask_type='image_sep',
                masks=[[mask_path]],
            )
            anno['samples'].append(sample)

            if len(anno['samples']) > 0:
                annos.append(anno)
        return annos

# reason_aff_data="handal_hard_reasoning||egoobjects_easy_reasoning||egoobjects_hard_reasoning"
@DATASETS.register(name='ragnet_ego_hard_reasoning')
class RAGNetEgoHardReasoningDataset(RAGSegmentationDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/RAGNet'
    SOURCE = 'ragnet_ego_hard_reasoning'

    @classmethod
    def load_annos(self, split='train'):
        json_path = nncore.join(self.DATA_ROOT, "data", "egoobjects_hard_reasoning_train.json")
        data_list = nncore.load(json_path)
        annos = []
        for obj in data_list:
            image_path = nncore.join(self.DATA_ROOT, obj.get("frame_path", ""))
            mask_path = nncore.join(self.DATA_ROOT, obj.get("mask_path", ""))
            if not os.path.exists(image_path) or not os.path.exists(mask_path):
                continue

            vid = nncore.pure_name(image_path)
            anno = dict(
                source=self.SOURCE,
                data_type='seg_image',
                frames=[image_path],
                vid=f"ego_hard_{vid}",
                samples=[]
                )
            sample = dict(
                qid=vid,
                type='reason_affordance',
                query=obj.get("task_object_class", ""),
                question=obj.get("question", ""),
                answer=obj.get("answer", ""),
                mask_type='image_sep',
                masks=[[mask_path]],
            )
            anno['samples'].append(sample)

            if len(anno['samples']) > 0:
                annos.append(anno)
        return annos


# reason_aff_data="handal_hard_reasoning||egoobjects_easy_reasoning||egoobjects_hard_reasoning"
@DATASETS.register(name='ragnet_3doi')
class RAGNet3DOIEasyReasoningDataset(RAGSegmentationDataset):
    DATA_ROOT = 'data/RealVLG_Dataset/RAGNet'
    SOURCE = 'ragnet_3doi'

    @classmethod
    def load_annos(self, split='train'):
        if split == "reason_val" or split == "train":
            json_path = nncore.join(self.DATA_ROOT, "data", "3doi_easy_reasoning_val.json")
            data_type = 'reason_affordance'
        elif split == "general_val":
            json_path = nncore.join(self.DATA_ROOT, "data", "3doi_val_cleaned.json")
            data_type = 'sentence'
        data_list = nncore.load(json_path)
        annos = []
        for obj in data_list:
            image_path = nncore.join(self.DATA_ROOT, obj.get("frame_path", ""))
            # one image is broken in 3doi_easy_reasoning_val.json, so skip it
            if os.path.basename(image_path) == "EK_frame_0000040462.jpg":
                continue


            mask_path = nncore.join(self.DATA_ROOT, obj.get("mask_path", ""))
            if not os.path.exists(image_path) or not os.path.exists(mask_path):
                continue

            vid = nncore.pure_name(image_path)
            anno = dict(
                source=self.SOURCE,
                data_type='seg_image',
                frames=[image_path],
                vid=f"ego_hard_{vid}",
                samples=[]
                )


            sample = dict(
                qid=vid,
                type=data_type,
                query=obj.get("task_object_class", ""),
                question=obj.get("question", ""),
                answer=obj.get("answer", ""),
                mask_type='image_sep',
                masks=[[mask_path]],
            )
            anno['samples'].append(sample)

            if len(anno['samples']) > 0:
                annos.append(anno)
        return annos