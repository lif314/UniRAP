# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import copy
import random
import warnings
from collections import defaultdict

import nncore
import numpy as np
import termplotlib as tpl
import torch
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset

from sam2.modeling.sam2_utils import get_next_point, sample_box_points
from unipixel.constants import REF_TOKEN, SEG_TOKEN
from unipixel.dataset.hybrid import DATASETS
from unipixel.utils.env import get_auto_device
from unipixel.utils.io import load_frames, load_frames_with_inds
from unipixel.dataset.utils import build_obj_to_frame_idx, process_masks
from unipixel.utils.io import load_frames, load_frames_with_stride
from .utils import REFER

from unipixel.utils.transforms import PreprocessResizePadMaskCenter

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

SEG_RESPONSES = [
    f'The target is {SEG_TOKEN}.',
    f'The segmentation result is {SEG_TOKEN}.',
    f'Sure, the segmentation mask is {SEG_TOKEN}.',
    f'Sure, it is {SEG_TOKEN}.',
    f'{SEG_TOKEN}.',
]

class VisualRefSegmentationDataset(Dataset):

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
            question = random.choice(REF_IMAGE_SEGMENT_PROMPTS).format(sample['query'])
            response = random.choice(SEG_RESPONSES)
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
            point_coords=point_coords,
            point_labels=point_labels,
            point_frames=point_frames)

        return meta

@DATASETS.register(name='visual_ref_reason_seg')
class VisualRefReasonSegDataset(VisualRefSegmentationDataset):

    DATA_ROOT_TRAIN = 'data/lisa/reason_seg/ReasonSeg/train'
    DATA_ROOT_VALID = 'data/lisa/reason_seg/ReasonSeg/val'
    DATA_ROOT_TEST = 'data/lisa/reason_seg/ReasonSeg/test'

    EXPLANATORY = 'data/lisa/reason_seg/ReasonSeg/explanatory/train.json'

    SOURCE = 'visual_ref_reason_seg'

    @classmethod
    def load_annos(self, split='train', add_explanatory=True):
        if split == 'train':
            images = nncore.ls(self.DATA_ROOT_TRAIN, ext='jpg', join_path=True, sort=True)
            if add_explanatory:
                exp_meta = nncore.load(self.EXPLANATORY)
                exp_meta = {nncore.pure_name(m['image']): m for m in exp_meta}
        elif split in ('val', 'valid'):
            images = nncore.ls(self.DATA_ROOT_VALID, ext='jpg', join_path=True, sort=True)
        else:
            images = nncore.ls(self.DATA_ROOT_TEST, ext='jpg', join_path=True, sort=True)

        meta_paths = [f'{p[:-4]}.json' for p in images]

        annos = []
        for image, meta_path in zip(images, meta_paths):
            meta = nncore.load(meta_path)
            vid = nncore.pure_name(image)

            shapes = []
            for i, shape in enumerate(meta['shapes']):
                assert shape['image_name'] == f'{vid}.jpg'
                assert shape['shape_type'] == 'polygon'
                assert shape['label'] in ('target', 'ignore', 'flag')
                if shape['label'] == 'flag':
                    continue
                shapes.append(shape)

            anno = dict(source=self.SOURCE, data_type='seg_image', frames=[image], vid=vid, samples=[])

            for qid, query in enumerate(meta['text']):
                sample = dict(
                    qid=qid,
                    type='sentence' if meta['is_sentence'] else 'query',
                    query=query,
                    mask_type='polygon',
                    masks=[[shapes]])
                anno['samples'].append(sample)

            if split == 'train' and add_explanatory and vid in exp_meta:
                meta = exp_meta.pop(vid)
                sample = dict(
                    qid='exp',
                    type='explanatory',
                    query=meta['query'],
                    answer=meta['outputs'],
                    mask_type='polygon',
                    masks=[[shapes]])
                anno['samples'].append(sample)

            if len(anno['samples']) > 0:
                annos.append(anno)

        if split == 'train' and add_explanatory:
            assert len(exp_meta) == 0, (len(exp_meta), exp_meta)

        annos = [[{k: [s] if k == 'samples' else v for k, v in a.items()} for s in a['samples']] for a in annos]
        annos = nncore.flatten(annos)

        return annos

@DATASETS.register(name='visual_refcoco')
class VisualRefCOCODataset(VisualRefSegmentationDataset):

    DATASET = 'refcoco'
    SPLITBY = 'unc'

    ANNO_ROOT = 'data/lisa/refer_seg'

    DATA_ROOT = 'data/lisa/refer_seg/images/mscoco/images/train2014'

    SOURCE = 'visual_refcoco'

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
                    sample['boxes'] = [[[box[0], box[1], box[0] + box[2], box[1] + box[3]]]]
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


@DATASETS.register(name='visual_refcoco+')
class VisualRefCOCOPlusDataset(VisualRefCOCODataset):

    DATASET = 'refcoco+'
    SPLITBY = 'unc'

    SOURCE = 'visual_refcoco+'


@DATASETS.register(name='visual_refcocog')
class VisualRefCOCOGDataset(VisualRefCOCODataset):

    DATASET = 'refcocog'
    SPLITBY = 'umd'

    SOURCE = 'visual_refcocog'


@DATASETS.register(name='visual_refclef')
class VisualRefClefDataset(VisualRefCOCODataset):

    DATASET = 'refclef'
    SPLITBY = 'unc'

    DATA_ROOT = 'data/lisa/refer_seg/images/saiapr_tc-12'

    SOURCE = 'visual_refclef'
