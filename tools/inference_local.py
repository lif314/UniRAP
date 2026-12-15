"""Offline image/video inference with strict checkpoint coverage and saved predictions."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw
import torch

from tools.local_runtime import load_complete
from unirap.dataset.utils import process_vision_info
from unirap.utils.io import load_image, load_video
from unirap.utils.transforms_sam import get_sam2_transform


def as_json(value):
    if torch.is_tensor(value):
        return value.detach().cpu().float().tolist()
    if isinstance(value, (list, tuple)):
        return [as_json(v) for v in value]
    if isinstance(value, dict):
        return {k: as_json(v) for k, v in value.items()}
    return value


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('media_path')
    parser.add_argument('prompt')
    parser.add_argument('--model_path', default=str(ROOT / 'unirap_outputs/S5_UniRAP_Text_Ref_Grasp_RealVLG_Finetuning'))
    parser.add_argument('--output_dir', default=str(ROOT / 'outputs/inference'))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--sample_frames', type=int, default=16)
    parser.add_argument('--max_new_tokens', type=int, default=512)
    parser.add_argument('--gt_mask', help='Optional binary GT, used only after inference for IoU')
    parser.add_argument('--gt_object_id', type=int)
    parser.add_argument('--reference_mask', help='First-frame binary mask for a box prompt')
    parser.add_argument('--reference_id', type=int, help='Object ID in an indexed reference mask')
    args = parser.parse_args()
    if args.prompt.count('<|ref|>') != int(bool(args.reference_mask)):
        parser.error('Use exactly one <|ref|> with --reference_mask and none without it')
    if args.sample_frames < 1 or args.max_new_tokens < 1:
        parser.error('sample_frames and max_new_tokens must be positive')
    torch.set_num_threads(8)
    torch.manual_seed(0)
    np.random.seed(0)
    started = time.perf_counter()
    dtype = torch.float32 if args.device == 'cpu' else torch.bfloat16
    model, processor, coverage = load_complete(args.model_path, args.device, dtype)
    path = Path(args.media_path)
    if path.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp', '.webp'):
        frames, images = load_image(str(path)), [str(path)]
    else:
        frames, images = load_video(str(path), sample_frames=args.sample_frames)
    if not images:
        raise ValueError('Input has no frames')
    messages = [{'role': 'user', 'content': [
        {'type': 'video', 'video': images, 'min_pixels': 128 * 28 * 28,
         'max_pixels': 256 * 28 * 28 * max(1, args.sample_frames // len(images))},
        {'type': 'text', 'text': args.prompt}]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    image_inputs, video_inputs, kwargs = process_vision_info(messages, return_video_kwargs=True)
    data = processor(text=[text], images=image_inputs, videos=video_inputs, return_tensors='pt', **kwargs)
    data['frames'] = [get_sam2_transform(model.config.sam2_image_size)(frames).to(args.device, model.sam2.dtype)]
    data['frame_size'] = [frames.shape[1:3]]
    if args.reference_mask:
        from sam2.modeling.sam2_utils import sample_box_points
        from unirap.utils.transforms_sam import PreprocessResizePadMaskCenter

        mask = np.asarray(Image.open(args.reference_mask))
        mask = mask == args.reference_id if args.reference_id is not None else mask > 0
        if mask.shape != frames.shape[1:3] or not mask.any():
            parser.error('Expected a nonempty single-channel reference matching the first frame')
        transform = PreprocessResizePadMaskCenter(model.config.sam2_image_size)
        area = transform(torch.from_numpy(mask).float()[None, None]) > 0
        coords, labels = sample_box_points(area, noise=-1)
        data['point_coords'] = [[coords.to(args.device)]]
        data['point_labels'] = [[labels.to(args.device)]]
        data['point_frames'] = [[torch.tensor([0], device=args.device)]]
    data = data.to(args.device)
    if args.device.startswith('cuda'):
        torch.cuda.reset_peak_memory_stats(args.device)
    begin = time.perf_counter()
    output = model.generate(**data, do_sample=False, temperature=None, top_k=None, top_p=None,
                            repetition_penalty=None, max_new_tokens=args.max_new_tokens)
    generated = output[0, data.input_ids.shape[1]:]
    response = processor.decode(generated, clean_up_tokenization_spaces=False)
    print('Response:', response, flush=True)
    masks = [m.detach().cpu().numpy().astype(bool).reshape(len(frames), *frames.shape[1:3]) for m in model.seg]
    packed = np.stack(masks) if masks else np.zeros((0, len(frames), *frames.shape[1:3]), dtype=bool)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / 'predictions.npz', masks=packed)
    overlays = []
    for i, frame in enumerate(frames.numpy()):
        overlay = frame.copy()
        for j, mask in enumerate(packed):
            active = mask[i]
            color = np.array([(230, 60, 60), (40, 200, 80), (60, 100, 240)][j % 3])
            overlay[active] = (0.55 * overlay[active] + 0.45 * color).astype(np.uint8)
            Image.fromarray(active.astype(np.uint8) * 255).save(output_dir / f'mask_{j:02d}_{i:03d}.png')
        image = Image.fromarray(overlay)
        draw = ImageDraw.Draw(image)
        # S5 exposes quadrilaterals in original image coordinates. Draw one per object.
        for grasp in getattr(model, 'grasp_pose', []):
            points = np.asarray(as_json(grasp[i][0]))
            if points.size:
                box = points.reshape(-1, 4, 2)[0]
                draw.line([tuple(p) for p in box] + [tuple(box[0])], fill='yellow', width=3)
        image.save(output_dir / f'overlay_{i:03d}.png')
        overlays.append(np.asarray(image))
    if len(overlays) > 1:
        iio.imwrite(output_dir / 'overlay.gif', np.stack(overlays), duration=1000, loop=0)
    report = dict(status='passed', model_path=str(Path(args.model_path).resolve()),
                  media_path=str(path.resolve()), prompt=args.prompt, response=response,
                  device=args.device, precision=str(dtype), coverage=coverage,
                  frames=len(frames), mask_shape=list(packed.shape),
                  foreground_pixels=[int(m.sum()) for m in packed],
                  boxes=as_json(getattr(model, 'bbox', [])),
                  grasp_poses=as_json(getattr(model, 'grasp_pose', [])),
                  input_tokens=int(data.input_ids.shape[1]), generated_tokens=len(generated),
                  generation_limit_reached=len(generated) == args.max_new_tokens,
                  inference_seconds=time.perf_counter() - begin,
                  total_seconds=time.perf_counter() - started,
                  peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(args.device) if args.device.startswith('cuda') else None,
                  torch_version=torch.__version__)
    if args.gt_mask:
        if len(frames) != 1:
            raise ValueError('GT scoring currently supports single images')
        gt = np.asarray(Image.open(args.gt_mask))
        gt = gt == args.gt_object_id if args.gt_object_id is not None else gt > 0
        pred = packed[:, 0].any(axis=0)
        if gt.shape != pred.shape:
            raise ValueError('GT/prediction size mismatch')
        union = (pred | gt).sum()
        report['union_mask_iou'] = float((pred & gt).sum() / union) if union else 1.0
        report['gt_used_as_model_input'] = False
    (output_dir / 'result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print('Saved:', output_dir, flush=True)


if __name__ == '__main__':
    main()
