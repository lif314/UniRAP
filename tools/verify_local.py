"""Audit saved real inference outputs; report runtime checks and sample IoU separately."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    check = subprocess.run([sys.executable, '-m', 'pip', 'check'], capture_output=True, text=True, check=True)
    results = []
    with Image.open(ROOT / 'examples/bottle.png') as image:
        width, height = image.size
    for name in ('s2_bottle', 's5_bottle', 's2_bottle_explicit', 's5_bottle_explicit'):
        folder = ROOT / 'outputs' / name
        r = json.loads((folder / 'result.json').read_text())
        c = r['coverage']
        assert c['status'] == 'passed' and not c['missing_parameters'] and not c['unexpected_parameters']
        assert not c['external_base_model_used'] and not c['external_sam2_checkpoint_used']
        assert r['device'].startswith('cuda') and r['precision'] == 'torch.bfloat16'
        assert not r['generation_limit_reached']
        with np.load(folder / 'predictions.npz', allow_pickle=False) as data:
            masks = data['masks']
        assert masks.dtype == np.bool_ and masks.shape[1:] == (1, height, width)
        assert masks.any() and list(masks.shape) == r['mask_shape']
        assert [int(m.sum()) for m in masks] == r['foreground_pixels']
        if name.startswith('s5'):
            assert r['boxes'] and r['grasp_poses']
            assert np.isfinite(np.asarray(r['boxes'])).all()
            assert np.isfinite(np.asarray(r['grasp_poses'])).all()
        assert not r['gt_used_as_model_input']
        gt = np.asarray(Image.open(ROOT / 'examples/bottle_gt.png')) == 64
        pred = masks[:, 0].any(axis=0)
        measured_iou = float((pred & gt).sum() / (pred | gt).sum())
        assert abs(measured_iou - r['union_mask_iou']) < 1e-12
        results.append(dict(name=name, runtime_validation='passed',
                            checkpoint_tensors=c['checkpoint_tensors'], union_mask_iou=measured_iou,
                            foreground_pixels=r['foreground_pixels'],
                            inference_seconds=r['inference_seconds'],
                            peak_gpu_memory_bytes=r['peak_gpu_memory_bytes'],
                            result_sha256=sha256(folder / 'result.json'),
                            predictions_sha256=sha256(folder / 'predictions.npz')))
    report = dict(runtime_validation='passed', environment_prefix=sys.prefix,
                  python_version=sys.version, pip_check=check.stdout.strip(),
                  versions={n: importlib.metadata.version(n) for n in ('torch', 'torchvision', 'transformers', 'numpy', 'scikit-image')},
                  results=results,
                  limitation='One image with two prompts. Original-prompt failures are retained. Dataset accuracy and grasp success require separate evaluation.')
    (ROOT / 'outputs/inference_validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
