# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import argparse

import nncore
import os
import glob


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('pred_path')
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    args = parse_args()

    assert nncore.is_dir(args.pred_path)

    log_file = nncore.join(args.pred_path, 'metrics.log')
    nncore.set_default_logger(logger='eval', fmt=None, log_file=log_file)

    # pred_paths = nncore.ls(args.pred_path, ext='output_*.json', join_path=True)
    pred_paths = glob.glob(os.path.join(args.pred_path, 'output_*.json'))
    nncore.log(f'Total number of files: {len(pred_paths)}\n')

    preds = nncore.flatten([nncore.load(p) for p in pred_paths])

    if not preds:
        raise ValueError("No predictions found")
    nncore.log(f"Samples: {len(preds)}")
    cum_inter = sum(p['inter'] for p in preds)
    cum_union = sum(p['union'] for p in preds)
    ciou = cum_inter / cum_union if cum_union else 1.0
    giou = sum(p['iou'] for p in preds) / len(preds)


    nncore.log(f'Cum Inter: {cum_inter}')
    nncore.log(f'Cum Union: {cum_union}')
    nncore.log(f'CIoU: {ciou * 100:.5f}')
    nncore.log(f'Mean mask IoU: {giou * 100:.5f}')
