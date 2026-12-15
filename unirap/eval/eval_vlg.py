# Copyright (c) 2025 Ye Liu. Licensed under the BSD-3-Clause License.

import argparse

import nncore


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

    pred_paths = nncore.ls(args.pred_path, ext='json', join_path=True)
    pred_paths = [p for p in pred_paths if 'output' in p]
    nncore.log(f'Total number of files: {len(pred_paths)}\n')

    preds = nncore.flatten([nncore.load(p) for p in pred_paths])

    if not preds:
        raise ValueError("No predictions found")
    nncore.log(f"Samples: {len(preds)}")
    cum_inter = sum(p['inter'] for p in preds)
    cum_union = sum(p['union'] for p in preds)
    ciou = cum_inter / cum_union if cum_union else 1.0
    giou = sum(p['iou'] for p in preds) / len(preds)



    bbox_giou = sum(p['box_giou'] for p in preds) / len(preds)
    bbox_ciou = sum(p['box_ciou'] for p in preds) / len(preds)
    grasp_iou = sum(p['grasp_iou'] for p in preds) / len(preds)
    grasp_acc = sum(p['grasp_acc'] for p in preds) / len(preds)
    mask_f1 = sum(p['f1'] for p in preds) / len(preds)
    mask_s = sum(p['s'] for p in preds) / len(preds)

    nncore.log(f'Cum Inter: {cum_inter}')
    nncore.log(f'Cum Union: {cum_union}')
    nncore.log(f'CIoU: {ciou * 100:.5f}')
    nncore.log(f'Mean mask IoU: {giou * 100:.5f}')
    nncore.log(f'Bbox gIoU: {bbox_giou * 100:.5f}')
    nncore.log(f'BBox cIoU: {bbox_ciou * 100:.5f}')
    nncore.log(f'Mask F1: {mask_f1 * 100:.5f}')
    nncore.log(f'Mask S: {mask_s * 100:.5f}')
    nncore.log(f'Grasp mIoU: {grasp_iou * 100:.5f}')
    nncore.log(f'Grasp gAcc: {grasp_acc * 100:.5f}')
