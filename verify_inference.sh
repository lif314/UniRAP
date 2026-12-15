#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_DIR}"
export HF_HUB_OFFLINE=1
QUESTION='Pick up the white cylindrical bottle with the blue cap lying next to the grey elephant toy.'
EXPLICIT='Please segment the white and blue bottle underneath the grey elephant toy.'
for STAGE in s2 s5; do
    if [[ "${STAGE}" == s2 ]]; then
        CHECKPOINT=unirap_outputs/S2_UniRAP_Reason_Aff_Seg
    else
        CHECKPOINT=unirap_outputs/S5_UniRAP_Text_Ref_Grasp_RealVLG_Finetuning
    fi
    python tools/inference_local.py examples/bottle.png "${QUESTION}" --model_path "${CHECKPOINT}" \
        --output_dir "outputs/${STAGE}_bottle" --gt_mask examples/bottle_gt.png --gt_object_id 64
    python tools/inference_local.py examples/bottle.png "${EXPLICIT}" --model_path "${CHECKPOINT}" \
        --output_dir "outputs/${STAGE}_bottle_explicit" --gt_mask examples/bottle_gt.png --gt_object_id 64
done
python tools/verify_local.py
