#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NCCL_TIMEOUT=600
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
num_nodes=$(echo ${CUDA_VISIBLE_DEVICES} | tr ',' '\n' | wc -l)
s1_output_dir="unirap_outputs/S1_UniRAP_General_Seg"
s2_output_dir="unirap_outputs/S2_UniRAP_Reason_Aff_Seg"
datasets=ragnet_graspnet,ragnet_openx,ragnet_rlbench,ragnet_egoobjects,ragnet_handal,ragnet_handal_reasoning:10,ragnet_ego_easy_reasoning,ragnet_ego_hard_reasoning:3

if [[ -e "$s2_output_dir" ]]; then
    echo "Output already exists: $s2_output_dir" >&2
    exit 1
fi

torchrun --nproc_per_node ${num_nodes} --master_port 29502 unipixel/train/train.py \
    --deepspeed scripts/zero2.json \
    --model_name_or_path ${s1_output_dir} \
    --base_model qwen2_5_vl \
    --conv_type chatml \
    --sam2_config configs/sam2.1_hiera_b+ \
    --sam2_checkpoint model_zoo/sam2.1/sam2.1_hiera_base_plus.pt \
    --sam2_image_size 768 \
    --sam2_apply_postprocessing False \
    --sam2_inference_mode False \
    --sam2_hidden_tokens 2 \
    --sam2_batch_mode False \
    --sam2_enable_decoder True \
    --sam2_lr 5e-6 \
    --lora_enable True \
    --lora_type qkvo_all \
    --lora_r 128 \
    --lora_alpha 256 \
    --lora_dropout 0.1 \
    --lora_bias none \
    --tuning_modules embedding,ref,ref_enc,msk,seg,sam2 \
    --datasets ${datasets} \
    --sample_frames 8 \
    --sample_type random \
    --sample_objects 5 \
    --num_threads 1 \
    --max_conv_turns 3 \
    --max_video_frames 500 \
    --max_video_len 300 \
    --max_num_words 200 \
    --max_num_tokens 40960 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 32 \
    --output_dir $s2_output_dir \
    --save_full_model True \
    --save_strategy steps \
    --save_steps 1000 \
    --save_total_limit 500 \
    --learning_rate 2e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type cosine \
    --logging_steps 1 \
    --gradient_checkpointing True \
    --dataloader_num_workers 2 \
    --tf32 True \
    --bf16 True \
    --report_to none
