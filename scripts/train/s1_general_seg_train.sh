#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NCCL_TIMEOUT=600
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
num_nodes=$(echo ${CUDA_VISIBLE_DEVICES} | tr ',' '\n' | wc -l)
s1_output_dir="unirap_outputs/S1_UniRAP_General_Seg_Img_Video"

if [[ -e "$s1_output_dir" ]]; then
    echo "Output already exists: $s1_output_dir" >&2
    exit 1
fi

torchrun --nproc_per_node ${num_nodes} --master_port 29503 unipixel/train/train.py \
    --deepspeed scripts/zero2.json \
    --model_name_or_path model_zoo/UniPixel-3B \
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
    --datasets revos:5,mevis:5,lvvis:3,ref_youtube_vos:5,ref_davis17:10,ref_sav:3,groundmore:3,vicas:3,reason_seg:10,ade20k:3,cocostuff:3,mapillary:3,paco_lvis:3,pascal_part:3,refcoco:10,refcoco+:10,refcocog:10,refclef:10 \
    --sample_frames 16 \
    --sample_type random \
    --sample_objects 5 \
    --num_threads 1 \
    --max_conv_turns 3 \
    --max_video_frames 500 \
    --max_video_len 300 \
    --max_num_words 200 \
    --max_num_tokens 40960 \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --output_dir $s1_output_dir \
    --save_full_model True \
    --save_strategy steps \
    --save_steps 50000 \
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
