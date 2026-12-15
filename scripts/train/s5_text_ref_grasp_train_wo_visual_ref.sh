#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export NCCL_TIMEOUT=600
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}
num_nodes=$(echo ${CUDA_VISIBLE_DEVICES} | tr ',' '\n' | wc -l)
s1_output_dir="unirap_outputs/S1_UniRAP_General_Image_Seg_RealVLG_Finetuning"
s5_output_dir="unirap_outputs/S5_UniRAP_Text_Ref_Grasp_RealVLG_Finetuning"
datasets=cornell_vlg:10,graspnet_vlg:5,vmrd_vlg:5,ocid_vlg:5
tuning_modules="bbox,seg_transformer,grasp"

if [[ -e "${s5_output_dir}" ]]; then
    echo "Output already exists: ${s5_output_dir}" >&2
    exit 1
fi

torchrun --nproc_per_node ${num_nodes} --master_port 29501 unirap/train/train_unirap.py \
    --deepspeed scripts/zero2.json \
    --model_name_or_path ${s1_output_dir} \
    --base_model pixel_qwen2_5_vl \
    --conv_type chatml \
    --sam2_config configs/sam2.1_hiera_b+_vlg \
    --sam2_checkpoint model_zoo/sam2.1/sam2.1_hiera_base_plus.pt \
    --sam2_image_size 768 \
    --sam2_apply_postprocessing False \
    --sam2_inference_mode False \
    --sam2_hidden_tokens 2 \
    --sam2_batch_mode False \
    --sam2_enable_decoder True \
    --sam2_return_bbox_grasp True \
    --sam2_lr 5e-6 \
    --sam2_grasp_lr 5e-3 \
    --sam2_bbox_lr 5e-3 \
    --lora_enable False \
    --lora_type qkvo_all \
    --lora_r 128 \
    --lora_alpha 256 \
    --lora_dropout 0.1 \
    --lora_bias none \
    --tuning_modules ${tuning_modules} \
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
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 4 \
    --output_dir ${s5_output_dir} \
    --save_full_model True \
    --save_strategy steps \
    --save_steps 10000 \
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
