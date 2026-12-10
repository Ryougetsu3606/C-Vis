#!/usr/bin/env bash
set -euo pipefail

# The C-Vis launcher passes the warmstart settings from config.yaml.
exec swift sft \
    --model "$CVIS_MODEL" \
    --dataset "$CVIS_DATASET" \
    --output_dir "$CVIS_OUTPUT_DIR" \
    --use_hf true \
    --tuner_type lora \
    --lora_rank "$CVIS_LORA_RANK" \
    --lora_alpha "$CVIS_LORA_ALPHA" \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --torch_dtype bfloat16 \
    --enable_thinking false \
    --max_length "$CVIS_MAX_LENGTH" \
    --num_train_epochs "$CVIS_EPOCHS" \
    --learning_rate "$CVIS_LEARNING_RATE" \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps "$CVIS_GRADIENT_ACCUMULATION_STEPS" \
    --gradient_checkpointing true \
    --split_dataset_ratio 0 \
    --save_strategy epoch \
    --save_total_limit 1 \
    --save_only_model true \
    --add_version false \
    --report_to none \
    --seed "$CVIS_SEED"
