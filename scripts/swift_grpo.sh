#!/usr/bin/env bash
set -euo pipefail

# The C-Vis launcher supplies each round's dataset, Solver checkpoint, and config.
generation_batch_size=$((CVIS_ROLLOUT_PROMPTS * CVIS_NUM_GENERATIONS))
vllm_max_model_len=$((CVIS_MAX_PROMPT_LENGTH + CVIS_MAX_COMPLETION_LENGTH))

exec swift rlhf \
    --rlhf_type grpo \
    --loss_type grpo \
    --model "$CVIS_MODEL" \
    --dataset "$CVIS_DATASET" \
    --output_dir "$CVIS_OUTPUT_DIR" \
    --use_hf true \
    --tuner_type full \
    --freeze_llm false \
    --freeze_vit false \
    --freeze_aligner false \
    --external_plugins "$CVIS_REWARD_PLUGIN" \
    --reward_funcs cvis_majority \
    --remove_unused_columns false \
    --torch_dtype bfloat16 \
    --enable_thinking false \
    --max_length "$CVIS_MAX_PROMPT_LENGTH" \
    --max_completion_length "$CVIS_MAX_COMPLETION_LENGTH" \
    --num_generations "$CVIS_NUM_GENERATIONS" \
    --generation_batch_size "$generation_batch_size" \
    --num_iterations 1 \
    --temperature "$CVIS_TEMPERATURE" \
    --top_p "$CVIS_TOP_P" \
    --top_k "$CVIS_TOP_K" \
    --use_vllm true \
    --vllm_mode colocate \
    --vllm_tensor_parallel_size 1 \
    --vllm_enable_lora false \
    --vllm_gpu_memory_utilization "$CVIS_VLLM_GPU_MEMORY_UTILIZATION" \
    --vllm_max_model_len "$vllm_max_model_len" \
    --deepspeed "$CVIS_DEEPSPEED" \
    --ddp_find_unused_parameters false \
    --per_device_train_batch_size "$CVIS_PER_DEVICE_TRAIN_BATCH_SIZE" \
    --gradient_accumulation_steps "$CVIS_GRADIENT_ACCUMULATION_STEPS" \
    --gradient_checkpointing true \
    --max_steps "$CVIS_MAX_STEPS" \
    --optim adamw_torch_fused \
    --learning_rate "$CVIS_LEARNING_RATE" \
    --adam_beta1 "$CVIS_ADAM_BETA1" \
    --adam_beta2 "$CVIS_ADAM_BETA2" \
    --beta "$CVIS_BETA" \
    --warmup_ratio "$CVIS_WARMUP_RATIO" \
    --lr_scheduler_type "$CVIS_LR_SCHEDULER_TYPE" \
    --split_dataset_ratio 0 \
    --save_strategy steps \
    --save_steps "$CVIS_MAX_STEPS" \
    --save_total_limit 1 \
    --save_only_model true \
    --add_version false \
    --report_to none \
    --seed "$CVIS_SEED"
