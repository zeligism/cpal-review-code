#!/usr/bin/env bash
# Runs a focused +1B GLUE scale experiment with DeBERTa-v2-xxlarge.

set -euo pipefail

source "scripts/gpu_count.sh"

NUM_GPUS="$(gpu_count)"
RUNNER=(torchrun --standalone --nproc_per_node "${NUM_GPUS}")

EXPERIMENT="${EXPERIMENT:-compare_methods_glue_deberta_v2_xxlarge}"
MODEL="${MODEL:-microsoft/deberta-v2-xxlarge}"
TARGET_MODULES="${TARGET_MODULES:-query_proj,value_proj}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-128}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-4}"
PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-32}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-128}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-true}"
EXTRA_ARGS=("$@")

MICRO_GLOBAL_BATCH=$((PER_DEVICE_TRAIN_BATCH_SIZE * NUM_GPUS))
if (( GLOBAL_BATCH_SIZE % MICRO_GLOBAL_BATCH != 0 )); then
  echo "GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE} must be divisible by PER_DEVICE_TRAIN_BATCH_SIZE*NUM_GPUS=${MICRO_GLOBAL_BATCH}."
  exit 1
fi
GRAD_ACCUM=$((GLOBAL_BATCH_SIZE / MICRO_GLOBAL_BATCH))

read -r -a SEEDS <<< "${SEEDS:-0}"
read -r -a GLUE_TASKS <<< "${GLUE_TASKS:-mnli qnli sst2 cola}"
read -r -a METHODS <<< "${METHODS:-lora lora_pro svdlora_randomized scaled_psilora_lite f3_psilora}"
read -r -a LORA_RANKS <<< "${LORA_RANKS:-8}"

cmd=(
  "${RUNNER[@]}" src/run_glue.py
    --model_name_or_path "${MODEL}"
    --target_modules "${TARGET_MODULES}"
    --do_train
    --do_eval
    --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}"
    --per_device_eval_batch_size "${PER_DEVICE_EVAL_BATCH_SIZE}"
    --gradient_accumulation_steps "${GRAD_ACCUM}"
    --max_seq_length "${MAX_SEQ_LENGTH}"
    --eval_steps 500
    --logging_steps 10
    --bf16
    --dtype bfloat16
    --lr_scheduler_type "linear"
    --warmup_ratio 0.00
    --eval_strategy steps
    --save_strategy no
    --load_best_model_at_end False
    --report_to tensorboard
    --ignore_mismatched_sizes
    --max_grad_norm 1.0
    --weight_decay 0.0
    --ddp_find_unused_parameters false
)

if [[ "${GRADIENT_CHECKPOINTING}" == "true" ]]; then
  cmd+=(--gradient_checkpointing)
fi

sgd_args=(
  --optim sgd
  --momentum 0.9
)
adam_args=(
  --optim adamw_torch
  --adam_beta1 0.9
  --adam_beta2 0.99
  --adam_epsilon 1e-8
)

for seed in "${SEEDS[@]}"; do
  for task in "${GLUE_TASKS[@]}"; do
    case "${task}" in
      "mnli"|"qnli"|"sst2"|"qqp")
        num_train_epochs=3
        ;;
      "cola"|"stsb"|"rte"|"mrpc")
        num_train_epochs=20
        ;;
      *)
        echo "Unknown task: ${task}"
        exit 1
        ;;
    esac

    for lora_rank in "${LORA_RANKS[@]}"; do
      for method in "${METHODS[@]}"; do
        case "${method}" in
          "lora")
            lrs=(1e-4)
            method_args=(
              --adapter_method lora
              --adapter_optimizer default
              --lora_rank "${lora_rank}"
              --lora_alpha "${lora_rank}"
              "${adam_args[@]}"
            )
            ;;
          "lora_pro")
            lrs=(1e-4)
            method_args=(
              --adapter_method lora
              --adapter_optimizer lora_pro
              --lora_rank "${lora_rank}"
              --lora_alpha "${lora_rank}"
              "${adam_args[@]}"
            )
            ;;
          "svdlora_randomized")
            lrs=(5e-5)
            method_args=(
              --adapter_method svdlora
              --adapter_optimizer default
              --lora_rank "${lora_rank}"
              --lora_alpha "${lora_rank}"
              --svdlora_projection_backend randomized
              "${adam_args[@]}"
            )
            ;;
          "f3_psilora")
            lrs=(0.2 0.5)
            method_args=(
              "${sgd_args[@]}"
              --adapter_method lora
              --adapter_optimizer f3_psilora
              --lora_rank "${lora_rank}"
              --lora_alpha "${lora_rank}"
              --psilora_beta1 0.9
              --psilora_beta2 0.95
              --learning_rate_for_non_lora 1e-4
            )
            ;;
          "scaled_psilora_lite")
            lrs=(0.2 0.5)
            method_args=(
              "${sgd_args[@]}"
              --adapter_method lora
              --adapter_optimizer scaled_psilora
              --lora_rank "${lora_rank}"
              --lora_alpha "${lora_rank}"
              --psilora_lookahead_iters 0
              --psilora_prox_reg 1e-5
              --psilora_beta1 0.9
              --psilora_beta2 0.95
              --psilora_damping 1e-5
              --psilora_metric_power 0.5
              --psilora_kfac_metric true
              --psilora_metric_type diagonal
              --psilora_momentum_rank_multiplier 1e-10
              --learning_rate_for_non_lora 1e-4
            )
            ;;
          "scaled_psilora_async_lite")
            lrs=(0.2 0.5)
            method_args=(
              "${sgd_args[@]}"
              --adapter_method lora
              --adapter_optimizer scaled_psilora_async
              --lora_rank "${lora_rank}"
              --lora_alpha "${lora_rank}"
              --psilora_lookahead_iters 0
              --psilora_prox_reg 1e-5
              --psilora_beta1 0.9
              --psilora_beta2 0.95
              --psilora_damping 1e-5
              --psilora_metric_power 0.5
              --psilora_kfac_metric true
              --psilora_metric_type diagonal
              --psilora_momentum_rank_multiplier 1e-10
              --learning_rate_for_non_lora 1e-4
            )
            ;;
          *)
            echo "Unknown method: ${method}"
            exit 1
            ;;
        esac

        for lr in "${lrs[@]}"; do
          run_id="seed=${seed},task=${task},method=${method},rank=${lora_rank},lr=${lr},gbs=${GLOBAL_BATCH_SIZE}"
          output_dir="output/${EXPERIMENT}/${run_id}"
          if [[ -s "${output_dir}/all_results.json" ]]; then
            continue
          fi
          if [[ -d "${output_dir}" ]]; then
            echo "Skipping non-empty directory: ${run_id}"
            continue
          fi

          echo "Running ${run_id} on ${NUM_GPUS} GPUs with grad_accum=${GRAD_ACCUM}"
          set +e
          "${cmd[@]}" \
            --task_name "${task}" \
            --num_train_epochs "${num_train_epochs}" \
            --learning_rate "${lr}" \
            --seed "${seed}" \
            --output_dir "${output_dir}" \
            --logging_dir "${output_dir}/logs/" \
            "${method_args[@]}" \
            "${EXTRA_ARGS[@]}"
          run_status=$?
          set -e

          if [[ ${run_status} -eq 0 ]]; then
            echo "Completed run: ${run_id}"
          else
            echo "Run failed (continuing): ${run_id}"
          fi
        done
      done
    done
  done
done
