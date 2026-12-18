#!/usr/bin/env bash
# Runs a focused +1B causal-LM scale experiment on WikiText-103.

set -euo pipefail

source "scripts/gpu_count.sh"

NUM_GPUS="$(gpu_count)"
RUNNER=(torchrun --standalone --nproc_per_node "${NUM_GPUS}")

EXPERIMENT="${EXPERIMENT:-compare_methods_wikitext_qwen2_5_1_5b}"
MODEL="${MODEL:-Qwen/Qwen2.5-1.5B}"
TARGET_MODULES="${TARGET_MODULES:-q_proj,v_proj}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-8}"
BLOCK_SIZE="${BLOCK_SIZE:-1024}"
MAX_STEPS="${MAX_STEPS:-6000}"
EVAL_STEPS="${EVAL_STEPS:-500}"
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-true}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-false}"
EXTRA_ARGS=("$@")

MICRO_GLOBAL_BATCH=$((PER_DEVICE_TRAIN_BATCH_SIZE * NUM_GPUS))
if (( GLOBAL_BATCH_SIZE % MICRO_GLOBAL_BATCH != 0 )); then
  echo "GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE} must be divisible by PER_DEVICE_TRAIN_BATCH_SIZE*NUM_GPUS=${MICRO_GLOBAL_BATCH}."
  exit 1
fi
GRAD_ACCUM=$((GLOBAL_BATCH_SIZE / MICRO_GLOBAL_BATCH))

read -r -a SEEDS <<< "${SEEDS:-0}"
read -r -a METHODS <<< "${METHODS:-lora lora_pro svdlora_randomized scaled_psilora scaled_psilora_lite}"
read -r -a LORA_RANKS <<< "${LORA_RANKS:-8}"

cmd=(
  "${RUNNER[@]}" src/run_clm.py
    --model_name_or_path "${MODEL}"
    --dataset_name wikitext
    --dataset_config_name wikitext-103-raw-v1
    --target_modules "${TARGET_MODULES}"
    --do_train
    --do_eval
    --block_size "${BLOCK_SIZE}"
    --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}"
    --gradient_accumulation_steps "${GRAD_ACCUM}"
    --eval_steps "${EVAL_STEPS}"
    --save_steps "${EVAL_STEPS}"
    --logging_steps 10
    --max_steps "${MAX_STEPS}"
    --bf16
    --dtype bfloat16
    --lr_scheduler_type "linear"
    --warmup_ratio 0.03
    --eval_strategy steps
    --save_strategy steps
    --report_to tensorboard
    --overwrite_output_dir
    --save_total_limit 1
    --ddp_find_unused_parameters false
)

if [[ "${GRADIENT_CHECKPOINTING}" == "true" ]]; then
  cmd+=(--gradient_checkpointing)
fi
if [[ "${TRUST_REMOTE_CODE}" == "true" ]]; then
  cmd+=(--trust_remote_code)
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
  for lora_rank in "${LORA_RANKS[@]}"; do
    for method in "${METHODS[@]}"; do
      case "${method}" in
        "lora")
          lrs=(5e-4)
          method_args=(
            --adapter_method lora
            --adapter_optimizer default
            --lora_rank "${lora_rank}"
            --lora_alpha "${lora_rank}"
            "${adam_args[@]}"
          )
          ;;
        "lora_pro")
          lrs=(2e-4)
          method_args=(
            --adapter_method lora
            --adapter_optimizer lora_pro
            --lora_rank "${lora_rank}"
            --lora_alpha "${lora_rank}"
            "${adam_args[@]}"
          )
          ;;
        "svdlora_randomized")
          lrs=(2e-4 5e-4)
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
          lrs=(1.0)
          method_args=(
            "${sgd_args[@]}"
            --adapter_method lora
            --adapter_optimizer f3_psilora
            --lora_rank "${lora_rank}"
            --lora_alpha "${lora_rank}"
            --psilora_beta1 0.9
            --psilora_beta2 0.99
            --learning_rate_for_non_lora 1e-4
          )
          ;;
        "scaled_psilora")
          lrs=(0.2 0.5)
          method_args=(
            "${sgd_args[@]}"
            --adapter_method lora \
            --adapter_optimizer scaled_psilora \
            --lora_rank "$lora_rank" \
            --lora_alpha "$lora_rank" \
            --psilora_lookahead_iters "0" \
            --psilora_beta1 "0.0" \
            --psilora_beta2 "0.95" \
            --psilora_update_prox_reg "1e-5" \
            --psilora_momentum_prox_reg "1e-5" \
            --psilora_metric_prox_reg "1e-5" \
            --psilora_min_update_prox_reg "1e-6" \
            --psilora_min_momentum_prox_reg "1e-6" \
            --psilora_min_metric_prox_reg "1e-6" \
            --psilora_damping "1e-5" \
            --psilora_kfac_metric "true" \
            --psilora_metric_power "0.5" \
            --psilora_metric_type lowrank \
            --psilora_metric_rank_multiplier "1" \
            --psilora_momentum_rank_multiplier "1e-10" \
            --psilora_precondition_frequency "5" \
            --learning_rate_for_non_lora "1e-4"
          )
          ;;
        "scaled_psilora_lite")
          lrs=(0.2 0.5)
          method_args=(
            "${sgd_args[@]}"
            --adapter_method lora \
            --adapter_optimizer scaled_psilora \
            --lora_rank "$lora_rank" \
            --lora_alpha "$lora_rank" \
            --psilora_lookahead_iters "0" \
            --psilora_beta1 "0.0" \
            --psilora_beta2 "0.99" \
            --psilora_update_prox_reg "1e-5" \
            --psilora_momentum_prox_reg "1e-5" \
            --psilora_metric_prox_reg "1e-5" \
            --psilora_min_update_prox_reg "1e-6" \
            --psilora_min_momentum_prox_reg "1e-6" \
            --psilora_min_metric_prox_reg "1e-6" \
            --psilora_damping "1e-5" \
            --psilora_kfac_metric "true" \
            --psilora_metric_power "0.5" \
            --psilora_metric_type diagonal \
            --psilora_momentum_rank_multiplier "1e-10" \
            --learning_rate_for_non_lora "1e-4"
          )
          ;;
          *)
          echo "Unknown method: ${method}"
          exit 1
          ;;
      esac

      for lr in "${lrs[@]}"; do
        run_id="seed=${seed},method=${method},rank=${lora_rank},lr=${lr},gbs=${GLOBAL_BATCH_SIZE},steps=${MAX_STEPS}"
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
