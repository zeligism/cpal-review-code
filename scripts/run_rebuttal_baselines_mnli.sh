#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

EXPERIMENT="${EXPERIMENT:-rebuttal_baselines_mnli}"
MODEL_NAME="${MODEL_NAME:-roberta-base}"
RANK="${RANK:-8}"
EPOCHS="${EPOCHS:-}"
EVAL_STEPS="${EVAL_STEPS:-500}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-128}"
DRY_RUN="${DRY_RUN:-0}"

read -r -a SEED_LIST <<< "${SEEDS:-0 1 2}"
read -r -a METHOD_LIST <<< "${METHODS:-lora_one dora galore rplora_adamw}"
read -r -a TASK_LIST <<< "${GLUE_TASKS:-mnli qnli sst2 cola stsb qqp}"

LORA_ONE_LEARNING_RATES=(2e-4 5e-4)
DORA_LEARNING_RATES=(2e-4 5e-4)
GALORE_LEARNING_RATES=(1e-5 2e-5)
RPLORA_ADAMW_LEARNING_RATES=(2e-4 5e-4)
RPLORA_SGD_LEARNING_RATES=(1e-3 2e-3)
EXTRA_ARGS=("$@")

common_args=(
  python src/run_glue.py
  --model_name_or_path "$MODEL_NAME"
  --target_modules "query,value"
  --do_train
  --do_eval
  --per_device_train_batch_size "$TRAIN_BATCH_SIZE"
  --per_device_eval_batch_size "$EVAL_BATCH_SIZE"
  --max_seq_length 128
  --eval_steps "$EVAL_STEPS"
  --logging_steps 10
  --bf16
  --lr_scheduler_type linear
  --warmup_ratio 0.0
  --eval_strategy steps
  --save_strategy no
  --load_best_model_at_end False
  --report_to tensorboard
  --ignore_mismatched_sizes
  --max_grad_norm 1.0
  --weight_decay 0.0
  --optim adamw_torch
  --adam_beta1 0.9
  --adam_beta2 0.99
  --adam_epsilon 1e-8
)

run_method() {
  local task="$1"
  local method="$2"
  local seed="$3"
  local epochs
  local learning_rate
  local -a learning_rates
  local -a method_args

  if [[ -n "$EPOCHS" ]]; then
    epochs="$EPOCHS"
  else
    case "$task" in
      mnli|qnli|sst2|qqp)
        epochs=3
        ;;
      cola|stsb|rte|mrpc)
        epochs=20
        ;;
      *)
        echo "Unknown GLUE task: $task" >&2
        return 2
        ;;
    esac
  fi

  case "$method" in
    lora_one)
      learning_rates=("${LORA_ONE_LEARNING_RATES[@]}")
      method_args=(
        --adapter_method lora
        --adapter_optimizer lora_one
        --lora_rank "$RANK"
        --lora_alpha "$RANK"
        --lora_one_init_batch_size "$TRAIN_BATCH_SIZE"
        --lora_one_init_iters "${LORA_ONE_INIT_ITERS:-8}"
        --lora_one_gamma "${LORA_ONE_GAMMA:-128}"
      )
      ;;
    dora)
      learning_rates=("${DORA_LEARNING_RATES[@]}")
      method_args=(
        --adapter_method dora
        --adapter_optimizer default
        --lora_rank "$RANK"
        --lora_alpha "$RANK"
      )
      ;;
    galore)
      learning_rates=("${GALORE_LEARNING_RATES[@]}")
      method_args=(
        --adapter_method full
        --adapter_optimizer galore
        --galore_rank "$RANK"
        --galore_update_proj_gap "${GALORE_UPDATE_PROJ_GAP:-200}"
        --galore_scale "${GALORE_SCALE:-0.25}"
        --galore_proj_type "${GALORE_PROJ_TYPE:-std}"
      )
      ;;
    rplora|rplora_adamw)
      learning_rates=("${RPLORA_ADAMW_LEARNING_RATES[@]}")
      method_args=(
        --optim adamw_torch
        --adapter_method lora
        --adapter_optimizer precond_lora
        --lora_rank "$RANK"
        --lora_alpha "$RANK"
        --psilora_prox_reg "${RPLORA_ADAMW_REG:-${RPLORA_REG:-1e-6}}"
      )
      ;;
    rplora_sgd)
      learning_rates=("${RPLORA_SGD_LEARNING_RATES[@]}")
      method_args=(
        --optim sgd
        --momentum "${RPLORA_SGD_MOMENTUM:-0.9}"
        --adapter_method lora
        --adapter_optimizer precond_lora
        --lora_rank "$RANK"
        --lora_alpha "$RANK"
        --psilora_prox_reg "${RPLORA_SGD_REG:-1e-7}"
      )
      ;;
    *)
      echo "Unknown method: $method" >&2
      return 2
      ;;
  esac

  for learning_rate in "${learning_rates[@]}"; do
    local run_id="seed=${seed},task=${task},method=${method},rank=${RANK},lr=${learning_rate}"
    local output_dir="output/${EXPERIMENT}/${run_id}"
    local command=(
      "${common_args[@]}"
      --task_name "$task"
      --num_train_epochs "$epochs"
      --learning_rate "$learning_rate"
      --seed "$seed"
      --output_dir "$output_dir"
      --logging_dir "$output_dir/logs"
      "${method_args[@]}"
      "${EXTRA_ARGS[@]}"
    )

    if [[ "$DRY_RUN" == "1" ]]; then
      printf 'RUN task=%s method=%s seed=%s lr=%s: ' "$task" "$method" "$seed" "$learning_rate"
      printf '%q ' "${command[@]}"
      printf '\n'
      continue
    fi

    if [[ -s "$output_dir/all_results.json" ]]; then
      echo "Skipping completed run: $run_id"
      continue
    fi
    if [[ -d "$output_dir" ]]; then
      echo "Skipping existing incomplete run: $run_id" >&2
      continue
    fi

    echo "Running: $run_id"
    "${command[@]}"
  done
}

for task in "${TASK_LIST[@]}"; do
  for seed in "${SEED_LIST[@]}"; do
    for method in "${METHOD_LIST[@]}"; do
      run_method "$task" "$method" "$seed"
    done
  done
done