#!/usr/bin/env bash

set -euo pipefail

MODE="${MODE:-single}"
SEED="${SEED:-0}"
LR="${LR:-0.2}"

if [[ -z "${EXPERIMENT:-}" ]]; then
  case "$MODE" in
    lite_prox_grid)
      EXPERIMENT="compare_methods_glue_roberta_lite_prox_grid"
      ;;
    full_momentum_rank)
      EXPERIMENT="compare_methods_glue_roberta_full_momentum_rank_probe"
      ;;
    *)
      EXPERIMENT="compare_methods_glue_roberta_momentum_fix_probe"
      ;;
  esac
fi

OUT_ROOT="output/${EXPERIMENT}"
DRY_RUN="${DRY_RUN:-0}"

PROX_REG="${PROX_REG:-1e-2}"
PSILORA_UPDATE_PROX_REG="${PSILORA_UPDATE_PROX_REG:-1e-2}"
PSILORA_MOMENTUM_PROX_REG="${PSILORA_MOMENTUM_PROX_REG:-1e-2}"  # keep low!
PSILORA_METRIC_PROX_REG="${PSILORA_METRIC_PROX_REG:-1e-6}"  # keep high!
PSILORA_MIN_UPDATE_PROX_REG="${PSILORA_MIN_UPDATE_PROX_REG:-1e-6}"
PSILORA_MIN_MOMENTUM_PROX_REG="${PSILORA_MIN_MOMENTUM_PROX_REG:-1e-2}"
PSILORA_MIN_METRIC_PROX_REG="${PSILORA_MIN_METRIC_PROX_REG:-1e-6}"

LORA_RANK="${LORA_RANK:-8}"
LITE_MOMENTUM_RANK_MULTIPLIER="${LITE_MOMENTUM_RANK_MULTIPLIER:-0.125}"
SCALED_MOMENTUM_RANK_MULTIPLIER="${SCALED_MOMENTUM_RANK_MULTIPLIER:-1}"

parse_words () {
  local var_name="$1"
  local default_value="$2"
  local raw_value="${!var_name:-$default_value}"
  # shellcheck disable=SC2206
  PARSED_WORDS=(${raw_value//,/ })
}

run_probe () {
  local task="$1"
  local method="$2"
  local seed="${3:-$SEED}"
  local suffix="${4:-}"

  case "$task" in
    cola|stsb) epochs=20 ;;
    qnli|sst2|qqp|mnli) epochs=3 ;;
    *) echo "bad task: $task"; return 1 ;;
  esac

  local common=(
    python src/run_glue.py
    --model_name_or_path roberta-base
    --target_modules "query, value"
    --do_train
    --per_device_train_batch_size 32
    --per_device_eval_batch_size 128
    --max_seq_length 128
    --eval_steps 500
    --logging_steps 10
    --bf16
    --lr_scheduler_type linear
    --warmup_ratio 0.00
    --eval_strategy steps
    --save_strategy no
    --load_best_model_at_end False
    --report_to tensorboard
    --ignore_mismatched_sizes
    --max_grad_norm 1.0
    --weight_decay 0.0
    --optim sgd
    --momentum 0.9
    --adapter_method lora
    --adapter_optimizer scaled_psilora
    --lora_rank "$LORA_RANK"
    --lora_alpha "$LORA_RANK"
    --psilora_lookahead_iters 0
    --psilora_prox_reg "$PROX_REG"
    --psilora_update_prox_reg "$PSILORA_UPDATE_PROX_REG"
    --psilora_momentum_prox_reg "$PSILORA_MOMENTUM_PROX_REG"
    --psilora_metric_prox_reg "$PSILORA_METRIC_PROX_REG"
    --psilora_min_update_prox_reg "$PSILORA_MIN_UPDATE_PROX_REG"
    --psilora_min_momentum_prox_reg "$PSILORA_MIN_MOMENTUM_PROX_REG"
    --psilora_min_metric_prox_reg "$PSILORA_MIN_METRIC_PROX_REG"
    --psilora_beta1 0.9
    --psilora_damping 1e-5
    --psilora_kfac_metric true
    --psilora_metric_power 0.5
    --learning_rate_for_non_lora 1e-4
    --task_name "$task"
    --num_train_epochs "$epochs"
    --learning_rate "$LR"
    --seed "$seed"
  )

  local extra
  if [[ "$method" == "scaled_psilora_lite" ]]; then
    extra=(
      --psilora_beta2 0.99
      --psilora_metric_type diagonal
      --psilora_momentum_rank_multiplier "$LITE_MOMENTUM_RANK_MULTIPLIER"
    )
  else
    extra=(
      --psilora_beta2 0.95
      --psilora_metric_type lowrank
      --psilora_metric_rank_multiplier 1
      --psilora_momentum_rank_multiplier "$SCALED_MOMENTUM_RANK_MULTIPLIER"
      --psilora_precondition_frequency 5
    )
  fi

  local run_id="seed=${seed},task=${task},method=${method},rank=${LORA_RANK},lr=${LR}${suffix:+,${suffix}}"
  local out="${OUT_ROOT}/${run_id}"
  if [[ "$DRY_RUN" == "1" ]]; then
    echo "would run: ${out}"
    printf 'CUDA_VISIBLE_DEVICES=%s ' "${CUDA_VISIBLE_DEVICES:-}"
    printf '%q ' "${common[@]}" --output_dir "$out" --logging_dir "$out/logs/" "${extra[@]}"
    printf '\n'
    return
  fi

  mkdir -p "$OUT_ROOT"
  if ! mkdir "$out" 2>/dev/null; then
    echo "skipping existing dir: ${out}"
    return
  fi

  echo "running: ${out}"
  "${common[@]}" --output_dir "$out" --logging_dir "$out/logs/" "${extra[@]}"
}

run_single () {
  parse_words TASKS "stsb cola qnli"
  local tasks=("${PARSED_WORDS[@]}")
  parse_words METHODS "scaled_psilora_lite"
  local methods=("${PARSED_WORDS[@]}")

  for task in "${tasks[@]}"; do
    for method in "${methods[@]}"; do
      run_probe "$task" "$method" "$SEED"
    done
  done
}

run_lite_prox_grid () {
  parse_words LITE_PROX_TASKS "cola stsb"
  local tasks=("${PARSED_WORDS[@]}")
  parse_words UPDATE_PROX_VALUES "1e-2 1e-5"
  local update_values=("${PARSED_WORDS[@]}")
  parse_words MOMENTUM_PROX_VALUES "1e-2 1e-1"
  local momentum_values=("${PARSED_WORDS[@]}")

  local grid_lr="${LITE_PROX_LR:-0.2}"
  local count=0

  submit_lite_prox () {
    local task="$1"
    local update_prox="$2"
    local momentum_prox="$3"
    local suffix="grid=lite_prox,upd=${update_prox},mom=${momentum_prox},min_mom=${PSILORA_MIN_MOMENTUM_PROX_REG}"
    LR="$grid_lr" \
    PSILORA_UPDATE_PROX_REG="$update_prox" \
    PSILORA_MOMENTUM_PROX_REG="$momentum_prox" \
      run_probe "$task" scaled_psilora_lite "$SEED" "$suffix"
    count=$((count + 1))
  }

  for task in "${tasks[@]}"; do
    for momentum_prox in "${momentum_values[@]}"; do
      submit_lite_prox "$task" "1e-5" "$momentum_prox"
    done
  done

  echo "checked ${count} lite prox-grid runs into ${OUT_ROOT}"
}

run_full_momentum_rank () {
  parse_words FULL_MOMENTUM_TASKS "cola stsb"
  local tasks=("${PARSED_WORDS[@]}")
  parse_words FULL_MOMENTUM_LRS "0.2"
  local lrs=("${PARSED_WORDS[@]}")
  parse_words FULL_MOMENTUM_RANK_VALUES "0.125 0.25 0.5 1"
  local rank_values=("${PARSED_WORDS[@]}")

  local count=0
  for task in "${tasks[@]}"; do
    for lr in "${lrs[@]}"; do
      for momentum_rank in "${rank_values[@]}"; do
        suffix="grid=full_momentum_rank,mrm=${momentum_rank}"
        LR="$lr" \
        SCALED_MOMENTUM_RANK_MULTIPLIER="$momentum_rank" \
        PSILORA_UPDATE_PROX_REG="${FULL_UPDATE_PROX_REG:-1e-2}" \
        PSILORA_MOMENTUM_PROX_REG="${FULL_MOMENTUM_PROX_REG:-1e-2}" \
        PSILORA_METRIC_PROX_REG="${FULL_METRIC_PROX_REG:-1e-5}" \
        PSILORA_MIN_UPDATE_PROX_REG="${FULL_MIN_UPDATE_PROX_REG:-1e-6}" \
        PSILORA_MIN_MOMENTUM_PROX_REG="${FULL_MIN_MOMENTUM_PROX_REG:-1e-6}" \
        PSILORA_MIN_METRIC_PROX_REG="${FULL_MIN_METRIC_PROX_REG:-1e-6}" \
          run_probe "$task" scaled_psilora "$SEED" "$suffix"
        count=$((count + 1))
      done
    done
  done
  echo "checked ${count} full momentum-rank runs into ${OUT_ROOT}"
}

case "$MODE" in
  single)
    run_single
    ;;
  lite_prox_grid)
    run_lite_prox_grid
    ;;
  full_momentum_rank)
    run_full_momentum_rank
    ;;
  *)
    echo "Unknown MODE=${MODE}. Use: single, lite_prox_grid, full_momentum_rank." >&2
    exit 1
    ;;
esac
