#!/usr/bin/env bash
# Runs coarse hyperparameter tuning for baselines on GLUE tasks.

set -euo pipefail

# Experiment configuration
EXPERIMENT="compare_methods_glue_roberta"
RUN_CMD="python src/run_glue.py"
EXTRA_ARGS="$*"

SEEDS=(0 1 2)
GLUE_TASKS=("mnli" "qnli" "sst2" "cola" "stsb" "qqp")
METHODS=("lora" "lora_pro" "full" "svdlora_randomized" "scaled_psilora" "scaled_psilora_lite")
LORA_RANKS=(8)

# - no saving models, an interrupted run has to restart from scratch
# - constant lr scheduler in order not to mess up tuning
# - num_train_epochs is 3 for big datasets, 20 for small datasets (mnli vs. mrpc)
cmd=(
  ${RUN_CMD} \
    --model_name_or_path roberta-base \
    --target_modules "query, value" \
    --do_train \
    --per_device_train_batch_size 32 \
    --per_device_eval_batch_size 128 \
    --max_seq_length 128 \
    --eval_steps 500 \
    --logging_steps 10 \
    --bf16 \
    --lr_scheduler_type "linear" \
    --warmup_ratio 0.00 \
    --eval_strategy steps \
    --save_strategy no \
    --load_best_model_at_end False \
    --report_to tensorboard \
    --ignore_mismatched_sizes \
    --max_grad_norm 1.0 \
    --weight_decay 0.0
)

shuffle_array() {
  printf '%s\n' "$@" | shuf
}

mapfile -t SEEDS_SHUFFLED < <(shuffle_array "${SEEDS[@]}")
mapfile -t GLUE_TASKS_SHUFFLED < <(shuffle_array "${GLUE_TASKS[@]}")
mapfile -t METHODS_SHUFFLED < <(shuffle_array "${METHODS[@]}")
mapfile -t LORA_RANKS_SHUFFLED < <(shuffle_array "${LORA_RANKS[@]}")

for seed in "${SEEDS_SHUFFLED[@]}"; do
  for task in "${GLUE_TASKS_SHUFFLED[@]}"; do

      # Set number of epochs based on task
      case $task in
        "mnli"|"qnli"|"sst2"|"qqp")
          num_train_epochs=3
          ;;
        "cola"|"stsb"|"rte"|"mrpc")
          num_train_epochs=20
          ;;
        *)
          echo "Unknown task: $task"
          exit 1
          ;;
      esac

      # Method
      sgd_args=(
        --optim sgd \
        --momentum 0.9
      )
      adam_args=(
        --optim adamw_torch \
        --adam_beta1 0.9 \
        --adam_beta2 0.99 \
        --adam_epsilon 1e-8
      )

    for lora_rank in "${LORA_RANKS_SHUFFLED[@]}"; do
      for method in "${METHODS_SHUFFLED[@]}"; do
        # Set method-specific hyperparameters
        case $method in
          "lora")
            lrs=(2e-4)
            method_args=(
              --adapter_method lora \
              --adapter_optimizer default \
              --lora_rank "$lora_rank" \
              --lora_alpha "$lora_rank" \
              "${adam_args[@]}"
            )
            ;;
          "full")
            lrs=(1e-5)
            method_args=(
              --adapter_method full \
              --adapter_optimizer default \
              "${adam_args[@]}"
            )
            ;;
          "lora_one")
            lrs=(2e-4)
            method_args=(
              --adapter_method lora \
              --adapter_optimizer lora_one \
              --lora_rank "$lora_rank" \
              --lora_alpha "$lora_rank" \
              --lora_one_init_batch_size 32 \
              --lora_one_init_iters 8 \
              --lora_one_gamma 128 \
              "${adam_args[@]}"
            )
            ;;
          "lora_pro")
            lrs=(2e-4)
            method_args=(
              --adapter_method lora \
              --adapter_optimizer lora_pro \
              --lora_rank "$lora_rank" \
              --lora_alpha "$lora_rank" \
              "${adam_args[@]}"
            )
            ;;
          "svdlora")
            lrs=(1e-4)
            method_args=(
              --adapter_method svdlora \
              --adapter_optimizer default \
              --lora_rank "$lora_rank" \
              --lora_alpha "$lora_rank" \
              "${adam_args[@]}"
            )
            ;;
          "svdlora_randomized")
            lrs=(2e-4)
            method_args=(
              --adapter_method svdlora \
              --adapter_optimizer default \
              --lora_rank "$lora_rank" \
              --lora_alpha "$lora_rank" \
              --svdlora_projection_backend randomized \
              "${adam_args[@]}"
            )
            ;;
          "svdlora_lanczos")
            lrs=(2e-4)
            method_args=(
              --adapter_method svdlora \
              --adapter_optimizer default \
              --lora_rank "$lora_rank" \
              --lora_alpha "$lora_rank" \
              --svdlora_projection_backend lanczos \
              "${adam_args[@]}"
            )
            ;;
          "precond_lora")
            lrs=(2e-3)
            method_args=(
              "${sgd_args[@]}"
              --adapter_method lora \
              --adapter_optimizer precond_lora \
              --lora_rank "$lora_rank" \
              --lora_alpha "$lora_rank" \
              --psilora_prox_reg 1e-2
            )
            ;;
          "psilora_proj")
            lrs=(5e-3)
            method_args=(
              "${sgd_args[@]}"
              --adapter_method lora \
              --adapter_optimizer psilora_proj \
              --lora_rank "$lora_rank" \
              --lora_alpha "$lora_rank" \
              --psilora_lookahead_iters "0" \
              --psilora_prox_reg "1e-2"
            )
            ;;
          "scaled_psilora")
            lrs=(0.02)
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
            lrs=(0.02)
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
            echo "Unknown method: $method"
            exit 1
            ;;
        esac

        for lr in "${lrs[@]}"; do
          echo "========================================"
          run_id="seed=${seed},task=${task},method=${method},rank=${lora_rank},lr=${lr}"

          output_dir="output/${EXPERIMENT}/${run_id}"
          if [[ -s "${output_dir}/all_results.json" ]]; then
            # echo "Skipping completed run: ${run_id}"
            # echo "----------------------------------------"
            continue
          fi
          if [[ -d "${output_dir}" ]]; then
            echo "Skipping non-empty directory: ${run_id}"
            echo "----------------------------------------"
            continue
          fi

          # Run command
          echo "Running run: ${run_id}"
          set +e  # don't exit on failure
          "${cmd[@]}" \
            --task_name "$task" \
            --num_train_epochs "$num_train_epochs" \
            --learning_rate "$lr" \
            --seed "$seed" \
            --output_dir "${output_dir}" \
            --logging_dir "${output_dir}/logs/" \
            "${method_args[@]}" \
            ${EXTRA_ARGS}
          run_status=$?
          set -e

          if [[ $run_status -eq 0 ]]; then
            echo "Completed run: ${run_id}"
          else
            echo "Run failed (continuing): ${run_id}"
          fi
          echo "----------------------------------------"

        done
      done
    done
  done
done
