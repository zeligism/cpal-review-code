#!/usr/bin/env bash
# Runs coarse hyperparameter tuning for baselines on SQuADv2 with T5.

set -euo pipefail

# Experiment configuration
EXPERIMENT="compare_methods_squadv2_t5"
RUN_CMD="python src/run_seq2seq_qa.py"
EXTRA_ARGS="$*"

SEEDS=(0 1)
# METHODS=("lora" "lora_one" "lora_pro" "full" "svdlora" "psilora" "psilora_async" "psilora_proj" "scaled_psilora" "scaled_psilora_async" "precond_lora")
METHODS=("lora" "lora_one" "lora_pro" "full" "scaled_psilora" "scaled_psilora_async")
LORA_RANKS=(8)

# - no saving models, an interrupted run has to restart from scratch
cmd=(
  ${RUN_CMD} \
    --model_name_or_path google-t5/t5-small \
    --dataset_name squad_v2 \
    --target_modules "q,v" \
    --context_column context \
    --question_column question \
    --answer_column answers \
    --do_train \
    --do_eval \
    --lr_scheduler_type "linear" \
    --evaluation_strategy steps \
    --save_strategy no \
    --eval_steps 2000 \
    --logging_steps 50 \
    --per_device_train_batch_size 12 \
    --max_seq_length 384 \
    --doc_stride 128 \
    --num_train_epochs 2 \
    --warmup_ratio 0.03 \
    --bf16 \
    --report_to tensorboard \
    --version_2_with_negative \
    --predict_with_generate \
    --generation_max_length 16 \
    --generation_num_beams 1 \
    --save_total_limit 1
)

shuffle_array() {
  printf '%s\n' "$@" | shuf
}

mapfile -t SEEDS_SHUFFLED < <(shuffle_array "${SEEDS[@]}")
mapfile -t METHODS_SHUFFLED < <(shuffle_array "${METHODS[@]}")
mapfile -t LORA_RANKS_SHUFFLED < <(shuffle_array "${LORA_RANKS[@]}")

for seed in "${SEEDS_SHUFFLED[@]}"; do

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
          lrs=(2e-4 5e-4 1e-3)
          method_args=(
            --adapter_method lora \
            --adapter_optimizer default \
            --lora_rank "$lora_rank" \
            --lora_alpha "$lora_rank" \
            "${adam_args[@]}"
          )
          ;;
        "full")
          lrs=(2e-5 5e-5 1e-4)
          method_args=(
            --adapter_method full \
            --adapter_optimizer default \
            "${adam_args[@]}"
          )
          ;;
        "lora_one")
          lrs=(2e-4 5e-4 1e-3)
          method_args=(
            --adapter_method lora \
            --adapter_optimizer lora_one \
            --lora_rank "$lora_rank" \
            --lora_alpha "$lora_rank" \
            --lora_one_init_batch_size 1 \
            --lora_one_init_iters 8 \
            --lora_one_gamma 128 \
            "${adam_args[@]}"
          )
          ;;
        "lora_pro")
          lrs=(2e-4 5e-4 1e-3)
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
        "psilora")
          lrs=(5e-3)
          method_args=(
            "${sgd_args[@]}"
            --adapter_method lora \
            --adapter_optimizer psilora \
            --lora_rank "$lora_rank" \
            --lora_alpha "$lora_rank" \
            --psilora_lookahead_iters "0" \
            --psilora_prox_reg "1e-2" \
            --learning_rate_for_non_lora "5e-3"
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
          lrs=(0.2 0.5 1.0)
          method_args=(
            "${sgd_args[@]}"
            --adapter_method lora \
            --adapter_optimizer scaled_psilora \
            --lora_rank "$lora_rank" \
            --lora_alpha "$lora_rank" \
            --psilora_lookahead_iters "0" \
            --psilora_prox_reg "1e-2" \
            --psilora_beta1 "0.9" \
            --psilora_beta2 "0.99" \
            --psilora_damping "1e-5" \
            --psilora_kfac_metric "true" \
            --psilora_metric_power "0.5" \
            --learning_rate_for_non_lora "1e-4"
          )
          ;;
        "scaled_psilora_async")
          lrs=(0.2 0.5 1.0)
          method_args=(
            "${sgd_args[@]}"
            --adapter_method lora \
            --adapter_optimizer scaled_psilora_async \
            --lora_rank "$lora_rank" \
            --lora_alpha "$lora_rank" \
            --psilora_lookahead_iters "0" \
            --psilora_prox_reg "1e-2" \
            --psilora_beta1 "0.9" \
            --psilora_beta2 "0.99" \
            --psilora_damping "1e-5" \
            --psilora_kfac_metric "true" \
            --psilora_metric_power "0.5" \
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
        run_id="seed=${seed},method=${method},rank=${lora_rank},lr=${lr}"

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
