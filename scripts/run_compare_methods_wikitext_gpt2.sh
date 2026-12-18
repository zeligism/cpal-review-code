#!/usr/bin/env bash
# Compares different training methods on WikiText with GPT-2

set -euo pipefail

source "scripts/gpu_count.sh"
RUNNER=(torchrun --standalone --nproc_per_node "$(gpu_count)")

# Experiment configuration
EXPERIMENT="compare_methods_wikitext_gpt2"
EXTRA_ARGS="$*"

SEEDS=(0)
LORA_RANKS=(8)
METHODS=("lora" "lora_one" "lora_pro" "scaled_psilora" "scaled_psilora_async" "svdlora" "full")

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
lora_rank=8

cmd=(
  "${RUNNER[@]}" src/run_clm.py \
    --model_name_or_path gpt2 \
    --dataset_name wikitext \
    --dataset_config_name wikitext-103-raw-v1 \
    --target_modules c_attn,c_proj \
    --do_train \
    --do_eval \
    --block_size 1024 \
    --per_device_train_batch_size 4 \
    --eval_steps 500 \
    --save_steps 1000 \
    --logging_steps 10 \
    --bf16 \
    --lr_scheduler_type "linear" \
    --warmup_ratio 0.03 \
    --eval_strategy steps \
    --save_strategy steps \
    --report_to tensorboard \
    --save_total_limit 1 \
    --max_steps 18000
)

for seed in "${SEEDS[@]}"; do
  for method in "${METHODS[@]}"; do
    # Set method-specific hyperparameters
    case $method in
      "lora")
        lrs=(1e-4 2e-4 5e-4)
        method_args=(
          --adapter_method lora \
          --adapter_optimizer default \
          --lora_rank "$lora_rank" \
          --lora_alpha "$lora_rank" \
          "${adam_args[@]}"
        )
        ;;
      "full")
        lrs=(5e-5 1e-4 2e-4)
        method_args=(
          --adapter_method full \
          --adapter_optimizer default \
          "${adam_args[@]}"
        )
        ;;
      "lora_one")
        lrs=(1e-4 2e-4 5e-4)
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
        lrs=(1e-4 2e-4 5e-4)
        method_args=(
          --adapter_method lora \
          --adapter_optimizer lora_pro \
          --lora_rank "$lora_rank" \
          --lora_alpha "$lora_rank" \
          "${adam_args[@]}"
        )
        ;;
      "svdlora")
        lrs=(1e-4 2e-4 5e-4)
        method_args=(
          --adapter_method svdlora \
          --adapter_optimizer default \
          --lora_rank "$lora_rank" \
          --lora_alpha "$lora_rank" \
          "${adam_args[@]}"
        )
        ;;
      "scaled_psilora")
        lrs=(0.5 1.0 2.0)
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
          --learning_rate_for_non_lora "2e-3"
        )
        ;;
      "scaled_psilora_async")
        lrs=(0.5 1.0 2.0)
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
          --learning_rate_for_non_lora "2e-3"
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
        echo "Skipping completed run: ${run_id}"
        echo "----------------------------------------"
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
      set -x  # print full command
      "${cmd[@]}" \
        --learning_rate "$lr" \
        --seed "$seed" \
        --output_dir "${output_dir}" \
        --logging_dir "${output_dir}/logs/" \
        "${method_args[@]}" \
        ${EXTRA_ARGS}
      run_status=$?
      set +x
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
