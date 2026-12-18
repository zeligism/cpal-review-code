#!/usr/bin/env bash
# Compare momentum ranks on the mini-batch linear task.

set -euo pipefail

# Experiment configuration
TASK=linear
EXPERIMENT="compare_momentum_rank_linear_stochastic"
RUN_CMD=(python -m src.run batch_size=64 momentum=0.75)

# TODO: test <1
# Baseline method arguments
SVDLORA_ARGS="method=svdlora optimizer=sgd lr=0.1"
PSILORA_1_RANKMULT_1_ARGS="method=lora optimizer=psilora psilora_iters=1 psilora_rank_multiplier=1 lr=0.1"
PSILORA_1_RANKMULT_2_ARGS="method=lora optimizer=psilora psilora_iters=1 psilora_rank_multiplier=2 lr=0.1"
PSILORA_1_RANKMULT_4_ARGS="method=lora optimizer=psilora psilora_iters=1 psilora_rank_multiplier=4 lr=0.1"
PSILORA_2_RANKMULT_1_ARGS="method=lora optimizer=psilora psilora_iters=2 psilora_rank_multiplier=1 lr=0.1"
PSILORA_2_RANKMULT_2_ARGS="method=lora optimizer=psilora psilora_iters=2 psilora_rank_multiplier=2 lr=0.1"
PSILORA_2_RANKMULT_4_ARGS="method=lora optimizer=psilora psilora_iters=2 psilora_rank_multiplier=4 lr=0.1"
PSILORA_8_RANKMULT_1_ARGS="method=lora optimizer=psilora psilora_iters=8 psilora_rank_multiplier=1 lr=0.1"
PSILORA_8_RANKMULT_2_ARGS="method=lora optimizer=psilora psilora_iters=8 psilora_rank_multiplier=2 lr=0.1"
PSILORA_8_RANKMULT_4_ARGS="method=lora optimizer=psilora psilora_iters=8 psilora_rank_multiplier=4 lr=0.1"

# Loops
SEEDS=(0 1 2 3 4)
METHODS=(
  "${SVDLORA_ARGS}"
  "${PSILORA_1_RANKMULT_1_ARGS}"
  "${PSILORA_1_RANKMULT_2_ARGS}"
  "${PSILORA_1_RANKMULT_4_ARGS}"
  "${PSILORA_2_RANKMULT_1_ARGS}"
  "${PSILORA_2_RANKMULT_2_ARGS}"
  "${PSILORA_2_RANKMULT_4_ARGS}"
  "${PSILORA_8_RANKMULT_1_ARGS}"
  "${PSILORA_8_RANKMULT_2_ARGS}"
  "${PSILORA_8_RANKMULT_4_ARGS}"
)

# Run experiments
for seed in "${SEEDS[@]}"; do
  for METHOD_ARGS in "${METHODS[@]}"; do
    echo "========================================"
    echo "Running seed=${seed} with method args: ${METHOD_ARGS}"
    read -r -a method_args <<< "$METHOD_ARGS"
    cmd=("${RUN_CMD[@]}" "seed=${seed}" "experiment=${EXPERIMENT}" "task=${TASK}"
         "${method_args[@]}" "$@" continue_training=true)
    printf '+'
    printf ' %q' "${cmd[@]}"
    printf '\n'
    "${cmd[@]}"
    echo "Finished seed=${seed} with method args: ${METHOD_ARGS}"
    echo "----------------------------------------"
  done
done