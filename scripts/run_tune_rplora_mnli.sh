#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

EXPERIMENT="${EXPERIMENT:-tune_rplora_mnli}"
SEED="${SEED:-0}"
read -r -a ADAMW_LR_LIST <<< "${RPLORA_ADAMW_LRS:-3e-5 1e-4 2e-4}"
read -r -a SGD_LR_LIST <<< "${RPLORA_SGD_LRS:-1e-3 2e-3 5e-3}"
EXTRA_ARGS=("$@")

for learning_rate in "${ADAMW_LR_LIST[@]}"; do
  EXPERIMENT="$EXPERIMENT" \
  METHODS=rplora_adamw \
  SEEDS="$SEED" \
  RPLORA_ADAMW_LR="$learning_rate" \
    bash scripts/run_rebuttal_baselines_mnli.sh "${EXTRA_ARGS[@]}"
done

for learning_rate in "${SGD_LR_LIST[@]}"; do
  EXPERIMENT="$EXPERIMENT" \
  METHODS=rplora_sgd \
  SEEDS="$SEED" \
  RPLORA_SGD_LR="$learning_rate" \
  RPLORA_SGD_MOMENTUM="${RPLORA_SGD_MOMENTUM:-0.9}" \
    bash scripts/run_rebuttal_baselines_mnli.sh "${EXTRA_ARGS[@]}"
done