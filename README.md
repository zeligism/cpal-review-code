# Anonymous Research Code

This repository contains PyTorch implementations of SVD-free low-rank
optimization methods, experiment launchers, analysis notebooks, and tests.

## Installation

Use Python 3.10 or later. Install a PyTorch build suitable for your hardware
before installing the remaining dependencies. `transformers` is pinned to the
tested 4.x release because the training arguments used here are not compatible
with Transformers 5.x.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run commands from the repository root. Experiment logs and checkpoints are
written under `output/`. The repository does not include model weights,
datasets, or raw training logs; the launchers download public models and data
when run.

## Experiments

| Experiment | Launchers | Analysis |
| --- | --- | --- |
| Synthetic linear task | [`deterministic`](scripts/run_compare_methods_linear_deterministic.sh), [`stochastic`](scripts/run_compare_methods_linear_stochastic.sh), [`momentum rank`](scripts/run_compare_momentum_rank_linear_stochastic.sh) | [`analysis`](notebooks/plot.ipynb) |
| RoBERTa-base / GLUE | [`learning-rate tuning`](scripts/run_tune_methods_glue_roberta.sh), [`comparison sweep`](scripts/run_compare_methods_glue_roberta.sh) | [`analysis`](notebooks/plot_compare_methods_glue_roberta.ipynb) |
| GLUE-MNLI ablations | [`metric`](scripts/run_ablation_psilora_scaled_metric.sh), [`damping`](scripts/run_ablation_psilora_scaled_damping.sh) | [`metric`](notebooks/plot_ablation_psilora_scaled_metric.ipynb), [`damping`](notebooks/plot_ablation_psilora_scaled_damping.ipynb) |
| Qwen2.5-1.5B / WikiText-103 | [`comparison sweep`](scripts/run_compare_methods_wikitext_qwen_1_5b.sh) | [`analysis`](notebooks/plot_compare_methods_wikitext_qwen_1_5b.ipynb) |
| Qwen2.5-1.5B systems benchmark | [`resource benchmark`](scripts/benchmark_qwen_resources.py) | [`analysis`](notebooks/plot_qwen_resource_comparison.ipynb) |

Check each launcher for its default learning rates, seeds, and output
directory before running it. The GLUE sweep runs a subset of methods by
default. The Qwen systems benchmark is separate from the learning-curve sweep;
its `--dry-run` option prints commands without launching training.

For example, the following prints the four-GPU benchmark commands without
starting training:

```bash
python scripts/benchmark_qwen_resources.py --dry-run \
  --num-gpus 4 --rank 8 --seed 0 --block-size 1024 \
  --global-batch-size 32 --per-device-train-batch-size 8 \
  --warmup-steps 50 --measured-steps 1000 \
  --methods lora_adamw rplora_adamw lora_one dora lora_pro rsvdlora galore \
    f_psilora_rf0 f_psilora_rfr \
  --output-root output/qwen_resource_comparison_4gpu
```

## Tests

```bash
python -m pytest -q
```

Most tests use CPU fixtures. Running the model-training experiments requires
the corresponding accelerator, model access, and dataset access.
