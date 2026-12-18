#!/usr/bin/env python3

import argparse
import json
import os
import shlex
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for candidate in (REPO_ROOT, SRC_ROOT):
    candidate_str = str(candidate)
    if candidate_str not in sys.path:
        sys.path.insert(0, candidate_str)

from src.models import LoRALinear
from src.psilora.lora_access import get_lora_weights, iter_lora_modules
from src.psilora.optimizers import (
    PSILoraAsyncOptimizer,
    PSILoraOptimizer,
    ScaledPSILoraAsyncOptimizer,
    ScaledPSILoraOptimizer,
)

SUPPORTED_METHODS = ("psilora", "psilora_async", "scaled_psilora", "scaled_psilora_async")


@dataclass(frozen=True)
class DistContext:
    is_distributed: bool
    rank: int
    world_size: int
    local_rank: int
    device: torch.device


class ToyLoRAStack(nn.Module):
    def __init__(self, *, in_features: int, hidden_features: int, out_features: int, depth: int, rank: int):
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be >= 2")
        layers: list[nn.Module] = []
        layers.append(LoRALinear(in_features, hidden_features, rank=rank, bias=False))
        for _ in range(depth - 2):
            layers.append(LoRALinear(hidden_features, hidden_features, rank=rank, bias=False))
        layers.append(LoRALinear(hidden_features, out_features, rank=rank, bias=False))
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for idx, layer in enumerate(self.layers):
            h = layer(h)
            if idx < len(self.layers) - 1:
                h = torch.relu(h)
        return h


def _sync_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _parse_methods(raw_methods: str) -> list[str]:
    methods = [item.strip() for item in raw_methods.split(",") if item.strip()]
    if not methods:
        raise ValueError("At least one method must be provided.")
    unknown = sorted(set(methods) - set(SUPPORTED_METHODS))
    if unknown:
        raise ValueError(f"Unsupported methods: {', '.join(unknown)}")
    deduped: list[str] = []
    seen: set[str] = set()
    for method in methods:
        if method not in seen:
            deduped.append(method)
            seen.add(method)
    return deduped


def _parse_pairs(raw_pairs: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    if not raw_pairs.strip():
        return pairs
    for entry in raw_pairs.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if ":" not in entry:
            raise ValueError(f"Invalid pair '{entry}'. Expected format 'sync:async'.")
        left, right = [item.strip() for item in entry.split(":", 1)]
        if left not in SUPPORTED_METHODS or right not in SUPPORTED_METHODS:
            raise ValueError(f"Unsupported parity pair '{entry}'.")
        pairs.append((left, right))
    return pairs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark PSI-LoRA sync vs async throughput/parity under DDP (torchrun-compatible)."
    )
    parser.add_argument("--output-file", type=Path, default=REPO_ROOT / "output" / "async_ddp_benchmark" / "report.json")
    parser.add_argument(
        "--markdown-output-file",
        type=Path,
        default=None,
        help="Optional markdown summary path. Defaults to sibling `report.md` next to --output-file.",
    )
    parser.add_argument("--methods", default="psilora,psilora_async,scaled_psilora,scaled_psilora_async")
    parser.add_argument("--parity-pairs", default="psilora:psilora_async,scaled_psilora:scaled_psilora_async")
    parser.add_argument("--parity-rel-threshold", type=float, default=1e-4)
    parser.add_argument("--parity-abs-threshold", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--measured-steps", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--in-features", type=int, default=512)
    parser.add_argument("--hidden-features", type=int, default=512)
    parser.add_argument("--out-features", type=int, default=512)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--backend", choices=["auto", "gloo", "nccl"], default="auto")
    parser.add_argument("--same-data-across-ranks", action="store_true", default=True)
    parser.add_argument("--different-data-across-ranks", action="store_true")
    parser.add_argument("--lr", type=float, default=5e-2)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--prox-reg", type=float, default=1e-2)
    parser.add_argument("--min-metric-prox-reg", type=float, default=1e-8)
    parser.add_argument("--min-update-prox-reg", type=float, default=1e-5)
    parser.add_argument("--lookahead-iters", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--learning-rate-for-non-lora", type=float, default=1e-3)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.99)
    parser.add_argument("--damping", type=float, default=1e-5)
    parser.add_argument("--metric-power", type=float, default=0.5)
    parser.add_argument("--precondition-frequency", type=int, default=1)
    parser.add_argument("--start-preconditioning-step", type=int, default=1)
    parser.add_argument("--metric-comm-mode", choices=["auto", "all_reduce", "reduce_scatter"], default="all_reduce")
    parser.add_argument("--async-no-lora-autograd-grads", action="store_true", default=False)
    parser.add_argument("--async-with-lora-autograd-grads", action="store_true")
    return parser.parse_args()


def _resolve_device_and_backend(args: argparse.Namespace) -> tuple[torch.device, str]:
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("`--device cuda` requested, but CUDA is not available.")

    if args.backend == "auto":
        backend = "nccl" if device.type == "cuda" else "gloo"
    else:
        backend = args.backend

    if backend == "nccl" and device.type != "cuda":
        raise ValueError("NCCL backend requires CUDA device.")

    return device, backend


def _init_dist(args: argparse.Namespace) -> DistContext:
    device, backend = _resolve_device_and_backend(args)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    is_distributed = world_size > 1
    if is_distributed:
        if backend == "nccl":
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        dist.init_process_group(backend=backend)

    return DistContext(
        is_distributed=is_distributed,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        device=device,
    )


def _finalize_dist(ctx: DistContext) -> None:
    if ctx.is_distributed and dist.is_initialized():
        dist.destroy_process_group()


def _build_batches(args: argparse.Namespace, *, rank: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    same_data = bool(args.same_data_across_ranks) and not bool(args.different_data_across_ranks)
    seed_offset = 0 if same_data else rank * 100_000
    gen = torch.Generator(device="cpu").manual_seed(int(args.seed) + seed_offset)

    total_steps = int(args.warmup_steps) + int(args.measured_steps)
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(total_steps):
        inputs = torch.randn(int(args.batch_size), int(args.in_features), generator=gen)
        targets = torch.randn(int(args.batch_size), int(args.out_features), generator=gen)
        batches.append((inputs, targets))
    return batches


def _build_model(args: argparse.Namespace, device: torch.device) -> nn.Module:
    model = ToyLoRAStack(
        in_features=int(args.in_features),
        hidden_features=int(args.hidden_features),
        out_features=int(args.out_features),
        depth=int(args.depth),
        rank=int(args.rank),
    )
    return model.to(device)


def _build_optimizer(method: str, model, args: argparse.Namespace):
    common_kwargs = {
        "params": model.parameters(),
        "model_context": model,
        "lr": float(args.lr),
        "lookahead_iters": int(args.lookahead_iters),
        "prox_reg": float(args.prox_reg),
        "max_grad_norm": float(args.max_grad_norm),
        "scale_prox_reg_with_lr": True,
    }

    async_no_lora_autograd_grads = bool(args.async_no_lora_autograd_grads) and not bool(
        args.async_with_lora_autograd_grads
    )

    if method == "psilora":
        return PSILoraOptimizer(
            **common_kwargs,
            momentum=float(args.momentum),
            momentum_rank_multiplier=1.0,
            sgd_args_for_other_parameters={
                "lr": float(args.learning_rate_for_non_lora),
                "momentum": float(args.momentum),
            },
        )
    if method == "psilora_async":
        return PSILoraAsyncOptimizer(
            **common_kwargs,
            momentum=float(args.momentum),
            momentum_rank_multiplier=1.0,
            sgd_args_for_other_parameters={
                "lr": float(args.learning_rate_for_non_lora),
                "momentum": float(args.momentum),
            },
            no_lora_autograd_grads=async_no_lora_autograd_grads,
        )
    if method == "scaled_psilora":
        return ScaledPSILoraOptimizer(
            **common_kwargs,
            betas=(float(args.beta1), float(args.beta2)),
            damping=float(args.damping),
            min_metric_prox_reg=float(args.min_metric_prox_reg),
            min_update_prox_reg=float(args.min_update_prox_reg),
            metric_type="diagonal",
            kfac_metric=True,
            metric_power=float(args.metric_power),
            momentum_rank_multiplier=1.0,
            metric_rank_multiplier=1.0,
            scaled_momentum_mode="normal",
            precondition_frequency=int(args.precondition_frequency),
            start_preconditioning_step=int(args.start_preconditioning_step),
            metric_comm_mode=str(args.metric_comm_mode),
            adam_args_for_other_parameters={
                "lr": float(args.learning_rate_for_non_lora),
                "weight_decay": 0.0,
            },
            loss_reduction="mean",
        )
    if method == "scaled_psilora_async":
        return ScaledPSILoraAsyncOptimizer(
            **common_kwargs,
            betas=(float(args.beta1), float(args.beta2)),
            damping=float(args.damping),
            min_metric_prox_reg=float(args.min_metric_prox_reg),
            min_update_prox_reg=float(args.min_update_prox_reg),
            metric_type="diagonal",
            kfac_metric=True,
            metric_power=float(args.metric_power),
            momentum_rank_multiplier=1.0,
            metric_rank_multiplier=1.0,
            scaled_momentum_mode="normal",
            precondition_frequency=int(args.precondition_frequency),
            start_preconditioning_step=int(args.start_preconditioning_step),
            metric_comm_mode=str(args.metric_comm_mode),
            adam_args_for_other_parameters={
                "lr": float(args.learning_rate_for_non_lora),
                "weight_decay": 0.0,
            },
            loss_reduction="mean",
            no_lora_autograd_grads=async_no_lora_autograd_grads,
        )
    raise ValueError(f"Unsupported method: {method}")


def _collect_lora_weights(model) -> dict[str, torch.Tensor]:
    base_model = model.module if hasattr(model, "module") else model
    tensors: dict[str, torch.Tensor] = {}
    for module_name, module in iter_lora_modules(base_model):
        weight_in, weight_out = get_lora_weights(module)
        tensors[f"{module_name}.lora_A"] = weight_in.detach().cpu().clone()
        tensors[f"{module_name}.lora_B"] = weight_out.detach().cpu().clone()
    return tensors


def _safe_mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(statistics.fmean(values))


def _safe_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": _safe_mean(values),
        "median": float(statistics.median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _gather_object(ctx: DistContext, obj: Any) -> list[Any]:
    if not ctx.is_distributed:
        return [obj]
    gathered = [None for _ in range(ctx.world_size)]
    dist.all_gather_object(gathered, obj)
    return gathered


def _per_rank_max_lora_delta(rank_states: list[dict[str, torch.Tensor]]) -> float:
    if not rank_states:
        return 0.0
    reference = rank_states[0]
    max_delta = 0.0
    for state in rank_states[1:]:
        for key, tensor in reference.items():
            delta = float((tensor - state[key]).norm().item())
            if delta > max_delta:
                max_delta = delta
    return max_delta


def _run_method(method: str, args: argparse.Namespace, ctx: DistContext, batches: list[tuple[torch.Tensor, torch.Tensor]]) -> dict[str, Any]:
    torch.manual_seed(int(args.seed))
    model = _build_model(args, ctx.device)
    model.train()

    if ctx.is_distributed:
        if ctx.device.type == "cuda":
            model = DistributedDataParallel(model, device_ids=[ctx.local_rank], output_device=ctx.local_rank)
        else:
            model = DistributedDataParallel(model)

    optimizer = _build_optimizer(method, model, args)

    total_steps = int(args.warmup_steps) + int(args.measured_steps)
    measured_times: list[float] = []
    runtime_metric_samples: dict[str, list[float]] = {}

    for step_idx in range(total_steps):
        input_cpu, target_cpu = batches[step_idx]
        inputs = input_cpu.to(ctx.device)
        targets = target_cpu.to(ctx.device)

        _sync_if_needed(ctx.device)
        step_start = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = F.mse_loss(outputs, targets, reduction="mean")
        loss.backward()
        optimizer.step()

        _sync_if_needed(ctx.device)
        step_dt = float(time.perf_counter() - step_start)

        get_runtime_metrics = getattr(optimizer, "get_runtime_metrics", None)
        if callable(get_runtime_metrics):
            runtime_metrics = get_runtime_metrics()
            for key, value in runtime_metrics.items():
                runtime_metric_samples.setdefault(key, []).append(float(value))

        if step_idx >= int(args.warmup_steps):
            measured_times.append(step_dt)

    local_report = {
        "rank": ctx.rank,
        "step_times_s": measured_times,
        "runtime_metrics_mean": {key: _safe_mean(values) for key, values in runtime_metric_samples.items()},
        "lora_weights": _collect_lora_weights(model),
    }

    gathered = _gather_object(ctx, local_report)
    if ctx.rank != 0:
        return {}

    rank_means = [_safe_mean(item["step_times_s"]) for item in gathered]
    mean_step_time = _safe_mean(rank_means)
    global_batch = float(args.batch_size) * float(ctx.world_size)
    global_samples_per_s = float(global_batch / mean_step_time) if mean_step_time > 0.0 else 0.0

    metric_keys = sorted({key for item in gathered for key in item["runtime_metrics_mean"].keys()})
    runtime_metric_mean = {}
    for key in metric_keys:
        runtime_metric_mean[key] = _safe_mean(
            [float(item["runtime_metrics_mean"].get(key, 0.0)) for item in gathered]
        )

    return {
        "method": method,
        "world_size": ctx.world_size,
        "per_rank_mean_step_time_s": rank_means,
        "step_time_s": _safe_summary(rank_means),
        "global_samples_per_s": global_samples_per_s,
        "runtime_metrics_mean": runtime_metric_mean,
        "max_rank_lora_delta": _per_rank_max_lora_delta([item["lora_weights"] for item in gathered]),
        "rank0_lora_weights": gathered[0]["lora_weights"],
    }


def _compute_pair_parity(sync_state: dict[str, torch.Tensor], async_state: dict[str, torch.Tensor]) -> dict[str, float]:
    rel_errors: list[float] = []
    abs_errors: list[float] = []
    for key, sync_tensor in sync_state.items():
        async_tensor = async_state[key]
        delta = (sync_tensor - async_tensor).norm()
        ref = sync_tensor.norm().clamp_min(1e-12)
        rel_errors.append(float((delta / ref).item()))
        abs_errors.append(float(delta.item()))
    return {
        "max_relative_delta": float(max(rel_errors) if rel_errors else 0.0),
        "mean_relative_delta": _safe_mean(rel_errors),
        "max_absolute_delta": float(max(abs_errors) if abs_errors else 0.0),
        "mean_absolute_delta": _safe_mean(abs_errors),
    }


def _compute_pair_throughput(sync_report: dict[str, Any], async_report: dict[str, Any]) -> dict[str, float]:
    sync_samples_per_s = float(sync_report["global_samples_per_s"])
    async_samples_per_s = float(async_report["global_samples_per_s"])
    sync_step_time = float(sync_report["step_time_s"]["mean"])
    async_step_time = float(async_report["step_time_s"]["mean"])
    return {
        "sync_global_samples_per_s": sync_samples_per_s,
        "async_global_samples_per_s": async_samples_per_s,
        "async_vs_sync_speedup": float(async_samples_per_s / sync_samples_per_s) if sync_samples_per_s > 0.0 else 0.0,
        "sync_mean_step_time_s": sync_step_time,
        "async_mean_step_time_s": async_step_time,
        "async_vs_sync_step_time_ratio": float(async_step_time / sync_step_time) if sync_step_time > 0.0 else 0.0,
    }


def _evaluate_pair_report(
    *,
    sync_method: str,
    async_method: str,
    method_reports: dict[str, dict[str, Any]],
    rel_threshold: float,
    abs_threshold: float,
) -> dict[str, Any]:
    sync_report = method_reports[sync_method]
    async_report = method_reports[async_method]
    parity = _compute_pair_parity(
        sync_report["rank0_lora_weights"],
        async_report["rank0_lora_weights"],
    )
    throughput = _compute_pair_throughput(sync_report, async_report)
    passed = parity["max_relative_delta"] <= rel_threshold and parity["max_absolute_delta"] <= abs_threshold
    return {
        "sync_method": sync_method,
        "async_method": async_method,
        **parity,
        **throughput,
        "parity_rel_threshold": float(rel_threshold),
        "parity_abs_threshold": float(abs_threshold),
        "pass": bool(passed),
        "throughput_report_only": True,
    }


def _evaluate_parity_pairs(
    *,
    method_reports: dict[str, dict[str, Any]],
    parity_pairs: list[tuple[str, str]],
    rel_threshold: float,
    abs_threshold: float,
) -> tuple[dict[str, dict[str, Any]], list[str], list[str]]:
    parity_report: dict[str, dict[str, Any]] = {}
    parity_failed_pairs: list[str] = []
    parity_skipped_pairs: list[str] = []
    for sync_method, async_method in parity_pairs:
        pair_name = f"{sync_method}:{async_method}"
        if sync_method not in method_reports or async_method not in method_reports:
            parity_skipped_pairs.append(pair_name)
            continue
        pair_report = _evaluate_pair_report(
            sync_method=sync_method,
            async_method=async_method,
            method_reports=method_reports,
            rel_threshold=rel_threshold,
            abs_threshold=abs_threshold,
        )
        parity_report[pair_name] = pair_report
        if not pair_report["pass"]:
            parity_failed_pairs.append(pair_name)
    return parity_report, parity_failed_pairs, parity_skipped_pairs


def _compute_benchmark_status(parity_failed_pairs: list[str]) -> str:
    return "failed_parity" if parity_failed_pairs else "ok"


def _default_markdown_output_file(output_file: Path) -> Path:
    return output_file.parent / "report.md"


def _build_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Async DDP Benchmark Report",
        "",
        "## Run Metadata",
        "",
        f"- Status: `{report.get('status', 'unknown')}`",
        f"- Command: `{report['command']}`",
        f"- World Size: `{report['world_size']}`",
        f"- Device: `{report['device']}`",
        f"- Distributed: `{report['is_distributed']}`",
        f"- Seed: `{report['seed']}`",
        "",
        "## Method Results",
        "",
        "| Method | Mean Step (s) | Global Samples/s | Max Rank LoRA Delta |",
        "|---|---:|---:|---:|",
    ]
    methods = report.get("methods", {})
    for method, method_report in methods.items():
        lines.append(
            "| "
            f"{method} | "
            f"{float(method_report['step_time_s']['mean']):.6f} | "
            f"{float(method_report['global_samples_per_s']):.2f} | "
            f"{float(method_report['max_rank_lora_delta']):.3e} |"
        )

    lines.extend(
        [
            "",
            "## Parity Results",
            "",
            "Throughput fields are informational only and do not affect pass/fail.",
            "",
            "| Pair | Pass | Max Rel Delta | Max Abs Delta | Async/Sync Speedup |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for pair_name, pair_report in report.get("parity", {}).items():
        lines.append(
            "| "
            f"{pair_name} | "
            f"{pair_report['pass']} | "
            f"{float(pair_report['max_relative_delta']):.3e} | "
            f"{float(pair_report['max_absolute_delta']):.3e} | "
            f"{float(pair_report['async_vs_sync_speedup']):.3f}x |"
        )

    parity_failed_pairs = report.get("parity_failed_pairs", [])
    parity_skipped_pairs = report.get("parity_skipped_pairs", [])
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"- Status: `{report.get('status', 'unknown')}`",
            f"- Failed Pairs: `{', '.join(parity_failed_pairs) if parity_failed_pairs else 'none'}`",
            f"- Skipped Pairs: `{', '.join(parity_skipped_pairs) if parity_skipped_pairs else 'none'}`",
            (
                "- Thresholds: "
                f"`rel<={report['config']['parity_rel_threshold']}` and "
                f"`abs<={report['config']['parity_abs_threshold']}`"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _write_markdown_report(markdown_output_file: Path, report: dict[str, Any]) -> None:
    markdown_output_file.parent.mkdir(parents=True, exist_ok=True)
    markdown_output_file.write_text(_build_markdown_report(report), encoding="utf-8")


def main() -> int:
    args = parse_args()
    methods = _parse_methods(args.methods)
    parity_pairs = _parse_pairs(args.parity_pairs)
    parity_rel_threshold = float(args.parity_rel_threshold)
    parity_abs_threshold = float(args.parity_abs_threshold)

    ctx = _init_dist(args)
    exit_code = 0
    report: dict[str, Any] = {}

    try:
        batches = _build_batches(args, rank=ctx.rank)
        method_reports: dict[str, Any] = {}

        for method in methods:
            if ctx.rank == 0:
                print(f"[benchmark_async_ddp] running method={method} ...", flush=True)
            method_report = _run_method(method, args, ctx, batches)
            if ctx.rank == 0:
                method_reports[method] = method_report

        if ctx.rank == 0:
            parity_report, parity_failed_pairs, parity_skipped_pairs = _evaluate_parity_pairs(
                method_reports=method_reports,
                parity_pairs=parity_pairs,
                rel_threshold=parity_rel_threshold,
                abs_threshold=parity_abs_threshold,
            )
            status = _compute_benchmark_status(parity_failed_pairs)
            markdown_output_file = (
                args.markdown_output_file
                if args.markdown_output_file is not None
                else _default_markdown_output_file(args.output_file)
            )

            for method_report in method_reports.values():
                method_report.pop("rank0_lora_weights", None)

            report = {
                "benchmark": "async_ddp",
                "status": status,
                "command": " ".join(shlex.quote(arg) for arg in sys.argv),
                "world_size": int(ctx.world_size),
                "device": str(ctx.device),
                "is_distributed": bool(ctx.is_distributed),
                "seed": int(args.seed),
                "config": {
                    "warmup_steps": int(args.warmup_steps),
                    "measured_steps": int(args.measured_steps),
                    "batch_size": int(args.batch_size),
                    "in_features": int(args.in_features),
                    "hidden_features": int(args.hidden_features),
                    "out_features": int(args.out_features),
                    "depth": int(args.depth),
                    "rank": int(args.rank),
                    "lr": float(args.lr),
                    "momentum": float(args.momentum),
                    "prox_reg": float(args.prox_reg),
                    "min_metric_prox_reg": float(args.min_metric_prox_reg),
                    "min_update_prox_reg": float(args.min_update_prox_reg),
                    "lookahead_iters": int(args.lookahead_iters),
                    "same_data_across_ranks": bool(args.same_data_across_ranks) and not bool(args.different_data_across_ranks),
                    "async_no_lora_autograd_grads": bool(args.async_no_lora_autograd_grads)
                    and not bool(args.async_with_lora_autograd_grads),
                    "parity_rel_threshold": parity_rel_threshold,
                    "parity_abs_threshold": parity_abs_threshold,
                    "throughput_report_only": True,
                },
                "methods": method_reports,
                "parity": parity_report,
                "parity_failed_pairs": parity_failed_pairs,
                "parity_skipped_pairs": parity_skipped_pairs,
            }

            args.output_file.parent.mkdir(parents=True, exist_ok=True)
            args.output_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
            _write_markdown_report(markdown_output_file, report)

            print(
                "[benchmark_async_ddp] done | "
                f"world_size={ctx.world_size} | device={ctx.device} | report={args.output_file} | "
                f"markdown={markdown_output_file}",
                flush=True,
            )
            for method, method_report in method_reports.items():
                print(
                    f"  - {method}: mean_step={method_report['step_time_s']['mean']:.6f}s, "
                    f"global_samples_per_s={method_report['global_samples_per_s']:.2f}, "
                    f"max_rank_lora_delta={method_report['max_rank_lora_delta']:.3e}",
                    flush=True,
                )
            for pair_name, pair_report in parity_report.items():
                print(
                    f"  - parity {pair_name}: pass={pair_report['pass']} "
                    f"max_rel={pair_report['max_relative_delta']:.3e}, "
                    f"max_abs={pair_report['max_absolute_delta']:.3e}, "
                    f"speedup={pair_report['async_vs_sync_speedup']:.3f}x (report-only)",
                    flush=True,
                )
            if parity_failed_pairs:
                print(f"[benchmark_async_ddp] parity threshold failures: {', '.join(parity_failed_pairs)}", flush=True)
                exit_code = 1

    finally:
        _finalize_dist(ctx)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
