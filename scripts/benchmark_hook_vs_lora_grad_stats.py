#!/usr/bin/env python3

import argparse
import json
import shlex
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for candidate in (REPO_ROOT, SRC_ROOT):
    candidate_str = str(candidate)
    if candidate_str not in sys.path:
        sys.path.insert(0, candidate_str)

from src.models import LoRALinear
from src.psilora.lora_access import get_lora_weights, iter_lora_modules


@dataclass(frozen=True)
class BenchmarkConfig:
    seed: int
    warmup_steps: int
    measured_steps: int
    batch_size: int
    in_features: int
    hidden_features: int
    out_features: int
    depth: int
    rank: int
    device: str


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


class HookFactorCollector:
    def __init__(self, model: nn.Module):
        self.inputs: dict[str, torch.Tensor] = {}
        self.grad_outputs: dict[str, torch.Tensor] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        for name, module in iter_lora_modules(model):
            self._handles.append(module.register_forward_pre_hook(self._save_input(name)))
            self._handles.append(module.register_full_backward_hook(self._save_grad_output(name)))

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _save_input(self, name: str):
        def hook(module, inputs):
            del module
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
            if not x.is_contiguous():
                x = x.contiguous()
            self.inputs[name] = x

        return hook

    def _save_grad_output(self, name: str):
        def hook(module, grad_input, grad_output):
            del module, grad_input
            g = grad_output[0].detach().reshape(-1, grad_output[0].shape[-1])
            if not g.is_contiguous():
                g = g.contiguous()
            self.grad_outputs[name] = g

        return hook

    def consume_stat_norm_sq(self) -> float:
        total = 0.0
        for name, input_tensor in self.inputs.items():
            grad_output = self.grad_outputs.get(name)
            if grad_output is None:
                continue
            grad_weight = grad_output.to(dtype=torch.float32).T @ input_tensor.to(dtype=torch.float32)
            total += float(grad_weight.square().sum().item())
        self.inputs.clear()
        self.grad_outputs.clear()
        return total


def _sync_if_needed(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "mean": float(statistics.fmean(values)),
        "median": float(statistics.median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _build_batches(cfg: BenchmarkConfig, *, total_steps: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    batches = []
    for _ in range(total_steps):
        inputs = torch.randn(cfg.batch_size, cfg.in_features, generator=gen)
        targets = torch.randn(cfg.batch_size, cfg.out_features, generator=gen)
        batches.append((inputs, targets))
    return batches


def _run_hook_mode(cfg: BenchmarkConfig, batches: list[tuple[torch.Tensor, torch.Tensor]]) -> dict:
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    model = ToyLoRAStack(
        in_features=cfg.in_features,
        hidden_features=cfg.hidden_features,
        out_features=cfg.out_features,
        depth=cfg.depth,
        rank=cfg.rank,
    ).to(device)
    model.train()
    collector = HookFactorCollector(model)

    total_steps = cfg.warmup_steps + cfg.measured_steps
    backward_samples: list[float] = []
    stats_samples: list[float] = []
    step_samples: list[float] = []

    try:
        for step_idx in range(total_steps):
            for _, module in iter_lora_modules(model):
                weight_in, weight_out = get_lora_weights(module)
                weight_in.grad = None
                weight_out.grad = None

            input_cpu, target_cpu = batches[step_idx]
            inputs = input_cpu.to(device)
            targets = target_cpu.to(device)

            _sync_if_needed(device)
            step_start = time.perf_counter()
            outputs = model(inputs)
            loss = F.mse_loss(outputs, targets, reduction="mean")

            _sync_if_needed(device)
            backward_start = time.perf_counter()
            loss.backward()
            _sync_if_needed(device)
            backward_dt = time.perf_counter() - backward_start

            stats_start = time.perf_counter()
            _ = collector.consume_stat_norm_sq()
            _sync_if_needed(device)
            stats_dt = time.perf_counter() - stats_start
            step_dt = time.perf_counter() - step_start

            if step_idx >= cfg.warmup_steps:
                backward_samples.append(float(backward_dt))
                stats_samples.append(float(stats_dt))
                step_samples.append(float(step_dt))
    finally:
        collector.close()

    return {
        "mode": "hook_factors",
        "backward_time_s": _summary(backward_samples),
        "stats_time_s": _summary(stats_samples),
        "step_time_s": _summary(step_samples),
    }


def _run_lora_grad_mode(cfg: BenchmarkConfig, batches: list[tuple[torch.Tensor, torch.Tensor]]) -> dict:
    device = torch.device(cfg.device)
    torch.manual_seed(cfg.seed)
    model = ToyLoRAStack(
        in_features=cfg.in_features,
        hidden_features=cfg.hidden_features,
        out_features=cfg.out_features,
        depth=cfg.depth,
        rank=cfg.rank,
    ).to(device)
    model.train()

    total_steps = cfg.warmup_steps + cfg.measured_steps
    backward_samples: list[float] = []
    stats_samples: list[float] = []
    step_samples: list[float] = []

    for step_idx in range(total_steps):
        model.zero_grad(set_to_none=True)
        input_cpu, target_cpu = batches[step_idx]
        inputs = input_cpu.to(device)
        targets = target_cpu.to(device)

        _sync_if_needed(device)
        step_start = time.perf_counter()
        outputs = model(inputs)
        loss = F.mse_loss(outputs, targets, reduction="mean")

        _sync_if_needed(device)
        backward_start = time.perf_counter()
        loss.backward()
        _sync_if_needed(device)
        backward_dt = time.perf_counter() - backward_start

        stats_start = time.perf_counter()
        grad_norm_sq = 0.0
        for _, module in iter_lora_modules(model):
            weight_in, weight_out = get_lora_weights(module)
            if weight_in.grad is not None:
                grad_norm_sq += float(weight_in.grad.to(dtype=torch.float32).square().sum().item())
            if weight_out.grad is not None:
                grad_norm_sq += float(weight_out.grad.to(dtype=torch.float32).square().sum().item())
        _ = grad_norm_sq
        _sync_if_needed(device)
        stats_dt = time.perf_counter() - stats_start
        step_dt = time.perf_counter() - step_start

        if step_idx >= cfg.warmup_steps:
            backward_samples.append(float(backward_dt))
            stats_samples.append(float(stats_dt))
            step_samples.append(float(step_dt))

    return {
        "mode": "lora_grad_stats",
        "backward_time_s": _summary(backward_samples),
        "stats_time_s": _summary(stats_samples),
        "step_time_s": _summary(step_samples),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure hook registration/capture overhead against direct LoRA-gradient statistics collection."
        )
    )
    parser.add_argument("--output-file", type=Path, default=REPO_ROOT / "output" / "hook_vs_grad_stats" / "report.json")
    parser.add_argument(
        "--markdown-output-file",
        type=Path,
        default=None,
        help="Optional markdown summary path. Defaults to sibling `report.md` next to --output-file.",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--measured-steps", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--in-features", type=int, default=512)
    parser.add_argument("--hidden-features", type=int, default=512)
    parser.add_argument("--out-features", type=int, default=512)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def _default_markdown_output_file(output_file: Path) -> Path:
    return output_file.with_name("report.md")


def _build_markdown_report(report: dict[str, Any]) -> str:
    hook_mode = report["modes"]["hook_factors"]
    grad_mode = report["modes"]["lora_grad_stats"]
    deltas = report["deltas"]

    lines: list[str] = []
    lines.append("# Hook vs LoRA Grad Stats Benchmark")
    lines.append("")
    lines.append("## Run Metadata")
    lines.append("")
    lines.append(f"- Status: `{report.get('status', 'ok')}`")
    lines.append(f"- Command: `{report['command']}`")
    lines.append(f"- Seed: `{report['seed']}`")
    lines.append(f"- Device: `{report['config']['device']}`")
    lines.append(
        "- Shape: "
        f"`batch={report['config']['batch_size']}`, "
        f"`in={report['config']['in_features']}`, "
        f"`hidden={report['config']['hidden_features']}`, "
        f"`out={report['config']['out_features']}`, "
        f"`depth={report['config']['depth']}`, "
        f"`rank={report['config']['rank']}`"
    )
    lines.append(
        f"- Warmup/Measured Steps: `{report['config']['warmup_steps']}` / `{report['config']['measured_steps']}`"
    )
    lines.append("")
    lines.append("## Mode Results")
    lines.append("")
    lines.append("| Mode | Backward Mean (s) | Stats Mean (s) | Step Mean (s) |")
    lines.append("|---|---:|---:|---:|")
    lines.append(
        "| hook_factors | "
        f"{hook_mode['backward_time_s']['mean']:.6f} | "
        f"{hook_mode['stats_time_s']['mean']:.6f} | "
        f"{hook_mode['step_time_s']['mean']:.6f} |"
    )
    lines.append(
        "| lora_grad_stats | "
        f"{grad_mode['backward_time_s']['mean']:.6f} | "
        f"{grad_mode['stats_time_s']['mean']:.6f} | "
        f"{grad_mode['step_time_s']['mean']:.6f} |"
    )
    lines.append("")
    lines.append("## Overheads")
    lines.append("")
    lines.append(
        f"- Backward overhead (hook vs grad): `{deltas['backward_time_overhead_pct_hook_vs_grad']:.2f}%`"
    )
    lines.append(
        f"- Step overhead (hook vs grad): `{deltas['step_time_overhead_pct_hook_vs_grad']:.2f}%`"
    )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("`--device cuda` requested, but CUDA is not available.")

    cfg = BenchmarkConfig(
        seed=int(args.seed),
        warmup_steps=max(0, int(args.warmup_steps)),
        measured_steps=max(1, int(args.measured_steps)),
        batch_size=max(1, int(args.batch_size)),
        in_features=max(1, int(args.in_features)),
        hidden_features=max(1, int(args.hidden_features)),
        out_features=max(1, int(args.out_features)),
        depth=max(2, int(args.depth)),
        rank=max(1, int(args.rank)),
        device=device,
    )

    total_steps = cfg.warmup_steps + cfg.measured_steps
    batches = _build_batches(cfg, total_steps=total_steps)

    hook_report = _run_hook_mode(cfg, batches)
    grad_report = _run_lora_grad_mode(cfg, batches)

    hook_backward_mean = hook_report["backward_time_s"]["mean"]
    grad_backward_mean = grad_report["backward_time_s"]["mean"]
    hook_step_mean = hook_report["step_time_s"]["mean"]
    grad_step_mean = grad_report["step_time_s"]["mean"]

    def _pct_delta(num: float, den: float) -> float:
        if den == 0.0:
            return 0.0
        return float((num - den) / den * 100.0)

    report = {
        "benchmark": "hook_vs_lora_grad_stats",
        "status": "ok",
        "seed": cfg.seed,
        "config": {
            "warmup_steps": cfg.warmup_steps,
            "measured_steps": cfg.measured_steps,
            "batch_size": cfg.batch_size,
            "in_features": cfg.in_features,
            "hidden_features": cfg.hidden_features,
            "out_features": cfg.out_features,
            "depth": cfg.depth,
            "rank": cfg.rank,
            "device": cfg.device,
        },
        "command": " ".join(shlex.quote(arg) for arg in sys.argv),
        "modes": {
            "hook_factors": hook_report,
            "lora_grad_stats": grad_report,
        },
        "deltas": {
            "backward_time_overhead_pct_hook_vs_grad": _pct_delta(hook_backward_mean, grad_backward_mean),
            "step_time_overhead_pct_hook_vs_grad": _pct_delta(hook_step_mean, grad_step_mean),
        },
    }

    markdown_output_file = (
        args.markdown_output_file
        if args.markdown_output_file is not None
        else _default_markdown_output_file(args.output_file)
    )
    report["artifacts"] = {
        "json": str(args.output_file),
        "markdown": str(markdown_output_file),
    }
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    markdown_output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown_output_file.write_text(_build_markdown_report(report), encoding="utf-8")

    print(
        "Hook-vs-grad stats benchmark complete | "
        f"device={cfg.device} | "
        f"hook_step_mean={hook_step_mean:.6f}s | "
        f"grad_step_mean={grad_step_mean:.6f}s | "
        f"step_overhead={report['deltas']['step_time_overhead_pct_hook_vs_grad']:.2f}% | "
        f"report={args.output_file} | "
        f"markdown={markdown_output_file}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
