#!/usr/bin/env python3
"""Compare gathered and contracted steady-state metric refresh under torchrun.

Run on idle GPUs with NCCL for hardware performance evidence; Gloo provides a
CPU distributed smoke/performance check only. Initialization and eigenseeding,
unchanged diagonal updates, and model forward/backward are deliberately excluded.
Each sample resets identical nonzero old state, outside the measured interval.
"""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import shlex
import statistics
import sys
import time

import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.models import LoRALinear
from src.psilora.optimizers import ScaledPSILoraOptimizer
from src.psilora.utils import low_rank_sum


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("nccl", "gloo"), default="nccl")
    parser.add_argument("--dimensions", type=int, nargs="+", default=[1536, 256])
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--row-stride", type=int, default=0, help="extra rows per distributed rank")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--sweeps", type=int, default=1)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--stat-weight", type=float, default=0.05)
    parser.add_argument("--prox-reg", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "output" / "metric_contractions" / "report.json")
    args = parser.parse_args()
    if min(*args.dimensions, args.rows, args.rank, args.steps, args.trials, args.cpu_threads) <= 0:
        parser.error("dimensions, rows, rank, steps, trials and cpu-threads must be positive")
    if min(args.sweeps, args.warmup, args.row_stride, args.stat_weight, args.prox_reg) < 0:
        parser.error("sweeps, warmup, row-stride, stat-weight and prox-reg must be nonnegative")
    return args


def gathered_reference(optimizer, pstate, local, args):
    current = local.mul((args.stat_weight / local.shape[0]) ** 0.5)
    current = current.mul(dist.get_world_size() ** -0.5)
    current = optimizer._all_gather_padded_metric_rows(current)
    # Include the original reference's initialized-state host check.
    if current.numel() > 0 and not bool(torch.count_nonzero(pstate["metric_A"])):
        raise RuntimeError("this benchmark requires nonzero steady-state metric factors")
    next_A, next_B = low_rank_sum(
        [(pstate["metric_A"], pstate["metric_B"]), (current, current.T)],
        [args.beta2, 1.0], num_iters=max(1, args.sweeps), prox_reg=args.prox_reg,
        output_dtype=torch.float32,
    )
    optimizer._copy_lowrank_metric_factor_(pstate, 0.5 * (next_A + next_B.T))


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def summary_ms(values):
    return {
        "median": statistics.median(values) * 1000,
        "mean": statistics.fmean(values) * 1000,
        "min": min(values) * 1000,
        "max": max(values) * 1000,
    }


def benchmark_dimension(args, device, process_rank, world_size, dimension):
    generator = torch.Generator(device=device).manual_seed(args.seed)
    original = torch.randn(args.rank, dimension, device=device, generator=generator) * 0.1
    generator.manual_seed(args.seed + process_rank + 1)
    local_rows = args.rows + process_rank * args.row_stride
    local = torch.randn(local_rows, dimension, device=device, generator=generator)
    model = LoRALinear(4, 3, rank=2, bias=False).to(device)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(), model_context=model, metric_type="lowrank",
        lookahead_iters=args.sweeps, metric_prox_reg=args.prox_reg,
        min_metric_prox_reg=args.prox_reg, prox_reg=args.prox_reg,
        scale_prox_reg_with_lr=False,
    )
    group = optimizer.param_groups[0]
    # With default constant-prox semantics this must match the explicit reference.
    resolved = max(optimizer._resolve_group_prox_reg(group, "metric_prox_reg"), group["min_metric_prox_reg"])
    if resolved != args.prox_reg:
        raise RuntimeError(f"ridge mismatch: {resolved} != {args.prox_reg}")
    state = {"metric_A": original.clone(), "metric_B": original.T.contiguous().clone()}

    def restore():
        state["metric_A"].copy_(original)
        state["metric_B"].copy_(original.T)

    def contracted():
        optimizer._update_lowrank_metric_factor_lorsum(
            pstate=state, local_factor=local, beta2=args.beta2,
            stat_coefficient=args.stat_weight / local_rows, group=group,
        )

    operations = {"gathered": lambda: gathered_reference(optimizer, state, local, args), "contracted": contracted}
    results = {}
    for name, operation in operations.items():
        restore()
        operation()
        results[name] = state["metric_A"].clone()
    max_abs = float((results["contracted"] - results["gathered"]).abs().max())
    relative_norm = float((results["contracted"] - results["gathered"]).norm() / results["gathered"].norm())
    torch.testing.assert_close(results["contracted"], results["gathered"], rtol=1e-4, atol=1e-5)
    del results

    timings = {name: [] for name in operations}
    peaks = {name: [] for name in operations}
    for trial in range(args.trials):
        order = list(operations) if trial % 2 == 0 else list(reversed(operations))
        for name in order:
            operation = operations[name]
            for _ in range(args.warmup):
                restore()
                operation()
            synchronize(device)
            dist.barrier()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                base_allocated = torch.cuda.memory_allocated(device)
            for _ in range(args.steps):
                restore()
                synchronize(device)
                start = time.perf_counter()
                operation()
                synchronize(device)
                timings[name].append(time.perf_counter() - start)
            if device.type == "cuda":
                peaks[name].append(torch.cuda.max_memory_allocated(device) - base_allocated)
            dist.barrier()

    # Compare the slowest rank for every sample, after all timed operations.
    report = {}
    for name, values in timings.items():
        slowest = torch.tensor(values, device=device, dtype=torch.float64)
        dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
        report[name] = {"slowest_rank_wall_ms": summary_ms(slowest.cpu().tolist())}
        if peaks[name]:
            peak = torch.tensor(max(peaks[name]), device=device, dtype=torch.int64)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            report[name]["peak_extra_allocated_bytes"] = int(peak.item())
    report["median_refresh_speedup"] = (
        report["gathered"]["slowest_rank_wall_ms"]["median"] / report["contracted"]["slowest_rank_wall_ms"]["median"]
    )
    errors = torch.tensor([max_abs, relative_norm], device=device, dtype=torch.float64)
    dist.all_reduce(errors, op=dist.ReduceOp.MAX)
    report["max_factor_abs_difference"], report["max_factor_relative_norm_difference"] = errors.cpu().tolist()
    report["dimension"] = dimension
    report["gathered"] |= {
        "all_gathers_per_refresh": 2, "all_reduces_per_refresh": 0,
        "max_local_factor_payload_bytes": (args.rows + (world_size - 1) * args.row_stride) * dimension * 4,
        "concatenated_factor_bytes": sum(args.rows + rank * args.row_stride for rank in range(world_size)) * dimension * 4,
    }
    report["contracted"] |= {
        "all_gathers_per_refresh": 0, "all_reduces_per_refresh": 1 + 2 * max(1, args.sweeps),
        "contraction_payload_bytes_per_turn": args.rank * dimension * 4,
        "seed_flag_payload_bytes": 4,
    }
    return report


def main():
    args = parse_args()
    torch.set_num_threads(args.cpu_threads)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.backend == "nccl":
        if not torch.cuda.is_available():
            raise RuntimeError("NCCL benchmark requires CUDA")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    dist.init_process_group(args.backend, timeout=timedelta(seconds=180))
    try:
        process_rank, world_size = dist.get_rank(), dist.get_world_size()
        if world_size < 2:
            raise RuntimeError("launch with torchrun and at least two processes")
        reports = [benchmark_dimension(args, device, process_rank, world_size, dimension) for dimension in args.dimensions]
        if process_rank == 0:
            config = vars(args).copy()
            config["output"] = str(args.output)
            report = {
                "config": config, "world_size": world_size, "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "worker_command": shlex.join([sys.executable, *sys.argv]),
                "scope": "steady-state refresh only; excludes initial eigenseed, diagonal update and model training",
                "payload_note": "logical tensor payload and local storage, not NCCL/Gloo wire traffic",
                "results": reports,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"output": str(args.output), "results": reports}, indent=2))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()