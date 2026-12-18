#!/usr/bin/env python3

import argparse
import json
import os
import shlex
import statistics
import sys
import time
from pathlib import Path
from typing import Callable

import torch
import torch.distributed as dist


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure F-PSILoRA's fragmented collective, clipping, and redundant "
            "LoRA-gradient communication costs with Qwen2.5-1.5B tensor geometry."
        )
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=REPO_ROOT / "output" / "f_psilora_ddp_costs" / "report.json",
    )
    parser.add_argument("--expected-world-size", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--measured-steps", type=int, default=200)
    parser.add_argument("--clip-warmup-steps", type=int, default=2)
    parser.add_argument("--clip-measured-steps", type=int, default=10)
    parser.add_argument("--layers", type=int, default=28)
    parser.add_argument("--hidden-size", type=int, default=1536)
    parser.add_argument("--q-out-features", type=int, default=1536)
    parser.add_argument("--v-out-features", type=int, default=256)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--factor-rows", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--skip-clipping", action="store_true")
    args = parser.parse_args(argv)

    for name in (
        "expected_world_size",
        "measured_steps",
        "layers",
        "hidden_size",
        "q_out_features",
        "v_out_features",
        "rank",
        "factor_rows",
    ):
        if int(getattr(args, name)) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("warmup_steps", "clip_warmup_steps", "clip_measured_steps"):
        if int(getattr(args, name)) < 0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    return args


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, int(0.95 * len(ordered)))
    return {
        "mean": float(statistics.fmean(values)),
        "median": float(statistics.median(values)),
        "p95": float(ordered[p95_index]),
        "min": float(ordered[0]),
        "max": float(ordered[-1]),
    }


def _collective_shapes(args: argparse.Namespace) -> dict[str, list[int]]:
    metric_shapes: list[int] = []
    projection_shapes: list[int] = []
    for _ in range(int(args.layers)):
        for out_features in (int(args.q_out_features), int(args.v_out_features)):
            metric_shapes.extend((int(args.hidden_size), out_features))
            projection_shapes.extend(
                (int(args.rank) * int(args.hidden_size), out_features * int(args.rank))
            )
    return {"metric": metric_shapes, "projection": projection_shapes}


def _build_collective_tensors(
    shapes: dict[str, list[int]],
    *,
    device: torch.device,
    seed: int,
) -> dict[str, list[torch.Tensor]]:
    generator = torch.Generator(device=device).manual_seed(seed)
    return {
        phase: [torch.randn(elements, device=device, dtype=torch.float32, generator=generator) for elements in sizes]
        for phase, sizes in shapes.items()
    }


def _mean_all_reduce_(tensor: torch.Tensor, world_size: int) -> None:
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor.div_(float(world_size))


def _fragmented_reduce_(phase_tensors: dict[str, list[torch.Tensor]], world_size: int) -> None:
    for phase in ("metric", "projection"):
        for tensor in phase_tensors[phase]:
            _mean_all_reduce_(tensor, world_size)


def _flat_phase_reduce_(phase_tensors: dict[str, list[torch.Tensor]], world_size: int) -> None:
    for phase in ("metric", "projection"):
        tensors = phase_tensors[phase]
        flat = torch.cat(tensors)
        _mean_all_reduce_(flat, world_size)
        offset = 0
        for tensor in tensors:
            next_offset = offset + tensor.numel()
            tensor.copy_(flat[offset:next_offset])
            offset = next_offset


def _flat_step_reduce_(phase_tensors: dict[str, list[torch.Tensor]], world_size: int) -> None:
    tensors = [*phase_tensors["metric"], *phase_tensors["projection"]]
    flat = torch.cat(tensors)
    _mean_all_reduce_(flat, world_size)
    offset = 0
    for tensor in tensors:
        next_offset = offset + tensor.numel()
        tensor.copy_(flat[offset:next_offset])
        offset = next_offset


def _time_cuda_operation(
    operation: Callable[[], None],
    *,
    warmup_steps: int,
    measured_steps: int,
    device: torch.device,
) -> list[float]:
    for _ in range(warmup_steps):
        operation()
    torch.cuda.synchronize(device)
    dist.barrier()

    timings: list[float] = []
    for _ in range(measured_steps):
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        operation()
        torch.cuda.synchronize(device)
        timings.append(float(time.perf_counter() - started))
    dist.barrier()
    return timings


def _benchmark_collective_layouts(
    args: argparse.Namespace,
    *,
    device: torch.device,
    rank: int,
    world_size: int,
) -> dict[str, dict[str, object]]:
    shapes = _collective_shapes(args)
    layouts: tuple[tuple[str, Callable[[dict[str, list[torch.Tensor]], int], None], int], ...] = (
        ("fragmented", _fragmented_reduce_, sum(len(values) for values in shapes.values())),
        ("flat_by_phase", _flat_phase_reduce_, len(shapes)),
        ("flat_whole_step", _flat_step_reduce_, 1),
    )
    reports: dict[str, dict[str, object]] = {}
    for layout_name, operation, collective_count in layouts:
        tensors = _build_collective_tensors(
            shapes,
            device=device,
            seed=int(args.seed) + rank,
        )
        timings = _time_cuda_operation(
            lambda: operation(tensors, world_size),
            warmup_steps=int(args.warmup_steps),
            measured_steps=int(args.measured_steps),
            device=device,
        )
        reports[layout_name] = {
            "collectives_per_step": collective_count,
            "timings_s": timings,
        }
        del tensors
        torch.cuda.empty_cache()
    return reports


def _clip_norm_item_per_module(
    input_factor: torch.Tensor,
    q_grad_output: torch.Tensor,
    v_grad_output: torch.Tensor,
    layers: int,
) -> float:
    total = 0.0
    for _ in range(layers):
        for grad_output in (q_grad_output, v_grad_output):
            grad_weight = grad_output.to(torch.float32).T @ input_factor.to(torch.float32)
            total += grad_weight.square().sum().item()
    return float(total)


def _clip_norm_single_item(
    input_factor: torch.Tensor,
    q_grad_output: torch.Tensor,
    v_grad_output: torch.Tensor,
    layers: int,
) -> float:
    module_norms: list[torch.Tensor] = []
    for _ in range(layers):
        for grad_output in (q_grad_output, v_grad_output):
            grad_weight = grad_output.to(torch.float32).T @ input_factor.to(torch.float32)
            module_norms.append(grad_weight.square().sum())
    host_norms = torch.stack(module_norms).cpu().tolist()
    return float(sum(host_norms))


def _benchmark_clipping(
    args: argparse.Namespace,
    *,
    device: torch.device,
    rank: int,
) -> dict[str, dict[str, object]]:
    generator = torch.Generator(device=device).manual_seed(int(args.seed) + rank)
    factor_shape = (int(args.factor_rows), int(args.hidden_size))
    input_factor = torch.randn(factor_shape, device=device, dtype=torch.bfloat16, generator=generator)
    q_grad_output = torch.randn(
        (int(args.factor_rows), int(args.q_out_features)),
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )
    v_grad_output = torch.randn(
        (int(args.factor_rows), int(args.v_out_features)),
        device=device,
        dtype=torch.bfloat16,
        generator=generator,
    )

    reports: dict[str, dict[str, object]] = {}
    for case_name, operation in (
        ("item_per_module", _clip_norm_item_per_module),
        ("single_item", _clip_norm_single_item),
    ):
        values: list[float] = []

        def run() -> None:
            values.append(operation(input_factor, q_grad_output, v_grad_output, int(args.layers)))

        timings = _time_cuda_operation(
            run,
            warmup_steps=int(args.clip_warmup_steps),
            measured_steps=int(args.clip_measured_steps),
            device=device,
        )
        reports[case_name] = {
            "host_syncs_per_step": int(args.layers) * 2 if case_name == "item_per_module" else 1,
            "timings_s": timings,
            "last_norm_square": values[-1],
        }
    return reports


def _benchmark_lora_gradient_bucket(
    args: argparse.Namespace,
    *,
    device: torch.device,
    rank: int,
    world_size: int,
) -> dict[str, object]:
    q_elements = int(args.rank) * (int(args.hidden_size) + int(args.q_out_features))
    v_elements = int(args.rank) * (int(args.hidden_size) + int(args.v_out_features))
    total_elements = int(args.layers) * (q_elements + v_elements)
    generator = torch.Generator(device=device).manual_seed(int(args.seed) + rank)
    bucket = torch.randn(total_elements, device=device, dtype=torch.bfloat16, generator=generator)
    timings = _time_cuda_operation(
        lambda: _mean_all_reduce_(bucket, world_size),
        warmup_steps=int(args.warmup_steps),
        measured_steps=int(args.measured_steps),
        device=device,
    )
    return {
        "elements": total_elements,
        "bytes": total_elements * bucket.element_size(),
        "collectives_per_step": 1,
        "timings_s": timings,
    }


def _gather_rank_reports(local_report: dict[str, object], world_size: int) -> list[dict[str, object]]:
    gathered: list[dict[str, object] | None] = [None] * world_size
    dist.all_gather_object(gathered, local_report)
    return [report for report in gathered if report is not None]


def _aggregate_case(rank_reports: list[dict[str, object]], section: str, case: str) -> dict[str, object]:
    rank_timings = [report[section][case]["timings_s"] for report in rank_reports]
    max_per_step = [max(values) for values in zip(*rank_timings)]
    reference = rank_reports[0][section][case]
    return {
        key: value for key, value in reference.items() if key not in {"timings_s", "last_norm_square"}
    } | {
        "max_rank_time_s": _summary(max_per_step),
        "rank_time_s": [_summary(values) for values in rank_timings],
    }


def _build_report(
    args: argparse.Namespace,
    *,
    rank_reports: list[dict[str, object]],
    world_size: int,
) -> dict[str, object]:
    collective_shapes = _collective_shapes(args)
    collectives = {
        case: _aggregate_case(rank_reports, "collectives", case)
        for case in ("fragmented", "flat_by_phase", "flat_whole_step")
    }
    fragmented_median = float(collectives["fragmented"]["max_rank_time_s"]["median"])
    for case in ("flat_by_phase", "flat_whole_step"):
        case_median = float(collectives[case]["max_rank_time_s"]["median"])
        collectives[case]["speedup_vs_fragmented"] = (
            fragmented_median / case_median if case_median > 0.0 else 0.0
        )

    clipping: dict[str, object] = {}
    if not args.skip_clipping:
        clipping = {
            case: _aggregate_case(rank_reports, "clipping", case)
            for case in ("item_per_module", "single_item")
        }
        per_module_median = float(clipping["item_per_module"]["max_rank_time_s"]["median"])
        single_item_median = float(clipping["single_item"]["max_rank_time_s"]["median"])
        clipping["single_item"]["speedup_vs_item_per_module"] = (
            per_module_median / single_item_median if single_item_median > 0.0 else 0.0
        )

    gradient_bucket = _aggregate_case(rank_reports, "gradient", "lora_bucket")
    return {
        "benchmark": "f_psilora_ddp_costs",
        "command": " ".join(shlex.quote(token) for token in sys.argv),
        "world_size": world_size,
        "config": {
            "layers": int(args.layers),
            "hidden_size": int(args.hidden_size),
            "q_out_features": int(args.q_out_features),
            "v_out_features": int(args.v_out_features),
            "rank": int(args.rank),
            "factor_rows": int(args.factor_rows),
            "warmup_steps": int(args.warmup_steps),
            "measured_steps": int(args.measured_steps),
            "clip_warmup_steps": int(args.clip_warmup_steps),
            "clip_measured_steps": int(args.clip_measured_steps),
            "seed": int(args.seed),
        },
        "geometry": {
            "adapted_modules": int(args.layers) * 2,
            "fragmented_collectives_per_step": sum(len(values) for values in collective_shapes.values()),
            "collective_payload_elements": sum(sum(values) for values in collective_shapes.values()),
            "collective_payload_bytes": 4 * sum(sum(values) for values in collective_shapes.values()),
        },
        "collectives": collectives,
        "clipping": clipping,
        "gradient": {"lora_bucket": gradient_bucket},
        "notes": [
            "Flat collective layouts include packing and unpacking costs.",
            "The LoRA bucket timing is an unoverlapped upper bound; DDP normally overlaps it with backward.",
            "Clipping reuses representative Q/V factors across layers to reproduce compute geometry without allocating every cached packet.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires CUDA.")
    if not dist.is_available() or not dist.is_nccl_available():
        raise RuntimeError("This benchmark requires torch.distributed with NCCL.")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    try:
        if world_size != int(args.expected_world_size):
            raise RuntimeError(
                f"Expected {args.expected_world_size} ranks, but torchrun created {world_size}."
            )

        local_report: dict[str, object] = {
            "collectives": _benchmark_collective_layouts(
                args,
                device=device,
                rank=rank,
                world_size=world_size,
            ),
            "gradient": {
                "lora_bucket": _benchmark_lora_gradient_bucket(
                    args,
                    device=device,
                    rank=rank,
                    world_size=world_size,
                )
            },
        }
        if not args.skip_clipping:
            local_report["clipping"] = _benchmark_clipping(args, device=device, rank=rank)

        rank_reports = _gather_rank_reports(local_report, world_size)
        if rank == 0:
            report = _build_report(args, rank_reports=rank_reports, world_size=world_size)
            args.output_file.parent.mkdir(parents=True, exist_ok=True)
            args.output_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(json.dumps({
                "output_file": str(args.output_file),
                "fragmented_median_s": report["collectives"]["fragmented"]["max_rank_time_s"]["median"],
                "flat_by_phase_speedup": report["collectives"]["flat_by_phase"]["speedup_vs_fragmented"],
                "clipping_median_s": (
                    report["clipping"]["item_per_module"]["max_rank_time_s"]["median"]
                    if report["clipping"] else None
                ),
                "lora_bucket_median_s": report["gradient"]["lora_bucket"]["max_rank_time_s"]["median"],
            }, indent=2))
    finally:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())