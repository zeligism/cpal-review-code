#!/usr/bin/env python3

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "output" / "qwen_f_psilora_ddp_diagnostics"
PROFILER_STEP_RE = re.compile(r"^ProfilerStep#")
GEMM_RE = re.compile(r"gemm|gemv|matmul|cublas|cutlass", re.IGNORECASE)
NCCL_RE = re.compile(r"nccl|allreduce|all_reduce|allgather|all_gather", re.IGNORECASE)
SOLVER_RE = re.compile(r"cholesky|potrf|trsm|triangular|solve", re.IGNORECASE)
REDUCTION_RE = re.compile(r"reduce|reduction|sum|norm", re.IGNORECASE)
COPY_RE = re.compile(r"memcpy|copy|cast|convert", re.IGNORECASE)
POINTWISE_RE = re.compile(r"elementwise|pointwise|vectorized|unary|binary", re.IGNORECASE)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize Kineto traces from Qwen F-PSILoRA diagnostics.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--output-file", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.rank < 0:
        parser.error("--rank must be non-negative")
    if args.top <= 0:
        parser.error("--top must be positive")
    if args.output_file is None:
        args.output_file = args.output_root / f"trace_summary.rank{args.rank}.json"
    return args


def _duration_us(event: dict[str, Any]) -> float:
    try:
        return float(event.get("dur", 0.0))
    except (TypeError, ValueError):
        return 0.0


def _is_complete_event(event: dict[str, Any]) -> bool:
    return event.get("ph") == "X" and _duration_us(event) > 0.0


def _is_cuda_kernel(event: dict[str, Any]) -> bool:
    category = str(event.get("cat", "")).lower()
    return category in {"kernel", "gpu_memcpy", "gpu_memset"} or "kernel" in category


def _is_cpu_operator(event: dict[str, Any]) -> bool:
    category = str(event.get("cat", "")).lower()
    name = str(event.get("name", ""))
    return category in {"cpu_op", "user_annotation"} or name.startswith("aten::")


def _aggregate_named(events: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    totals: dict[str, dict[str, float | int]] = defaultdict(lambda: {"count": 0, "total_us": 0.0})
    for event in events:
        name = str(event.get("name", "<unnamed>"))
        totals[name]["count"] = int(totals[name]["count"]) + 1
        totals[name]["total_us"] = float(totals[name]["total_us"]) + _duration_us(event)
    rows = [
        {"name": name, "count": int(values["count"]), "total_ms": float(values["total_us"]) / 1e3}
        for name, values in totals.items()
    ]
    rows.sort(key=lambda row: (-float(row["total_ms"]), str(row["name"])))
    return rows[:limit]


def _event_span_ms(events: list[dict[str, Any]]) -> float:
    if not events:
        return 0.0
    starts = [float(event.get("ts", 0.0)) for event in events]
    ends = [float(event.get("ts", 0.0)) + _duration_us(event) for event in events]
    return (max(ends) - min(starts)) / 1e3


def _kernel_category(name: str) -> str:
    if NCCL_RE.search(name):
        return "nccl"
    if GEMM_RE.search(name):
        return "gemm"
    if SOLVER_RE.search(name):
        return "solver"
    if REDUCTION_RE.search(name):
        return "reduction"
    if COPY_RE.search(name):
        return "copy_cast"
    if POINTWISE_RE.search(name):
        return "pointwise"
    return "other"


def _aggregate_kernel_categories(
    events: list[dict[str, Any]],
    *,
    profiler_step_count: int,
) -> dict[str, dict[str, float | int | None]]:
    totals: dict[str, dict[str, float | int]] = defaultdict(lambda: {"count": 0, "total_us": 0.0})
    for event in events:
        category = _kernel_category(str(event.get("name", "")))
        totals[category]["count"] = int(totals[category]["count"]) + 1
        totals[category]["total_us"] = float(totals[category]["total_us"]) + _duration_us(event)
    return {
        category: {
            "count": int(values["count"]),
            "total_ms": float(values["total_us"]) / 1e3,
            "total_ms_per_step": (
                float(values["total_us"]) / 1e3 / profiler_step_count
                if profiler_step_count
                else None
            ),
        }
        for category, values in sorted(totals.items())
    }


def summarize_trace(path: Path, *, top: int) -> dict[str, Any]:
    trace = json.loads(path.read_text(encoding="utf-8"))
    raw_events = trace.get("traceEvents", trace) if isinstance(trace, dict) else trace
    if not isinstance(raw_events, list):
        raise ValueError(f"Trace {path} does not contain a traceEvents list.")
    events = [event for event in raw_events if isinstance(event, dict) and _is_complete_event(event)]
    cuda_events = [event for event in events if _is_cuda_kernel(event)]
    cpu_events = [event for event in events if _is_cpu_operator(event)]
    nccl_events = [event for event in cuda_events if NCCL_RE.search(str(event.get("name", "")))]
    gemm_events = [event for event in cuda_events if GEMM_RE.search(str(event.get("name", "")))]
    profiler_steps = [event for event in events if PROFILER_STEP_RE.match(str(event.get("name", "")))]
    profiler_steps_by_name: dict[str, float] = {}
    for event in profiler_steps:
        name = str(event.get("name", ""))
        profiler_steps_by_name[name] = max(profiler_steps_by_name.get(name, 0.0), _duration_us(event))
    profiler_step_count = len(profiler_steps_by_name)
    summed_kernel_ms = sum(_duration_us(event) for event in cuda_events) / 1e3
    summed_nccl_ms = sum(_duration_us(event) for event in nccl_events) / 1e3
    summed_gemm_ms = sum(_duration_us(event) for event in gemm_events) / 1e3

    return {
        "trace_file": str(path),
        "trace_span_ms": _event_span_ms(events),
        "profiler_step_count": profiler_step_count,
        "profiler_step_annotation_count": len(profiler_steps),
        "profiler_step_total_ms": sum(profiler_steps_by_name.values()) / 1e3,
        "cuda": {
            "event_count": len(cuda_events),
            "summed_kernel_ms": summed_kernel_ms,
            "summed_kernel_ms_per_step": summed_kernel_ms / profiler_step_count if profiler_step_count else None,
            "nccl_event_count": len(nccl_events),
            "summed_nccl_ms": summed_nccl_ms,
            "summed_nccl_ms_per_step": summed_nccl_ms / profiler_step_count if profiler_step_count else None,
            "gemm_event_count": len(gemm_events),
            "summed_gemm_ms": summed_gemm_ms,
            "summed_gemm_ms_per_step": summed_gemm_ms / profiler_step_count if profiler_step_count else None,
            "kernel_categories": _aggregate_kernel_categories(
                cuda_events,
                profiler_step_count=profiler_step_count,
            ),
            "top_kernels": _aggregate_named(cuda_events, top),
            "top_nccl_kernels": _aggregate_named(nccl_events, top),
            "top_gemm_kernels": _aggregate_named(gemm_events, top),
        },
        "cpu": {
            "event_count": len(cpu_events),
            "summed_operator_ms": sum(_duration_us(event) for event in cpu_events) / 1e3,
            "top_operators": _aggregate_named(cpu_events, top),
        },
        "notes": [
            "Summed durations are work totals and may exceed wall time when streams or CPU threads overlap.",
            "NCCL kernel duration includes time waiting for peer ranks and is not pure communication cost.",
            "Concurrent load on any benchmark GPU can delay all DDP ranks and appear as long NCCL kernels on peer ranks.",
            "This summarizer is CPU-only and does not initialize CUDA or distributed processes.",
            "ProfilerStep annotations are deduplicated by step name before per-step averages are calculated.",
            "Compare identical ranks and trace-step counts across cases.",
        ],
    }


def discover_case_traces(output_root: Path, rank: int) -> dict[str, Path]:
    traces: dict[str, Path] = {}
    patterns = [f"*/trace/rank{rank}/*_trace.json"]
    if rank == 0:
        patterns.append("*/trace/*_trace.json")
    for pattern in patterns:
        for path in sorted(output_root.glob(pattern)):
            case_name = path.parents[2].name if path.parent.name.startswith("rank") else path.parents[1].name
            if case_name in traces:
                raise ValueError(f"Found multiple rank-{rank} traces for case {case_name}.")
            traces[case_name] = path
    return traces


def _case_delta(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    left_cuda = left["cuda"]
    right_cuda = right["cuda"]
    kernel_delta = float(left_cuda["summed_kernel_ms_per_step"]) - float(
        right_cuda["summed_kernel_ms_per_step"]
    )
    gemm_delta = float(left_cuda["summed_gemm_ms_per_step"]) - float(
        right_cuda["summed_gemm_ms_per_step"]
    )
    nccl_delta = float(left_cuda["summed_nccl_ms_per_step"]) - float(
        right_cuda["summed_nccl_ms_per_step"]
    )
    categories = sorted(
        set(left_cuda["kernel_categories"]) | set(right_cuda["kernel_categories"])
    )
    category_deltas = {
        category: (
            float(left_cuda["kernel_categories"].get(category, {}).get("total_ms_per_step") or 0.0)
            - float(right_cuda["kernel_categories"].get(category, {}).get("total_ms_per_step") or 0.0)
        )
        for category in categories
    }
    return {
        "cuda_kernel_ms_per_step": kernel_delta,
        "gemm_ms_per_step": gemm_delta,
        "nccl_ms_per_step": nccl_delta,
        "non_gemm_non_nccl_ms_per_step": kernel_delta - gemm_delta - nccl_delta,
        "kernel_category_ms_per_step": category_deltas,
    }


def _comparison(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    pairs = (
        ("rf0_reference_minus_no_clip", "f_psilora_rf0_reference", "f_psilora_rf0_no_clip"),
        ("rf0_no_clip_minus_lora", "f_psilora_rf0_no_clip", "lora_adamw_reference"),
        ("rf0_reference_minus_lora", "f_psilora_rf0_reference", "lora_adamw_reference"),
        (
            "rf0_eager_minus_compiled",
            "f_psilora_rf0_reference",
            "f_psilora_rf0_compiled_reference",
        ),
        (
            "rf0_compiled_minus_compiled_no_clip",
            "f_psilora_rf0_compiled_reference",
            "f_psilora_rf0_compiled_no_clip",
        ),
        (
            "rf0_compiled_no_clip_minus_lora",
            "f_psilora_rf0_compiled_no_clip",
            "lora_adamw_reference",
        ),
        ("rfr_minus_rf0", "f_psilora_rfr_reference", "f_psilora_rf0_reference"),
    )
    return {
        label: _case_delta(summaries[left], summaries[right])
        for label, left, right in pairs
        if left in summaries and right in summaries
    }


def _load_sibling_clip_metrics(trace_path: Path, rank: int) -> dict[str, Any]:
    case_dir = trace_path.parents[2] if trace_path.parent.name.startswith("rank") else trace_path.parents[1]
    candidates = [case_dir / f"profile.rank{rank}.json"]
    if rank == 0:
        candidates.append(case_dir / "profile.json")
    for profile_path in candidates:
        if profile_path.is_file():
            try:
                profile = json.loads(profile_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
            metrics = profile.get("metrics", {})
            return {
                key: metrics[key]
                for key in ("clip_time_s", "clip_coef", "clip_total_norm", "clip_active")
                if key in metrics
            }
    return {}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    case_traces = discover_case_traces(args.output_root, args.rank)
    if not case_traces:
        raise FileNotFoundError(f"No rank-{args.rank} traces found under {args.output_root}.")
    summaries = {}
    for case, path in case_traces.items():
        summary = summarize_trace(path, top=args.top)
        clip_metrics = _load_sibling_clip_metrics(path, args.rank)
        if clip_metrics:
            summary["clip_metrics"] = clip_metrics
        summaries[case] = summary
    report = {
        "benchmark": "qwen_f_psilora_trace_summary",
        "rank": args.rank,
        "cases": summaries,
        "comparisons": _comparison(summaries),
    }
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "output_file": str(args.output_file),
        "cases": {
            case: {
                "profiler_steps": summary["profiler_step_count"],
                "profiler_step_annotations": summary["profiler_step_annotation_count"],
                "cuda_kernel_ms": summary["cuda"]["summed_kernel_ms"],
                "cuda_kernel_ms_per_step": summary["cuda"]["summed_kernel_ms_per_step"],
                "gemm_ms": summary["cuda"]["summed_gemm_ms"],
                "gemm_ms_per_step": summary["cuda"]["summed_gemm_ms_per_step"],
                "nccl_ms": summary["cuda"]["summed_nccl_ms"],
                "nccl_ms_per_step": summary["cuda"]["summed_nccl_ms_per_step"],
                **(
                    {"clip_active": summary["clip_metrics"]["clip_active"]}
                    if "clip_metrics" in summary and "clip_active" in summary["clip_metrics"]
                    else {}
                ),
            }
            for case, summary in summaries.items()
        },
        "comparisons": report["comparisons"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())