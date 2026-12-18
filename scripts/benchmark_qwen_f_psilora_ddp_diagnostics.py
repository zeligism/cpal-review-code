#!/usr/bin/env python3

import argparse
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from benchmark_qwen_resources import build_command as build_resource_command


DEFAULT_CASES = (
    "lora_adamw_reference",
    "f_psilora_rf0_reference",
    "f_psilora_rf0_no_clip",
    "f_psilora_rfr_reference",
)


@dataclass(frozen=True)
class DiagnosticCase:
    name: str
    method: str
    max_grad_norm: float | None = None


CASE_SPECS = {
    "lora_adamw_reference": DiagnosticCase(
        name="lora_adamw_reference",
        method="lora_adamw",
    ),
    "f_psilora_rf0_reference": DiagnosticCase(
        name="f_psilora_rf0_reference",
        method="f_psilora_rf0",
    ),
    "f_psilora_rf0_no_clip": DiagnosticCase(
        name="f_psilora_rf0_no_clip",
        method="f_psilora_rf0",
        max_grad_norm=0.0,
    ),
    "f_psilora_rf0_compiled_reference": DiagnosticCase(
        name="f_psilora_rf0_compiled_reference",
        method="f_psilora_rf0_compiled",
    ),
    "f_psilora_rf0_compiled_no_clip": DiagnosticCase(
        name="f_psilora_rf0_compiled_no_clip",
        method="f_psilora_rf0_compiled",
        max_grad_norm=0.0,
    ),
    "f_psilora_rfr_reference": DiagnosticCase(
        name="f_psilora_rfr_reference",
        method="f_psilora_rfr",
    ),
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run matched single- or multi-GPU Qwen diagnostics for F-PSILoRA wall time, "
            "CUDA traces, clipping cost, and peak memory."
        )
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "output" / "qwen_f_psilora_ddp_diagnostics",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--cases", nargs="+", default=list(DEFAULT_CASES))
    parser.add_argument("--num-gpus", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--global-batch-size", type=int, default=32)
    parser.add_argument("--per-device-train-batch-size", type=int, default=8)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--measured-steps", type=int, default=200)
    parser.add_argument("--trace-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--psilora-metric-comm-mode",
        choices=("auto", "all_reduce", "reduce_scatter"),
        default=None,
        help="Optional DDP collective mode override for F-PSILoRA diagnostic cases.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rerun-completed", action="store_true")
    args = parser.parse_args(argv)

    unknown = sorted(set(args.cases) - set(CASE_SPECS))
    if unknown:
        parser.error(f"unsupported cases: {', '.join(unknown)}")
    if args.num_gpus < 1:
        parser.error("--num-gpus must be positive")
    if args.warmup_steps < 1 or args.measured_steps < 1:
        parser.error("--warmup-steps and --measured-steps must be positive")
    if args.trace_steps < 0 or args.trace_steps > args.measured_steps:
        parser.error("--trace-steps must be between 0 and --measured-steps")
    micro_global_batch = args.num_gpus * args.per_device_train_batch_size
    if args.global_batch_size % micro_global_batch != 0:
        parser.error("--global-batch-size must be divisible by --num-gpus * --per-device-train-batch-size")
    return args


def _resource_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        model=args.model,
        num_gpus=args.num_gpus,
        block_size=args.block_size,
        global_batch_size=args.global_batch_size,
        per_device_train_batch_size=args.per_device_train_batch_size,
        rank=args.rank,
        warmup_steps=args.warmup_steps,
        measured_steps=args.measured_steps,
        seed=args.seed,
        psilora_metric_comm_mode=getattr(args, "psilora_metric_comm_mode", None),
    )


def build_case_command(
    args: argparse.Namespace,
    case: DiagnosticCase,
    case_dir: Path,
) -> list[str]:
    command = build_resource_command(_resource_args(args), case.method, case_dir)
    command.extend(
        (
            "--profile_trace_steps",
            str(args.trace_steps),
            "--profile_trace_dir",
            str(case_dir / "trace"),
        )
    )
    if case.max_grad_norm is not None:
        command.extend(("--max_grad_norm", str(case.max_grad_norm)))
    return command


def _profile_paths(case_dir: Path) -> list[Path]:
    rank_profiles = sorted(case_dir.glob("profile.rank*.json"))
    if rank_profiles:
        return rank_profiles
    profile = case_dir / "profile.json"
    return [profile] if profile.exists() else []


def _case_is_complete(case_dir: Path, num_gpus: int) -> bool:
    if not (case_dir / "trainer" / "all_results.json").exists():
        return False
    profiles = _profile_paths(case_dir)
    return len(profiles) == num_gpus


def _load_case_summary(case: DiagnosticCase, case_dir: Path) -> dict[str, object]:
    profile_paths = _profile_paths(case_dir)
    profiles = [json.loads(path.read_text(encoding="utf-8")) for path in profile_paths]
    if not profiles:
        raise RuntimeError(f"No profiles found under {case_dir}.")
    trainer_results = json.loads(
        (case_dir / "trainer" / "all_results.json").read_text(encoding="utf-8")
    )
    rank_step_times = [
        {
            "rank": int(profile.get("rank", index)),
            "mean_step_time_s": float(profile["timings"]["wall_time_s"]["mean"]),
        }
        for index, profile in enumerate(profiles)
    ]
    slowest_rank_record = max(rank_step_times, key=lambda record: record["mean_step_time_s"])
    slowest_profile = next(
        profile
        for index, profile in enumerate(profiles)
        if int(profile.get("rank", index)) == int(slowest_rank_record["rank"])
    )
    profile_metrics = slowest_profile.get("metrics", {})
    clip_metrics = {
        key: profile_metrics[key]
        for key in ("clip_time_s", "clip_coef", "clip_total_norm", "clip_active")
        if key in profile_metrics
    }
    return {
        "case": case.name,
        "method": case.method,
        "max_grad_norm": case.max_grad_norm,
        "world_size": int(profiles[0]["world_size"]),
        "num_measured_steps": min(int(profile["num_measured_steps"]) for profile in profiles),
        "slowest_rank": int(slowest_rank_record["rank"]),
        "slowest_rank_mean_step_time_s": float(slowest_rank_record["mean_step_time_s"]),
        "rank_mean_step_time_s": rank_step_times,
        "tokens_per_second": 0.0,
        "validation_loss": trainer_results.get("eval_loss"),
        "train_loss": trainer_results.get("train_loss"),
        "clip_metrics": clip_metrics,
        "max_peak_allocated_bytes": max(
            int(profile["memory"]["max_cuda_peak_allocated_bytes"]) for profile in profiles
        ),
        "max_peak_reserved_bytes": max(
            int(profile["memory"]["max_cuda_peak_reserved_bytes"]) for profile in profiles
        ),
        "profiles": [str(path) for path in profile_paths],
        "trace_files": [profile.get("trace_file") for profile in profiles if profile.get("trace_file")],
    }


def _write_manifest(
    args: argparse.Namespace,
    case_summaries: list[dict[str, object]],
    failed_cases: list[dict[str, object]] | None = None,
) -> None:
    failed_cases = list(failed_cases or [])
    for summary in case_summaries:
        step_time = float(summary["slowest_rank_mean_step_time_s"])
        summary["tokens_per_second"] = (
            args.global_batch_size * args.block_size / step_time if step_time > 0.0 else 0.0
        )
    manifest = {
        "benchmark": "qwen_f_psilora_ddp_diagnostics",
        "status": "partial_failure" if failed_cases else "ok",
        "config": {
            "model": args.model,
            "num_gpus": args.num_gpus,
            "block_size": args.block_size,
            "global_batch_size": args.global_batch_size,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "gradient_accumulation_steps": (
                args.global_batch_size // (args.num_gpus * args.per_device_train_batch_size)
            ),
            "rank": args.rank,
            "warmup_steps": args.warmup_steps,
            "measured_steps": args.measured_steps,
            "trace_steps": args.trace_steps,
            "seed": args.seed,
        },
        "cases": case_summaries,
        "failed_cases": failed_cases,
        "interpretation": {
            "clipping_cost_s": None,
            "clipping_speedup": None,
            "no_clip_validation_loss_delta": None,
            "compiled_projection_cost_s": None,
            "compiled_no_clip_cost_s": None,
        },
    }
    indexed = {str(case["case"]): case for case in case_summaries}
    reference = indexed.get("f_psilora_rf0_reference")
    no_clip = indexed.get("f_psilora_rf0_no_clip")
    if reference is not None and no_clip is not None:
        reference_time = float(reference["slowest_rank_mean_step_time_s"])
        no_clip_time = float(no_clip["slowest_rank_mean_step_time_s"])
        manifest["interpretation"]["clipping_cost_s"] = reference_time - no_clip_time
        manifest["interpretation"]["clipping_speedup"] = (
            reference_time / no_clip_time if no_clip_time > 0.0 else None
        )
        reference_eval_loss = reference.get("validation_loss")
        no_clip_eval_loss = no_clip.get("validation_loss")
        if reference_eval_loss is not None and no_clip_eval_loss is not None:
            manifest["interpretation"]["no_clip_validation_loss_delta"] = (
                float(no_clip_eval_loss) - float(reference_eval_loss)
            )

    compiled_reference = indexed.get("f_psilora_rf0_compiled_reference")
    compiled_no_clip = indexed.get("f_psilora_rf0_compiled_no_clip")
    if reference is not None and compiled_reference is not None:
        manifest["interpretation"]["compiled_projection_cost_s"] = (
            float(reference["slowest_rank_mean_step_time_s"])
            - float(compiled_reference["slowest_rank_mean_step_time_s"])
        )
    if compiled_reference is not None and compiled_no_clip is not None:
        manifest["interpretation"]["compiled_no_clip_cost_s"] = (
            float(compiled_reference["slowest_rank_mean_step_time_s"])
            - float(compiled_no_clip["slowest_rank_mean_step_time_s"])
        )

    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    case_summaries: list[dict[str, object]] = []
    failed_cases: list[dict[str, object]] = []
    for case_name in args.cases:
        case = CASE_SPECS[case_name]
        case_dir = args.output_root / case.name
        command = build_case_command(args, case, case_dir)
        if args.dry_run:
            print(f"[{case.name}] {shlex.join(command)}")
            continue
        if _case_is_complete(case_dir, args.num_gpus) and not args.rerun_completed:
            print(f"[{case.name}] skipping completed run")
            case_summaries.append(_load_case_summary(case, case_dir))
            continue

        case_dir.mkdir(parents=True, exist_ok=True)
        with (case_dir / "stdout.log").open("w", encoding="utf-8") as stdout, (
            case_dir / "stderr.log"
        ).open("w", encoding="utf-8") as stderr:
            completed = subprocess.run(
                command,
                cwd=REPO_ROOT,
                env=os.environ.copy(),
                stdout=stdout,
                stderr=stderr,
                check=False,
            )
        if completed.returncode != 0:
            print(f"{case.name} failed; see {case_dir / 'stderr.log'}", file=sys.stderr)
            failed_cases.append(
                {
                    "case": case.name,
                    "method": case.method,
                    "returncode": int(completed.returncode),
                    "stdout": str(case_dir / "stdout.log"),
                    "stderr": str(case_dir / "stderr.log"),
                }
            )
            continue
        case_summaries.append(_load_case_summary(case, case_dir))

    if not args.dry_run:
        _write_manifest(args, case_summaries, failed_cases)
        print(f"Wrote {args.output_root / 'manifest.json'}")
        if failed_cases:
            failed_names = ", ".join(str(case["case"]) for case in failed_cases)
            print(f"Failed cases: {failed_names}", file=sys.stderr)
    return 1 if failed_cases else 0


if __name__ == "__main__":
    raise SystemExit(main())