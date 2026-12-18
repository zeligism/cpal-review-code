#!/usr/bin/env python3

import argparse
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_METHODS = ("scaled_psilora", "scaled_psilora_async")


@dataclass(frozen=True)
class BenchmarkCase:
    method: str
    workers: int
    output_dir: Path
    command: list[str]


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


def _parse_workers(raw_workers: str) -> list[int]:
    values: list[int] = []
    for token in raw_workers.split(","):
        token = token.strip()
        if not token:
            continue
        workers = int(token)
        if workers < 0:
            raise ValueError(f"`--workers` values must be >= 0, got {workers}.")
        values.append(workers)
    if not values:
        raise ValueError("At least one dataloader worker count must be provided.")
    deduped: list[int] = []
    seen: set[int] = set()
    for value in values:
        if value not in seen:
            deduped.append(value)
            seen.add(value)
    return deduped


def _default_markdown_output_file(output_file: Path) -> Path:
    return output_file.with_name("report.md")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run HF GLUE throughput sweeps under true DDP while varying "
            "`dataloader_num_workers` for scaled PSI-LoRA sync/async methods."
        )
    )
    parser.add_argument("--workers", default="2,4,8", help="Comma-separated worker counts, e.g. `2,4,8`.")
    parser.add_argument(
        "--methods",
        default="scaled_psilora,scaled_psilora_async",
        help="Comma-separated methods. Supported: scaled_psilora, scaled_psilora_async.",
    )
    parser.add_argument("--task-name", default="mnli")
    parser.add_argument("--nproc-per-node", type=int, default=2)
    parser.add_argument("--per-device-train-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--output-file", type=Path, default=REPO_ROOT / "output" / "hf_glue_ddp_workers" / "report.json")
    parser.add_argument(
        "--markdown-output-file",
        type=Path,
        default=None,
        help="Optional markdown summary path. Defaults to sibling `report.md` next to --output-file.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model-name-or-path", default="roberta-base")
    parser.add_argument("--target-modules", default="query,value")
    return parser.parse_args()


def _method_args(method: str) -> list[str]:
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported method '{method}'.")

    return [
        "--optim",
        "sgd",
        "--learning_rate",
        "0.2",
        "--momentum",
        "0.9",
        "--weight_decay",
        "0.0",
        "--max_grad_norm",
        "1.0",
        "--adapter_method",
        "lora",
        "--adapter_optimizer",
        method,
        "--lora_rank",
        "8",
        "--lora_alpha",
        "8",
        "--psilora_lookahead_iters",
        "0",
        "--psilora_prox_reg",
        "1e-2",
        "--psilora_beta1",
        "0.9",
        "--psilora_beta2",
        "0.99",
        "--psilora_damping",
        "1e-5",
        "--psilora_kfac_metric",
        "true",
        "--psilora_metric_power",
        "0.5",
        "--learning_rate_for_non_lora",
        "1e-4",
    ]


def _build_case_command(
    *,
    method: str,
    workers: int,
    output_dir: Path,
    args: argparse.Namespace,
) -> list[str]:
    command = [
        "torchrun",
        "--standalone",
        "--nproc_per_node",
        str(args.nproc_per_node),
        "src/run_glue.py",
        "--model_name_or_path",
        str(args.model_name_or_path),
        "--task_name",
        str(args.task_name),
        "--target_modules",
        str(args.target_modules),
        "--do_train",
        "--max_steps",
        str(args.max_steps),
        "--per_device_train_batch_size",
        str(args.per_device_train_batch_size),
        "--gradient_accumulation_steps",
        str(args.gradient_accumulation_steps),
        "--dataloader_num_workers",
        str(workers),
        "--lr_scheduler_type",
        "constant",
        "--warmup_ratio",
        "0.0",
        "--save_strategy",
        "no",
        "--logging_strategy",
        "steps",
        "--logging_steps",
        "10",
        "--report_to",
        "none",
        "--overwrite_output_dir",
        "--seed",
        str(args.seed),
        "--output_dir",
        str(output_dir),
    ]
    command.extend(_method_args(method))
    return command


def _build_cases(args: argparse.Namespace) -> list[BenchmarkCase]:
    cases: list[BenchmarkCase] = []
    run_root = args.output_file.parent / "runs"
    for workers in args.workers:
        for method in args.methods:
            case_output = run_root / f"workers={workers}" / method
            command = _build_case_command(
                method=method,
                workers=workers,
                output_dir=case_output,
                args=args,
            )
            cases.append(
                BenchmarkCase(
                    method=method,
                    workers=workers,
                    output_dir=case_output,
                    command=command,
                )
            )
    return cases


def _load_case_metrics(output_dir: Path) -> dict[str, float]:
    all_results_path = output_dir / "all_results.json"
    train_results_path = output_dir / "train_results.json"
    if not all_results_path.exists():
        raise RuntimeError(f"Missing expected artifact: {all_results_path}")
    if not train_results_path.exists():
        raise RuntimeError(f"Missing expected artifact: {train_results_path}")

    all_results = json.loads(all_results_path.read_text(encoding="utf-8"))
    train_results = json.loads(train_results_path.read_text(encoding="utf-8"))
    train_steps_per_second = all_results.get("train_steps_per_second", train_results.get("train_steps_per_second"))
    train_runtime = all_results.get("train_runtime", train_results.get("train_runtime"))
    if train_steps_per_second is None:
        raise RuntimeError(f"Missing `train_steps_per_second` in {all_results_path}")
    if train_runtime is None:
        raise RuntimeError(f"Missing `train_runtime` in {all_results_path}")

    return {
        "train_steps_per_second": float(train_steps_per_second),
        "train_runtime": float(train_runtime),
    }


def _run_case(case: BenchmarkCase) -> dict[str, Any]:
    case.output_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = case.output_dir / "stdout.log"
    stderr_path = case.output_dir / "stderr.log"

    env = os.environ.copy()
    env.setdefault("TOKENIZERS_PARALLELISM", "false")

    completed = subprocess.run(
        case.command,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    stdout_path.write_text(completed.stdout or "", encoding="utf-8")
    stderr_path.write_text(completed.stderr or "", encoding="utf-8")
    if completed.returncode != 0:
        raise RuntimeError(
            f"Case failed (method={case.method}, workers={case.workers}, returncode={completed.returncode}). "
            f"See {stdout_path} and {stderr_path}."
        )

    metrics = _load_case_metrics(case.output_dir)
    return {
        "method": case.method,
        "workers": case.workers,
        "train_steps_per_second": metrics["train_steps_per_second"],
        "train_runtime": metrics["train_runtime"],
        "command": " ".join(str(token) for token in case.command),
        "output_dir": str(case.output_dir),
        "stdout": str(stdout_path),
        "stderr": str(stderr_path),
        "all_results": str(case.output_dir / "all_results.json"),
        "train_results": str(case.output_dir / "train_results.json"),
    }


def _compute_speedups_by_worker(
    case_reports: list[dict[str, Any]],
    *,
    sync_method: str = "scaled_psilora",
    async_method: str = "scaled_psilora_async",
) -> dict[str, dict[str, Any]]:
    indexed: dict[tuple[int, str], dict[str, Any]] = {}
    for case_report in case_reports:
        indexed[(int(case_report["workers"]), str(case_report["method"]))] = case_report

    workers = sorted({int(case["workers"]) for case in case_reports})
    speedups: dict[str, dict[str, Any]] = {}
    for workers_value in workers:
        sync_case = indexed.get((workers_value, sync_method))
        async_case = indexed.get((workers_value, async_method))
        if sync_case is None or async_case is None:
            continue
        sync_sps = float(sync_case["train_steps_per_second"])
        async_sps = float(async_case["train_steps_per_second"])
        speedups[str(workers_value)] = {
            "sync_method": sync_method,
            "async_method": async_method,
            "sync_train_steps_per_second": sync_sps,
            "async_train_steps_per_second": async_sps,
            "async_vs_sync_speedup": float(async_sps / sync_sps) if sync_sps > 0.0 else 0.0,
        }
    return speedups


def _index_results(case_reports: list[dict[str, Any]]) -> dict[str, dict[str, dict[str, float]]]:
    indexed: dict[str, dict[str, dict[str, float]]] = {}
    for case in case_reports:
        method = str(case["method"])
        worker_key = str(int(case["workers"]))
        method_map = indexed.setdefault(method, {})
        method_map[worker_key] = {
            "train_steps_per_second": float(case["train_steps_per_second"]),
            "train_runtime": float(case["train_runtime"]),
        }
    return indexed


def _build_report(args: argparse.Namespace, case_reports: list[dict[str, Any]]) -> dict[str, Any]:
    effective_batch_size = int(args.nproc_per_node) * int(args.per_device_train_batch_size) * int(
        args.gradient_accumulation_steps
    )
    speedups_by_worker = _compute_speedups_by_worker(case_reports)
    return {
        "benchmark": "hf_glue_ddp_worker_sweep",
        "status": "ok",
        "command": " ".join(shlex.quote(arg) for arg in sys.argv),
        "config": {
            "task_name": str(args.task_name),
            "methods": list(args.methods),
            "workers": list(args.workers),
            "nproc_per_node": int(args.nproc_per_node),
            "per_device_train_batch_size": int(args.per_device_train_batch_size),
            "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
            "effective_batch_size": int(effective_batch_size),
            "max_steps": int(args.max_steps),
            "seed": int(args.seed),
            "model_name_or_path": str(args.model_name_or_path),
            "target_modules": str(args.target_modules),
        },
        "cases": case_reports,
        "results_by_method_worker": _index_results(case_reports),
        "speedups_by_worker": speedups_by_worker,
    }


def _build_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    config = report["config"]
    lines.append("# HF GLUE DDP Worker Sweep Report")
    lines.append("")
    lines.append("## Run Metadata")
    lines.append("")
    lines.append(f"- Status: `{report.get('status', 'ok')}`")
    lines.append(f"- Command: `{report['command']}`")
    lines.append(f"- Task: `{config['task_name']}`")
    lines.append(f"- Methods: `{', '.join(config['methods'])}`")
    lines.append(f"- Workers: `{', '.join(str(v) for v in config['workers'])}`")
    lines.append(f"- nproc_per_node: `{config['nproc_per_node']}`")
    lines.append(f"- Fixed effective batch size: `{config['effective_batch_size']}`")
    lines.append(f"- Max steps: `{config['max_steps']}`")
    lines.append(f"- Seed: `{config['seed']}`")
    lines.append("")
    lines.append("## Case Results")
    lines.append("")
    lines.append("| Workers | Method | Train Steps/s | Train Runtime (s) | Output Dir |")
    lines.append("|---:|---|---:|---:|---|")
    for case in sorted(report["cases"], key=lambda item: (int(item["workers"]), str(item["method"]))):
        lines.append(
            f"| {int(case['workers'])} | {case['method']} | "
            f"{float(case['train_steps_per_second']):.6f} | "
            f"{float(case['train_runtime']):.6f} | "
            f"`{case['output_dir']}` |"
        )
    lines.append("")
    lines.append("## Async vs Sync Speedups")
    lines.append("")
    lines.append("| Workers | Sync Method | Async Method | Sync Steps/s | Async Steps/s | Async/Sync |")
    lines.append("|---:|---|---|---:|---:|---:|")
    speedups = report.get("speedups_by_worker", {})
    if not speedups:
        lines.append("| n/a | n/a | n/a | 0.000000 | 0.000000 | 0.000x |")
    else:
        for workers, payload in sorted(speedups.items(), key=lambda item: int(item[0])):
            lines.append(
                f"| {int(workers)} | {payload['sync_method']} | {payload['async_method']} | "
                f"{float(payload['sync_train_steps_per_second']):.6f} | "
                f"{float(payload['async_train_steps_per_second']):.6f} | "
                f"{float(payload['async_vs_sync_speedup']):.3f}x |"
            )
    lines.append("")
    return "\n".join(lines)


def _print_dry_run_cases(cases: list[BenchmarkCase]) -> None:
    for case in cases:
        command = " ".join(shlex.quote(str(token)) for token in case.command)
        print(f"[workers={case.workers},method={case.method}] {command}")


def main() -> int:
    args = parse_args()
    try:
        args.methods = _parse_methods(args.methods)
        args.workers = _parse_workers(args.workers)
    except ValueError as err:
        raise SystemExit(f"Invalid arguments: {err}")

    if args.nproc_per_node <= 0:
        raise SystemExit("`--nproc-per-node` must be > 0.")
    if args.per_device_train_batch_size <= 0:
        raise SystemExit("`--per-device-train-batch-size` must be > 0.")
    if args.gradient_accumulation_steps <= 0:
        raise SystemExit("`--gradient-accumulation-steps` must be > 0.")
    if args.max_steps <= 0:
        raise SystemExit("`--max-steps` must be > 0.")

    cases = _build_cases(args)
    if args.dry_run:
        _print_dry_run_cases(cases)
        return 0

    case_reports: list[dict[str, Any]] = []
    for case in cases:
        case_reports.append(_run_case(case))

    report = _build_report(args, case_reports)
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
        "HF GLUE DDP worker sweep complete | "
        f"task={args.task_name} | "
        f"workers={','.join(str(v) for v in args.workers)} | "
        f"report={args.output_file} | "
        f"markdown={markdown_output_file}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
