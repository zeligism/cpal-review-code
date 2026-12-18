#!/usr/bin/env python3
"""Run independent, manifest-backed Qwen hardware-screen cells (no aggregation)."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from benchmark_qwen_resources import REPO_ROOT, build_command, parse_args as resource_args


CONFIG_DIR = REPO_ROOT / "configs" / "qwen_resource_screen"
DEFAULT_CONFIGS = tuple(CONFIG_DIR / name for name in (
    "r8_seq1024_mr4_4gpu_seed0.json", "r8_seq256_mr4_4gpu_seed0.json",
    "r64_seq1024_mr4_4gpu_seed0.json", "r64_seq256_mr4_4gpu_seed0.json",
))


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    fixed = {
        "schema_version": 1, "model": "Qwen/Qwen2.5-1.5B", "dataset_name": "wikitext",
        "dataset_config_name": "wikitext-103-raw-v1", "target_modules": "q_proj,v_proj",
        "precision": "bf16", "gradient_checkpointing": True,
        "adapter_dtype_policy": "preserve_launcher_peft_behavior",
    }
    for key, expected in fixed.items():
        if config.get(key) != expected:
            raise ValueError(f"{path}: {key} must be {expected!r}; this launcher preserves the reference command")
    if config["lora_alpha"] != config["rank"]:
        raise ValueError(f"{path}: lora_alpha must equal rank")
    args = config_args(config)
    accumulation = args.global_batch_size // (args.num_gpus * args.per_device_train_batch_size)
    if config["gradient_accumulation_steps"] != accumulation:
        raise ValueError(f"{path}: inconsistent gradient accumulation")
    if not config["methods"] or len(set(config["methods"])) != len(config["methods"]):
        raise ValueError(f"{path}: methods must be nonempty and unique")
    return config


def config_args(config: dict) -> argparse.Namespace:
    flags = {
        "model": "model", "num-gpus": "num_gpus", "rank": "rank", "block-size": "block_size",
        "metric-rank": "metric_rank", "metric-refresh-frequency": "metric_refresh_frequency",
        "global-batch-size": "global_batch_size", "per-device-train-batch-size": "per_device_train_batch_size",
        "warmup-steps": "warmup_steps", "measured-steps": "measured_steps", "seed": "seed",
    }
    argv = [item for flag, key in flags.items() for item in (f"--{flag}", str(config[key]))]
    return resource_args([*argv, "--methods", *config["methods"]])


def config_fingerprint(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def completed_run(case_dir: Path, config: dict) -> bool:
    # The report and resume paths must agree on complete/valid measurements.
    from qwen_resource_screen_report import load_case

    row = load_case(config, case_dir.name, case_dir)
    return row["recorded_status"] == "completed" and row["eligible_for_comparison"]


def failure_status(case_dir: Path) -> str:
    # torchrun often wraps the actual rank exception in ChildFailedError.
    for name in ("stderr.log", "stdout.log"):
        path = case_dir / name
        if path.is_file():
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 65536))
                tail = stream.read().decode("utf-8", errors="replace")
            if re.search(r"CUDA out of memory|OutOfMemoryError|CUDA error: out of memory", tail, re.I):
                return "oom"
    return "failed"


def write_json(path: Path, value: dict) -> None:
    # Atomic status files: interrupted launches remain 'running', not 'completed'.
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def provenance() -> dict:
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    packages = {}
    for package in ("torch", "transformers", "peft", "datasets", "accelerate"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    return {"git_commit": git.stdout.strip(), "packages": packages,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", type=Path, default=list(DEFAULT_CONFIGS))
    parser.add_argument("--output-base", type=Path, default=REPO_ROOT,
                        help="Resolve config output_root paths under this directory.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--rerun-completed", action="store_true")
    options = parser.parse_args(argv)
    configs = [(path.resolve(), load_config(path)) for path in options.configs]
    roots = [(options.output_base / config["output_root"]).resolve() for _, config in configs]
    if len(set(roots)) != len(roots):
        parser.error("each workload must have its own output root")
    failures = 0
    run_provenance = {} if options.dry_run else provenance()
    for (config_path, config), output_root in zip(configs, roots):
        args = config_args(config)
        for method in config["methods"]:
            case_dir = output_root / method
            command = build_command(args, method, case_dir)
            if options.dry_run:
                print(f"[{config_path.name}/{method}] {shlex.join(command)}")
                continue
            if not options.rerun_completed and completed_run(case_dir, config):
                print(f"[{config_path.name}/{method}] skipping completed run")
                continue
            # Preserve failed/interrupted attempts, and never mix stale profiles with a retry.
            if case_dir.exists():
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                case_dir.rename(case_dir.with_name(f"{method}.previous.{timestamp}"))
            case_dir.mkdir(parents=True)
            manifest = {
                "schema_version": 1, "method": method, "benchmark_config": config,
                "config_path": str(config_path), "config_fingerprint": config_fingerprint(config),
                "command": command, "shell_command": shlex.join(command),
                "metric_rank_actual": config["metric_rank"] if method.startswith("f_psilora_rfr") else (0 if method.startswith("f_psilora_rf0") else None),
                "settings_policy": config["settings_policy"], **run_provenance,
            }
            write_json(case_dir / "run_manifest.json", manifest)
            started_at = datetime.now(timezone.utc).isoformat()
            status = {"status": "running", "started_at": started_at, "returncode": None}
            write_json(case_dir / "run_status.json", status)
            print(f"[{config_path.name}/{method}] starting", flush=True)
            try:
                with (case_dir / "stdout.log").open("w") as stdout, (case_dir / "stderr.log").open("w") as stderr:
                    completed = subprocess.run(command, cwd=REPO_ROOT, env=os.environ.copy(),
                                               stdout=stdout, stderr=stderr, check=False)
                status["returncode"] = completed.returncode
                status["status"] = "completed" if completed.returncode == 0 else failure_status(case_dir)
                write_json(case_dir / "run_status.json", status)
                if completed.returncode == 0 and not completed_run(case_dir, config):
                    status["status"] = "incomplete"
                    status["reason"] = "Process exited successfully but finalized results/rank profiles are missing or invalid."
            except OSError as error:
                status.update(status="failed", reason=str(error))
            status["finished_at"] = datetime.now(timezone.utc).isoformat()
            write_json(case_dir / "run_status.json", status)
            failures += status["status"] != "completed"
            print(f"[{config_path.name}/{method}] {status['status']}", flush=True)
    # Continue through all 12 runs; still make the Slurm exit status indicate failures.
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())