#!/usr/bin/env python3
"""Stdlib-only, read-only reporting for the manifest-backed Qwen screen.

``load_screen()`` returns every configured workload/method (12 by default).
Compare only rows with ``eligible_for_comparison``: run completion and measurement
validity are deliberately separate. Failed/partial runs retain finite finalized
validation losses, but never expose their partial resource metrics as full runs.
Legacy profiles may expose trustworthy timing/allocator summaries, not corrected
optimizer storage. No counter is reconstructed from optimizer_state_tensor_bytes.
"""

import argparse
import json
import math
import sys
from pathlib import Path

# The existing launchers use sibling, top-level imports. Support both direct CLI
# execution and importing this API from notebooks or the scripts namespace.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_qwen_resource_screen import DEFAULT_CONFIGS, config_fingerprint, failure_status, load_config
from benchmark_qwen_resources import REPO_ROOT, method_specs


MEMORY_FIELDS = {
    "peak_allocated_gpu_bytes": "max_cuda_peak_allocated_bytes",
    "peak_reserved_gpu_bytes": "max_cuda_peak_reserved_bytes",
    "peak_allocated_including_warmup_gpu_bytes": "max_cuda_peak_allocated_including_warmup_bytes",
    "peak_reserved_including_warmup_gpu_bytes": "max_cuda_peak_reserved_including_warmup_bytes",
}
STORAGE_FIELDS = {
    f"{name}_per_device": name for name in (
        "optimizer_state_storage_bytes", "optimizer_scratch_storage_bytes",
        "optimizer_accounted_storage_bytes",
    )
}
RESOURCE_FIELDS = ("time_per_step_s", "tokens_per_second", *MEMORY_FIELDS, *STORAGE_FIELDS)
LIMITATIONS = (
    "GPU peaks are maximum per-device CUDA allocator bytes, not device/NVML or whole-process memory; final validation is excluded.",
    "Including-warmup peaks describe training samples and allocator history before the reset, not a guaranteed process-startup/model-loading peak.",
    "Optimizer accounting covers registered state (including descriptor caches) and exclusive scratch backing storage across CPU and CUDA, not a full optimizer footprint.",
)


def _read_object(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name}: expected a JSON object")
    return value


def _number(value, *, positive: bool = False, integer: bool = False) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and (value > 0 if positive else value >= 0) and (
            not integer or int(value) == value
        )
    except (OverflowError, ValueError):
        return False


def _safe_json(value):
    """Do not leak JSON's nonstandard NaN/Infinity values into notebook tables."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _safe_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_safe_json(item) for item in value]
    return value


def _metric_rank(config: dict, method: str):
    if method.startswith("f_psilora_rfr"):
        return config["metric_rank"]
    return 0 if method.startswith("f_psilora_rf0") else None


def _accounting_valid(value) -> bool:
    return isinstance(value, dict) and value.get("version") == 1 and all(
        isinstance(value.get(name), str) and value[name]
        for name in ("unit", "state", "scratch", "sampling", "excluded")
    )


def _training_settings(config: dict, method: str) -> dict:
    """Only verify settings recorded by HFProfilerCallback; do not invent defaults."""
    expected = {
        "lora_rank": config["rank"], "lora_alpha": config["lora_alpha"],
        "per_device_train_batch_size": config["per_device_train_batch_size"],
        "gradient_accumulation_steps": config["gradient_accumulation_steps"],
        "gradient_checkpointing": config["gradient_checkpointing"], "bf16": True,
        "seed": config["seed"], "target_modules": config["target_modules"],
        "learning_rate": float(method_specs(config["rank"])[method].learning_rate),
        "adapter_method": "lora", "adapter_optimizer": "default" if method == "lora_adamw" else "scaled_psilora",
        "optim": "adamw_torch" if method == "lora_adamw" else "sgd",
    }
    if method.startswith("f_psilora_"):
        expected["psilora_metric_type"] = "lowrank" if method.startswith("f_psilora_rfr") else "diagonal"
    if method.startswith("f_psilora_rfr"):
        expected.update(
            psilora_metric_rank_multiplier=config["metric_rank"] / config["rank"],
            psilora_precondition_frequency=config["metric_refresh_frequency"],
        )
    return expected


def _load_case(row: dict, case_dir: Path, config: dict) -> None:
    warnings, invalid, accounting_issues = [], [], []

    def read(path: Path, issues: list) -> dict:
        try:
            return _read_object(path)
        except (OSError, ValueError, TypeError) as error:
            issues.append(f"{path.name}: {error}")
            return {}

    if not case_dir.exists():
        row.update(status="missing", measurement_status="missing", measurement_warning="Run directory is absent.")
        return

    status_path = case_dir / "run_status.json"
    status_issues = []
    status = read(status_path, status_issues) if status_path.exists() else {}
    warnings.extend(status_issues)
    recorded = status.get("status")
    row["recorded_status"] = recorded
    if recorded in ("failed", "oom", "running", "incomplete"):
        row["status"] = recorded
    if recorded not in (None, "completed", "failed", "oom", "incomplete", "running"):
        invalid.append(f"Unknown run status: {recorded!r}.")
    if not status_path.exists():
        warnings.append("run_status.json is absent; completion must be inferred from fully validated artifacts.")
    if status.get("reason"):
        warnings.append(str(status["reason"]))
    try:
        log_oom = failure_status(case_dir) == "oom"
    except OSError as error:
        log_oom = False
        invalid.append(f"Cannot inspect log tails: {error}")
    if log_oom:
        row["status"] = "oom"
        warnings.append("OOM detected in stdout/stderr log tails.")

    manifest = read(case_dir / "run_manifest.json", invalid)
    manifest_valid = (
        manifest.get("config_fingerprint") == config_fingerprint(config)
        and manifest.get("benchmark_config") == config
        and manifest.get("method") == row["method"]
    )
    if not manifest_valid:
        invalid.append("Manifest config_fingerprint, benchmark_config or method does not match the chosen config.")
    if "metric_rank_actual" in manifest and manifest["metric_rank_actual"] != row["metric_rank_actual"]:
        invalid.append("Manifest metric_rank_actual does not match the configured method.")
    row["shell_command"] = manifest.get("shell_command")

    results = read(case_dir / "trainer" / "all_results.json", invalid)
    loss = results.get("eval_loss")
    # Evaluation loss need only be finite, not positive.
    if isinstance(loss, (int, float)) and not isinstance(loss, bool) and math.isfinite(loss):
        if manifest_valid:
            row["validation_loss"] = loss
    else:
        invalid.append("Finalized eval_loss is missing or nonfinite.")

    expected_paths = [case_dir / f"profile.rank{rank}.json" for rank in range(config["num_gpus"])]
    actual_paths = set(case_dir.glob("profile.rank*.json"))
    rank_set_valid = actual_paths == set(expected_paths)
    if not rank_set_valid:
        missing = sorted(path.name for path in set(expected_paths) - actual_paths)
        extra = sorted(path.name for path in actual_paths - set(expected_paths))
        invalid.append(f"Rank file set mismatch: missing={missing}, extra={extra}.")
    rank_profiles = [(rank, read(path, invalid)) for rank, path in enumerate(expected_paths) if path in actual_paths]
    profiles = [profile for _, profile in rank_profiles]
    counts, wall_times = [], []
    expected_settings = _training_settings(config, row["method"])
    rank0_metadata = {}
    legacy_schema = False
    for filename_rank, profile in rank_profiles:
        # Compare identity to the filename too, not merely membership in the rank set.
        if (profile.get("rank") != filename_rank or isinstance(profile.get("rank"), bool)
                or profile.get("world_size") != config["num_gpus"]):
            invalid.append(f"Rank {filename_rank}: rank/world_size differs from the expected rank set.")
        measured = profile.get("num_measured_steps")
        if _number(measured, integer=True):
            counts.append(int(measured))
        if (profile.get("warmup_steps") != config["warmup_steps"]
                or measured != config["measured_steps"]
                or profile.get("num_steps") != config["warmup_steps"] + config["measured_steps"]):
            invalid.append(f"Rank {filename_rank}: warmup/num_steps/num_measured_steps does not match the full measurement budget.")
        metadata = profile.get("metadata") or {}
        if not isinstance(metadata, dict):
            invalid.append(f"Rank {filename_rank}: metadata must be an object.")
            metadata = {}
        if filename_rank == 0:
            rank0_metadata = metadata
            row["training_settings"] = _safe_json(metadata.get("training_settings"))
            row["optimizer_settings_at_train_begin"] = _safe_json(metadata.get("optimizer_settings_at_train_begin"))
            row["cuda_device_name"] = metadata.get("cuda_device_name")
            row["trainable_parameter_dtypes"] = metadata.get("trainable_parameter_dtypes")
            row["optimizer_storage_accounting"] = _safe_json(metadata.get("optimizer_storage_accounting"))
        dtypes = metadata.get("trainable_parameter_dtypes")
        if not isinstance(dtypes, list) or not dtypes or not all(isinstance(dtype, str) for dtype in dtypes):
            invalid.append(f"Rank {filename_rank}: trainable_parameter_dtypes metadata is missing or malformed.")
        settings = metadata.get("training_settings")
        if not isinstance(settings, dict):
            invalid.append(f"Rank {filename_rank}: training_settings metadata is missing.")
        else:
            for name, expected in expected_settings.items():
                if settings.get(name) != expected or isinstance(settings.get(name), bool) != isinstance(expected, bool):
                    invalid.append(f"Rank {filename_rank}: training_settings.{name} differs from config/method.")
            batch, accumulation = (settings.get(name) for name in (
                "per_device_train_batch_size", "gradient_accumulation_steps",
            ))
            if (not _number(batch, positive=True, integer=True)
                    or not _number(accumulation, positive=True, integer=True)
                    or batch * accumulation * config["num_gpus"] != config["global_batch_size"]):
                invalid.append(f"Rank {filename_rank}: effective global batch differs from config.")
            if "global_batch_size" in settings and settings["global_batch_size"] != config["global_batch_size"]:
                invalid.append(f"Rank {filename_rank}: recorded global_batch_size differs from config.")
            if settings != rank0_metadata.get("training_settings"):
                invalid.append(f"Rank {filename_rank}: training_settings differ across ranks.")
        timings = profile.get("timings", {})
        wall = timings.get("wall_time_s", {}).get("mean")
        if _number(wall, positive=True):
            wall_times.append(wall)
        else:
            invalid.append(f"Rank {filename_rank}: measured wall_time_s.mean must be finite and positive.")
        accounting = metadata.get("optimizer_storage_accounting")
        schema = profile.get("schema_version")
        legacy_schema |= (_number(schema, integer=True) and schema < 3) or (
            schema is None and "optimizer_state_tensor_bytes" in profile.get("metrics", {})
        )
        if not _number(schema, integer=True) or schema < 3 or not _accounting_valid(accounting):
            accounting_issues.append(f"Rank {filename_rank}: schema-v3/version-1 optimizer storage accounting is unavailable; legacy tensor bytes are not corrected storage.")
        elif accounting != rank0_metadata.get("optimizer_storage_accounting"):
            accounting_issues.append(f"Rank {filename_rank}: optimizer_storage_accounting definitions differ across ranks.")
        if metadata.get("trainable_parameter_dtypes") != rank0_metadata.get("trainable_parameter_dtypes"):
            invalid.append(f"Rank {filename_rank}: trainable_parameter_dtypes differ across ranks.")
        storage = [profile.get("metrics", {}).get(name, {}).get("max") for name in STORAGE_FIELDS.values()]
        if all(_number(value, integer=True) for value in storage) and storage[2] < max(storage[:2]):
            invalid.append(f"Rank {filename_rank}: accounted storage maximum is smaller than state or scratch maximum.")

    if rank_set_valid and len(counts) == config["num_gpus"]:
        # Minimum is the common completed measured budget if ranks stopped unevenly.
        row["measured_steps"] = min(counts)
        if len(set(counts)) > 1:
            invalid.append(f"Measured counts differ across ranks: {counts}.")
    row["measured_steps_by_rank"] = {
        str(rank): profile.get("num_measured_steps") for rank, profile in rank_profiles
    }
    rank0_memory = next((profile.get("memory", {}) for rank, profile in rank_profiles if rank == 0), {})
    row["memory_scopes"] = {name: rank0_memory.get(name) for name in ("measured_scope", "including_warmup_scope")}
    accounting = row["optimizer_storage_accounting"]
    if isinstance(accounting, dict) and accounting.get("excluded"):
        row["measurement_limitations"].append(accounting["excluded"])

    aggregates = {}
    for field, source in {**MEMORY_FIELDS, **STORAGE_FIELDS}.items():
        values = []
        for profile in profiles:
            value = (profile.get("memory", {}).get(source) if field in MEMORY_FIELDS
                     else profile.get("metrics", {}).get(source, {}).get("max"))
            if not _number(value, integer=True):
                accounting_issues.append(f"Rank {profile.get('rank')}: {source} is missing, negative or nonfinite; not assumed zero.")
                break
            values.append(value)
        if rank_set_valid and len(values) == config["num_gpus"]:
            aggregates[field] = max(values)
    # No sum of state/scratch maxima: the producer's union is sampled per step.
    storage_definition_valid = all(
        _number(profile.get("schema_version"), integer=True) and profile["schema_version"] >= 3
        and isinstance(profile.get("metadata"), dict)
        and profile["metadata"].get("optimizer_storage_accounting") == accounting
        and _accounting_valid(accounting)
        for profile in profiles
    )
    if not storage_definition_valid:
        for field in STORAGE_FIELDS:
            aggregates.pop(field, None)

    throughput = None
    if len(wall_times) == config["num_gpus"]:
        throughput = config["global_batch_size"] * config["block_size"] / max(wall_times)
        if not _number(throughput, positive=True):
            invalid.append("Derived global tokens_per_second must be finite and positive.")
    unsuccessful = status.get("returncode") not in (None, 0)
    if unsuccessful:
        invalid.append(f"Process exited with returncode={status['returncode']}.")
    artifacts_valid = not invalid
    if recorded == "oom" or log_oom:
        row["status"] = "oom"
    elif recorded == "failed" or unsuccessful:
        row["status"] = "failed"
    elif recorded in ("running", "incomplete"):
        row["status"] = recorded
    elif artifacts_valid and not status_issues and (recorded == "completed" or (
            not status_path.exists() and not accounting_issues)):
        row["status"] = "completed"
    else:
        row["status"] = "incomplete"

    if row["status"] != "completed":
        warnings.append(f"Run is {row['status']}; partial/unfinalized resource metrics are excluded.")
    elif artifacts_valid:
        row.update(aggregates)
        row["time_per_step_s"] = max(wall_times)
        row["tokens_per_second"] = throughput
    row["measurement_status"] = (
        "incomplete_accounting" if legacy_schema else "invalid" if invalid else "incomplete_accounting" if accounting_issues
        else "complete" if row["status"] == "completed" else "incomplete"
    )
    row["eligible_for_comparison"] = row["status"] == "completed" and row["measurement_status"] == "complete"
    row["measurement_warning"] = "; ".join(dict.fromkeys([*invalid, *accounting_issues, *warnings])) or None


def load_case(config: dict, method: str, case_dir: Path, config_path: Path | None = None) -> dict:
    """Validate one case; shared by reports and the launcher's resume checks."""
    row = {
        **{name: config[name] for name in (
            "rank", "block_size", "metric_rank", "seed", "num_gpus", "global_batch_size", "warmup_steps",
        )},
        "method": method, "metric_rank_actual": _metric_rank(config, method),
        "measured_steps": None, "expected_measured_steps": config["measured_steps"],
        "measured_steps_by_rank": {},
        "status": "incomplete", "recorded_status": None, "measurement_status": "invalid",
        "measurement_warning": None, "eligible_for_comparison": False,
        "config_path": str(config_path) if config_path else None,
        "output_root": str(case_dir.parent), "validation_loss": None,
        "optimizer_storage_accounting": None, "training_settings": None,
        "optimizer_settings_at_train_begin": None, "cuda_device_name": None,
        "trainable_parameter_dtypes": None, "shell_command": None,
        "measurement_limitations": list(LIMITATIONS), "memory_scopes": None,
        **dict.fromkeys(RESOURCE_FIELDS),
    }
    try:
        _load_case(row, case_dir, config)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
        row.update(dict.fromkeys(RESOURCE_FIELDS))
        row.update(measurement_status="invalid", eligible_for_comparison=False,
                   measurement_warning=f"Malformed run artifacts: {type(error).__name__}: {error}")
        if row["status"] not in ("failed", "oom", "running", "incomplete"):
            row["status"] = "incomplete"
    return _safe_json(row)


def load_screen(config_paths=DEFAULT_CONFIGS, output_base=REPO_ROOT) -> list[dict]:
    """Load all expected rows, isolating malformed runs; config errors propagate.

    ``rank`` is adapter rank, not distributed rank. Times are the maximum rank
    mean of synchronized measured-step wall time; throughput is global training
    tokens/step divided by that time. Every byte field is a maximum, never a sum
    across devices. Effective defaults are copied from rank-0 metadata, not guessed.
    ``measured_steps`` is the common actual count (minimum for uneven partial
    ranks), or None when the complete rank set/counts cannot be established.
    """
    configs = [(Path(path).resolve(), load_config(Path(path))) for path in config_paths]
    roots = [(Path(output_base) / config["output_root"]).resolve() for _, config in configs]
    if len(set(roots)) != len(roots):
        raise ValueError("Each workload must have its own output root.")
    rows = []
    for (path, config), root in zip(configs, roots):
        for method in config["methods"]:
            rows.append(load_case(config, method, root / method, path))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", type=Path, default=DEFAULT_CONFIGS)
    parser.add_argument("--output-base", type=Path, default=REPO_ROOT)
    options = parser.parse_args(argv)
    print(json.dumps(load_screen(options.configs, options.output_base), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())