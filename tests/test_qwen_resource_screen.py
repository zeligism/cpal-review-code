"""CPU-only screen/launcher/report regressions; no Qwen downloads or GPU runs."""

import copy
import json
import shlex
import subprocess
import sys
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import HfArgumentParser

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import benchmark_qwen_resource_screen as screen
import qwen_resource_screen_report as report
from benchmark_qwen_resources import build_command, method_specs, parse_args
from optimizer_resource_accounting import OPTIMIZER_STORAGE_ACCOUNTING, optimizer_storage_bytes
from psilora_training_args import PSILoRATrainingArguments, resolve_psilora_hyperparams
from src.models import LoRALinear
from src.psilora.optimizers import ScaledPSILoraOptimizer
from psilora.utils import DiagLowRankMetricPower


METHODS = ("lora_adamw", "f_psilora_rf0", "f_psilora_rfr")
CONFIGS = [screen.load_config(path) for path in screen.DEFAULT_CONFIGS]


def _flags(command):
    result = {}
    for index, item in enumerate(command):
        if item.startswith("--"):
            result[item] = command[index + 1] if (
                index + 1 < len(command) and not command[index + 1].startswith("--")
            ) else True
    return result


def _training_args(config, method):
    command = build_command(screen.config_args(config), method, Path("/tmp/qwen-screen-test"))
    # Only the training dataclass is needed: no model/dataset imports/downloads.
    names = {f"--{field.name}" for field in fields(PSILoRATrainingArguments)}
    flags = _flags(command)
    argv = [token for name, value in flags.items() if name in names
            for token in ([name] if value is True else [name, value])]
    (args,) = HfArgumentParser(PSILoRATrainingArguments).parse_args_into_dataclasses(
        [*argv, "--use_cpu", "true"]
    )
    return args


@pytest.fixture(scope="module")
def settings_by_case():
    result = {}
    for config in CONFIGS:
        for method in METHODS:
            args = _training_args(config, method)
            names = (
                "learning_rate", "learning_rate_for_non_lora", "optim", "momentum",
                "adam_beta1", "adam_beta2", "adam_epsilon", "max_grad_norm", "weight_decay",
                "lora_rank", "lora_alpha", "lora_dropout", "target_modules", "adapter_method",
                "adapter_optimizer", "bf16", "gradient_checkpointing", "lr_scheduler_type",
                "warmup_ratio", "seed", "per_device_train_batch_size", "gradient_accumulation_steps",
            )
            settings = {
                name: getattr(args, name).value if hasattr(getattr(args, name), "value") else getattr(args, name)
                for name in (*names, *(name for name in vars(args) if name.startswith("psilora_")))
            }
            # The existing HF wiring transfers clipping to the adapter optimizer.
            if method != "lora_adamw":
                settings["max_grad_norm"] = 0.0
            result[(config["rank"], config["block_size"], method)] = settings
    return result


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _write_case(base, config, method, settings_by_case, *, status="completed", measured=None):
    case = base / config["output_root"] / method
    config_path = screen.DEFAULT_CONFIGS[CONFIGS.index(config)]
    command = build_command(screen.config_args(config), method, case)
    _write_json(case / "run_manifest.json", {
        "schema_version": 1, "method": method, "benchmark_config": config,
        "config_path": str(config_path), "config_fingerprint": screen.config_fingerprint(config),
        "metric_rank_actual": 4 if method == "f_psilora_rfr" else 0 if method == "f_psilora_rf0" else None,
        "command": command, "shell_command": shlex.join(command),
    })
    _write_json(case / "run_status.json", {
        "status": status, "returncode": 0 if status == "completed" else None,
        "finished_at": "2026-10-05T00:00:00+00:00" if status == "completed" else None,
    })
    _write_json(case / "trainer" / "all_results.json", {"eval_loss": 2.5})
    count = config["measured_steps"] if measured is None else measured
    for rank in range(config["num_gpus"]):
        profile = {
            "schema_version": 3, "rank": rank, "world_size": config["num_gpus"],
            "warmup_steps": config["warmup_steps"], "num_steps": config["warmup_steps"] + count,
            "num_measured_steps": count,
            "total_runtime_s": 99999.0,  # Startup/training/evaluation time is not step timing.
            "metadata": {
                "optimizer_storage_accounting": OPTIMIZER_STORAGE_ACCOUNTING,
                "training_settings": settings_by_case[(config["rank"], config["block_size"], method)],
                "trainable_parameter_dtypes": ["torch.float32"],
            },
            "timings": {"wall_time_s": {"mean": rank + 1.0}},
            "phase_timings_s": {"optimizer": {"mean": 100.0}},
            "memory": {
                "max_cuda_peak_allocated_bytes": [100, 400, 250, 300][rank],
                "max_cuda_peak_reserved_bytes": [800, 600, 700, 650][rank],
                "max_cuda_peak_allocated_including_warmup_bytes": [600, 450, 650, 620][rank],
                "max_cuda_peak_reserved_including_warmup_bytes": [1200, 800, 1300, 950][rank],
                "process_startup_peak_bytes": 999999,  # Not a training allocator field.
                "measured_scope": "Training after warmup; allocator reset at the first measured step.",
                "including_warmup_scope": "Training including warmup; not a guaranteed startup peak.",
            },
            "metrics": {
                "optimizer_state_storage_bytes": {"max": [900, 700, 300, 200][rank]},
                "optimizer_scratch_storage_bytes": {"max": [50, 100, 800, 500][rank]},
                "optimizer_accounted_storage_bytes": {"max": [950, 800, 1100, 700][rank]},
                # Deliberately misleading legacy value: never use this as storage.
                "optimizer_state_tensor_bytes": {"max": 1},
            },
        }
        _write_json(case / f"profile.rank{rank}.json", profile)
    return case


def _mutate(path, change):
    value = json.loads(path.read_text(encoding="utf-8"))
    change(value)
    _write_json(path, value)


def _row(base, config=CONFIGS[0], method="lora_adamw"):
    return next(row for row in report.load_screen(output_base=base)
                if row["rank"] == config["rank"] and row["block_size"] == config["block_size"] and row["method"] == method)


def test_exact_matrix_and_shared_reference_settings():
    assert len(screen.DEFAULT_CONFIGS) == 4
    assert {(config["rank"], config["block_size"]) for config in CONFIGS} == {
        (8, 1024), (8, 256), (64, 1024), (64, 256),
    }
    assert len({config["output_root"] for config in CONFIGS}) == 4
    assert len({config["output_root"] + "/" + method for config in CONFIGS for method in config["methods"]}) == 12
    fixed = {
        "schema_version": 1, "experiment": "qwen_resource_screen",
        "model": "Qwen/Qwen2.5-1.5B", "dataset_name": "wikitext",
        "dataset_config_name": "wikitext-103-raw-v1", "target_modules": "q_proj,v_proj",
        "metric_rank": 4, "metric_refresh_frequency": 5, "num_gpus": 4,
        "per_device_train_batch_size": 1, "global_batch_size": 4, "gradient_accumulation_steps": 1,
        "precision": "bf16", "gradient_checkpointing": True, "seed": 0,
        "warmup_steps": 50, "measured_steps": 200,
        "adapter_dtype_policy": "preserve_launcher_peft_behavior",
        "settings_policy": "Untuned hardware screen; preserve method_specs and effective training defaults.",
    }
    for config in CONFIGS:
        assert tuple(config["methods"]) == METHODS
        assert config["lora_alpha"] / config["rank"] == 1
        assert {key: config[key] for key in fixed} == fixed


@pytest.mark.parametrize("config", CONFIGS, ids=[path.stem for path in screen.DEFAULT_CONFIGS])
@pytest.mark.parametrize("method", METHODS)
def test_cli_preserves_reference_recipe_and_effective_defaults(config, method, settings_by_case):
    args = screen.config_args(config)
    command = build_command(args, method, Path("/tmp/qwen-screen-test"))
    flags = _flags(command)
    legacy_args = copy.copy(args)
    del legacy_args.metric_rank  # Backward-compatible Namespace with no new flag.
    legacy = _flags(build_command(legacy_args, method, Path("/tmp/qwen-screen-test")))
    if method == "f_psilora_rfr":
        assert legacy.pop("--psilora_metric_rank_multiplier") == "1"
        assert float(flags.pop("--psilora_metric_rank_multiplier")) == 4 / config["rank"]
    assert flags == legacy
    assert flags["--max_steps"] == "250"
    assert flags["--profile_warmup_steps"] == "50"
    assert flags["--gradient_accumulation_steps"] == "1"
    assert flags["--lora_rank"] == flags["--lora_alpha"] == str(config["rank"])
    settings = settings_by_case[(config["rank"], config["block_size"], method)]
    assert settings["lora_dropout"] == 0.1
    assert settings["weight_decay"] == 0.0
    assert settings["lr_scheduler_type"] == "linear"
    assert settings["warmup_ratio"] == 0.03
    assert "--max_grad_norm" not in flags  # HF default 1, transferred to custom optimizer.
    assert next(field for field in fields(PSILoRATrainingArguments) if field.name == "max_grad_norm").default == 1.0
    if method == "lora_adamw":
        assert settings["learning_rate"] == 5e-4
        assert settings["optim"] == "adamw_torch"
        assert (settings["adam_beta1"], settings["adam_beta2"], settings["adam_epsilon"]) == (0.9, 0.99, 1e-8)
        assert settings["max_grad_norm"] == 1.0
    else:
        assert settings["learning_rate"] == 0.2
        assert settings["learning_rate_for_non_lora"] == 1e-4
        assert settings["momentum"] == 0.9
        assert settings["psilora_beta1"] == 0.0
        assert settings["psilora_beta2"] == (0.95 if method == "f_psilora_rfr" else 0.99)
        assert settings["psilora_damping"] == 1e-5
        assert settings["psilora_clip_norm_mode"] == "bf16_output"
        assert settings["psilora_momentum_rank_multiplier"] == 1e-10
        assert settings["psilora_lookahead_iters"] == 0
        assert settings["psilora_kfac_metric"] is True
        assert settings["psilora_metric_power"] == 0.5
        for part in ("update", "momentum", "metric"):
            assert settings[f"psilora_{part}_prox_reg"] == 1e-5
            assert settings[f"psilora_min_{part}_prox_reg"] == 1e-6
        assert settings["psilora_scale_prox_reg_with_lr"] is True
        assert settings["psilora_lowrank_diag_scale"] == 1.0
        assert settings["psilora_lowrank_power_mode"] == "additive"
        assert settings["psilora_metric_comm_mode"] == "auto"
        assert settings["psilora_compile_projection"] is False
        assert settings["psilora_no_lora_autograd_grads"] is False


@pytest.mark.parametrize("rank,multiplier", [(8, 0.5), (64, 0.0625)])
def test_fixed_metric_rank_is_really_initialized_on_cpu(rank, multiplier):
    torch.manual_seed(0)
    config = next(config for config in CONFIGS if config["rank"] == rank)
    args = _training_args(config, "f_psilora_rfr")
    hparams = resolve_psilora_hyperparams(args)
    assert hparams.metric_rank_multiplier == multiplier
    model = LoRALinear(in_features=80, out_features=96, rank=rank, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(), model_context=model, lr=args.learning_rate,
        metric_type=hparams.metric_type, metric_rank_multiplier=hparams.metric_rank_multiplier,
        momentum_rank_multiplier=hparams.momentum_rank_multiplier, lookahead_iters=hparams.lookahead_iters,
        betas=(hparams.beta1, hparams.beta2), damping=hparams.damping,
    )
    optimizer._init_buffers(model.lora_A, model.lora_B)
    assert optimizer.state[model.lora_A]["metric_A"].shape == (4, 80)
    assert optimizer.state[model.lora_B]["metric_A"].shape == (4, 96)
    assert optimizer.state[model.lora_A]["metric_B"].shape == (80, 4)
    assert optimizer.state[model.lora_B]["metric_B"].shape == (96, 4)
    assert all(tensor.device.type == "cpu" for tensor in (model.lora_A, model.lora_B))


def test_build_command_without_metric_rank_retains_one(tmp_path):
    args = parse_args(["--rank", "64"])
    assert args.metric_rank is None
    assert _flags(build_command(args, "f_psilora_rfr", tmp_path))["--psilora_metric_rank_multiplier"] == "1"
    assert method_specs(64)["f_psilora_rfr"].learning_rate == "0.2"


def test_dry_run_prints_all_commands_without_any_outputs(tmp_path, capsys, monkeypatch):
    def forbidden(*_args, **_kwargs):
        pytest.fail("dry-run must not invoke subprocess/provenance")
    monkeypatch.setattr(screen, "provenance", forbidden)
    monkeypatch.setattr(screen.subprocess, "run", forbidden)
    assert screen.main(["--dry-run", "--output-base", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    expected = []
    for path, config in zip(screen.DEFAULT_CONFIGS, CONFIGS):
        for method in METHODS:
            command = build_command(screen.config_args(config), method, tmp_path / config["output_root"] / method)
            expected.append(f"[{path.name}/{method}] {shlex.join(command)}")
    assert lines == expected
    assert len(lines) == 12
    assert not list(tmp_path.iterdir())


def test_launcher_continues_oom_retries_archives_and_skips_completed(tmp_path, monkeypatch, capsys, settings_by_case):
    calls = []
    monkeypatch.setattr(screen, "provenance", lambda: {"git_commit": "test"})

    def run(command, **kwargs):
        case = Path(_flags(command)["--output_dir"]).parent
        calls.append(case)
        if len(calls) == 1:
            kwargs["stderr"].write("ChildFailedError\nCUDA out of memory\n")
            return subprocess.CompletedProcess(command, 1)
        manifest = json.loads((case / "run_manifest.json").read_text())
        _write_case(tmp_path, manifest["benchmark_config"], manifest["method"], settings_by_case)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(screen.subprocess, "run", run)
    argv = ["--output-base", str(tmp_path)]
    assert screen.main(argv) == 1
    assert len(calls) == 12  # Not failfast, even after torchrun wraps OOM.
    first_case = calls[0]
    assert json.loads((first_case / "run_status.json").read_text())["status"] == "oom"
    assert _row(tmp_path)["status"] == "oom"
    (first_case / "stale-profile.txt").write_text("preserve me")
    assert screen.main(argv) == 0
    assert len(calls) == 13  # Eleven valid completed cases skipped; one retried.
    archives = list(first_case.parent.glob(first_case.name + ".previous.*"))
    assert len(archives) == 1
    assert (archives[0] / "stale-profile.txt").read_text() == "preserve me"
    assert "out of memory" in (archives[0] / "stderr.log").read_text()
    assert not (first_case / "stale-profile.txt").exists()
    assert screen.completed_run(first_case, CONFIGS[0])
    assert len([line for line in capsys.readouterr().out.splitlines() if "skipping completed" in line]) == 11


def test_report_all_missing_rows_and_public_fields(tmp_path):
    rows = report.load_screen(output_base=tmp_path)
    assert len(rows) == 12
    required = {
        "rank", "block_size", "metric_rank", "metric_rank_actual", "method", "seed", "num_gpus",
        "global_batch_size", "warmup_steps", "measured_steps", "expected_measured_steps", "status",
        "measurement_status", "measurement_warning", "config_path", "output_root", "validation_loss",
        "optimizer_storage_accounting", "training_settings", "trainable_parameter_dtypes", "shell_command",
        *report.RESOURCE_FIELDS,
    }
    for row in rows:
        assert required <= row.keys()
        assert row["status"] == row["measurement_status"] == "missing"
        assert row["measurement_warning"]
        assert row["measured_steps"] is None
        assert row["expected_measured_steps"] == 200
        assert row["metric_rank"] == 4
        assert row["metric_rank_actual"] == {"lora_adamw": None, "f_psilora_rf0": 0, "f_psilora_rfr": 4}[row["method"]]
        assert not row["eligible_for_comparison"]
        assert all(row[name] is None for name in report.RESOURCE_FIELDS)
    assert not list(tmp_path.iterdir())


def test_report_maxima_and_sequence_dependent_global_throughput(tmp_path, settings_by_case):
    for config in CONFIGS:
        for method in METHODS:
            _write_case(tmp_path, config, method, settings_by_case)
    rows = report.load_screen(output_base=tmp_path)
    assert len(rows) == 12
    for row in rows:
        assert row["status"] == "completed"
        assert row["measurement_status"] == "complete"
        assert row["eligible_for_comparison"]
        assert row["measurement_warning"] is None
        assert row["measured_steps"] == 200
        assert row["validation_loss"] == 2.5
        assert row["time_per_step_s"] == 4.0  # Max rank mean, not phase/runtime sum.
        assert row["tokens_per_second"] == row["global_batch_size"] * row["block_size"] / 4.0
        assert row["tokens_per_second"] == row["block_size"]  # Batch 4, not hardcoded 32.
        assert row["peak_allocated_gpu_bytes"] == 400
        assert row["peak_reserved_gpu_bytes"] == 800
        assert row["peak_allocated_including_warmup_gpu_bytes"] == 650
        assert row["peak_reserved_including_warmup_gpu_bytes"] == 1300
        assert row["optimizer_state_storage_bytes_per_device"] == 900
        assert row["optimizer_scratch_storage_bytes_per_device"] == 800
        assert row["optimizer_accounted_storage_bytes_per_device"] == 1100  # Not 900 + 800.
        assert row["optimizer_storage_accounting"] == OPTIMIZER_STORAGE_ACCOUNTING
        assert row["training_settings"] == settings_by_case[(row["rank"], row["block_size"], row["method"])]
        assert row["trainable_parameter_dtypes"] == ["torch.float32"]
        assert "not a guaranteed startup" in row["memory_scopes"]["including_warmup_scope"]
        assert OPTIMIZER_STORAGE_ACCOUNTING["excluded"] in row["measurement_limitations"]
        assert "--lora_rank " + str(row["rank"]) in row["shell_command"]


def test_report_uses_descriptor_aware_registered_storage(tmp_path, settings_by_case):
    torch.manual_seed(0)
    descriptor = DiagLowRankMetricPower(torch.randn(4, 80), diag=torch.ones(80), power=0.5)
    optimizer = SimpleNamespace(state={"metric": descriptor}, _scratch_buffers={"work": torch.ones(600)})
    storage = optimizer_storage_bytes(optimizer)
    assert storage["optimizer_state_storage_bytes"] > (4 * 80 + 80) * 4
    case = _write_case(tmp_path, CONFIGS[0], "f_psilora_rfr", settings_by_case)
    _mutate(case / "profile.rank0.json", lambda profile: profile["metrics"].update({
        name: {"max": value} for name, value in storage.items()
    }))
    row = _row(tmp_path, method="f_psilora_rfr")
    for name, value in storage.items():
        assert row[name + "_per_device"] == value
    assert "descriptor" in row["optimizer_storage_accounting"]["state"]


@pytest.mark.parametrize("problem,warning", [
    ("missing_rank", "Rank file set"), ("extra_rank", "Rank file set"),
    ("wrong_world", "world_size"), ("wrong_rank", "rank/world_size"),
    ("wrong_warmup", "measurement budget"), ("wrong_num_steps", "measurement budget"),
    ("partial_budget", "measurement budget"), ("nan_timing", "finite and positive"),
    ("zero_timing", "finite and positive"), ("infinite_loss", "eval_loss"), ("nan_loss", "eval_loss"),
    ("impossible_total", "accounted storage maximum"),
    ("fingerprint", "Manifest"), ("benchmark_config", "Manifest"), ("method", "Manifest"),
    ("malformed_profile", "profile.rank0.json"), ("malformed_status", "run_status.json"),
])
def test_bad_artifact_isolated_and_excluded(tmp_path, settings_by_case, problem, warning):
    case = _write_case(tmp_path, CONFIGS[0], "lora_adamw", settings_by_case)
    path = case / "profile.rank0.json"
    if problem == "missing_rank":
        (case / "profile.rank3.json").unlink()
    elif problem == "extra_rank":
        _write_json(case / "profile.rank4.json", {})
    elif problem == "malformed_profile":
        path.write_text("{broken")
    elif problem == "malformed_status":
        (case / "run_status.json").write_text("not json")
    elif problem in ("fingerprint", "benchmark_config", "method"):
        field = "config_fingerprint" if problem == "fingerprint" else problem
        _mutate(case / "run_manifest.json", lambda manifest: manifest.update({field: "wrong"}))
    elif problem in ("infinite_loss", "nan_loss"):
        _mutate(case / "trainer" / "all_results.json", lambda results: results.update(
            eval_loss=float("inf") if problem == "infinite_loss" else float("nan")
        ))
    elif problem == "impossible_total":
        _mutate(path, lambda profile: profile["metrics"]["optimizer_accounted_storage_bytes"].update(max=10))
    elif problem in ("nan_timing", "zero_timing"):
        _mutate(path, lambda profile: profile["timings"]["wall_time_s"].update(
            mean=float("nan") if problem == "nan_timing" else 0
        ))
    else:
        field, value = {
            "wrong_world": ("world_size", 2), "wrong_rank": ("rank", 1),
            "wrong_warmup": ("warmup_steps", 49), "wrong_num_steps": ("num_steps", 251),
            "partial_budget": ("num_measured_steps", 17),
        }[problem]
        _mutate(path, lambda profile: profile.update({field: value}))
    # A corrupt case must not hide a valid unrelated case or absent rows.
    _write_case(tmp_path, CONFIGS[1], "f_psilora_rfr", settings_by_case)
    rows = report.load_screen(output_base=tmp_path)
    row = _row(tmp_path)
    assert len(rows) == 12
    assert row["status"] == "incomplete"
    assert not row["eligible_for_comparison"]
    assert warning in row["measurement_warning"]
    assert all(row[name] is None for name in report.RESOURCE_FIELDS)
    assert _row(tmp_path, CONFIGS[1], "f_psilora_rfr")["eligible_for_comparison"]


@pytest.mark.parametrize("field,value", [
    ("lora_rank", 64), ("lora_alpha", 16), ("per_device_train_batch_size", 2),
    ("gradient_accumulation_steps", 2), ("gradient_checkpointing", False),
    ("global_batch_size", 32), ("psilora_metric_rank_multiplier", 1.0),
    ("psilora_precondition_frequency", 10), ("psilora_metric_type", "diagonal"),
])
def test_training_metadata_must_match_effective_screen_config(tmp_path, settings_by_case, field, value):
    case = _write_case(tmp_path, CONFIGS[0], "f_psilora_rfr", settings_by_case)
    _mutate(case / "profile.rank2.json", lambda profile: profile["metadata"]["training_settings"].update({field: value}))
    row = _row(tmp_path, method="f_psilora_rfr")
    assert row["status"] == "incomplete"
    assert row["measurement_status"] == "invalid"
    assert field in row["measurement_warning"]
    assert row["time_per_step_s"] is None
    assert not row["eligible_for_comparison"]


def test_old_accounting_is_not_replaced_by_legacy_tensor_counter(tmp_path, settings_by_case):
    case = _write_case(tmp_path, CONFIGS[0], "lora_adamw", settings_by_case)
    for rank in range(4):
        def old(profile):
            profile["schema_version"] = 2
            profile["metadata"].pop("optimizer_storage_accounting")
            profile["metrics"] = {"optimizer_state_tensor_bytes": {"max": 999999}}
            for name in report.MEMORY_FIELDS.values():
                if "including_warmup" in name:
                    profile["memory"].pop(name)
        _mutate(case / f"profile.rank{rank}.json", old)
    row = _row(tmp_path)
    assert row["measurement_status"] == "incomplete_accounting"
    assert not row["eligible_for_comparison"]
    assert "legacy tensor bytes" in row["measurement_warning"]
    for field in report.STORAGE_FIELDS:
        assert row[field] is None
    assert row["peak_allocated_including_warmup_gpu_bytes"] is None
    assert row["peak_reserved_including_warmup_gpu_bytes"] is None
    assert row["optimizer_storage_accounting"] is None
    assert row["measurement_limitations"]


def test_old_profile_without_new_metadata_remains_incomplete_accounting(tmp_path, settings_by_case):
    case = _write_case(tmp_path, CONFIGS[0], "lora_adamw", settings_by_case)
    for rank in range(4):
        def old(profile):
            profile.update(schema_version=2, metadata={})
            profile["metrics"] = {"optimizer_state_tensor_bytes": {"max": 999999}}
        _mutate(case / f"profile.rank{rank}.json", old)
    row = _row(tmp_path)
    assert row["measurement_status"] == "incomplete_accounting"
    assert row["status"] == "incomplete"
    assert row["training_settings"] is None
    assert not row["eligible_for_comparison"]
    assert all(row[field] is None for field in report.STORAGE_FIELDS)


@pytest.mark.parametrize("field,value", [
    ("optimizer_accounted_storage_bytes", None), ("optimizer_scratch_storage_bytes", float("inf")),
    ("optimizer_state_storage_bytes", -1),
])
def test_missing_or_invalid_new_counter_is_never_zero(tmp_path, settings_by_case, field, value):
    case = _write_case(tmp_path, CONFIGS[0], "lora_adamw", settings_by_case)
    _mutate(case / "profile.rank1.json", lambda profile: profile["metrics"].update({field: {"max": value}}))
    row = _row(tmp_path)
    assert row[field + "_per_device"] is None
    assert row["measurement_status"] == "incomplete_accounting"
    assert not row["eligible_for_comparison"]
    assert field in row["measurement_warning"]


@pytest.mark.parametrize("change", ["unknown_version", "missing_definition", "different_definition"])
def test_accounting_definition_must_be_supported_and_rank_consistent(tmp_path, settings_by_case, change):
    case = _write_case(tmp_path, CONFIGS[0], "lora_adamw", settings_by_case)
    def mutate(profile):
        definition = profile["metadata"]["optimizer_storage_accounting"]
        if change == "unknown_version":
            definition["version"] = 99
        elif change == "missing_definition":
            definition.pop("state")
        else:
            definition["state"] = "Different accounting semantics"
    _mutate(case / "profile.rank1.json", mutate)
    row = _row(tmp_path)
    assert row["measurement_status"] == "incomplete_accounting"
    assert not row["eligible_for_comparison"]
    assert all(row[field] is None for field in report.STORAGE_FIELDS)
    assert "accounting" in row["measurement_warning"]


def test_missing_training_memory_measurement_is_not_zero(tmp_path, settings_by_case):
    case = _write_case(tmp_path, CONFIGS[0], "lora_adamw", settings_by_case)
    _mutate(case / "profile.rank3.json", lambda profile: profile["memory"].pop("max_cuda_peak_reserved_including_warmup_bytes"))
    row = _row(tmp_path)
    assert row["peak_reserved_including_warmup_gpu_bytes"] is None
    assert row["measurement_status"] == "incomplete_accounting"
    assert not row["eligible_for_comparison"]


@pytest.mark.parametrize("status", ["failed", "oom", "running", "incomplete"])
@pytest.mark.parametrize("measured", [17, 200])
def test_partial_budget_keeps_status_and_final_validation_only(tmp_path, settings_by_case, status, measured):
    _write_case(tmp_path, CONFIGS[0], "lora_adamw", settings_by_case, status=status, measured=measured)
    row = _row(tmp_path)
    assert row["status"] == status
    assert row["measured_steps"] == measured
    assert row["expected_measured_steps"] == 200
    assert row["validation_loss"] == 2.5
    assert not row["eligible_for_comparison"]
    assert all(row[name] is None for name in report.RESOURCE_FIELDS)


def test_absent_status_needs_unambiguous_complete_artifacts(tmp_path, settings_by_case):
    case = _write_case(tmp_path, CONFIGS[0], "lora_adamw", settings_by_case)
    (case / "run_status.json").unlink()
    row = _row(tmp_path)
    assert row["status"] == "completed"
    assert row["eligible_for_comparison"]
    assert "run_status.json is absent" in row["measurement_warning"]
    (case / "profile.rank3.json").unlink()
    row = _row(tmp_path)
    assert row["status"] == "incomplete"
    assert row["time_per_step_s"] is None
    assert row["measured_steps"] is None


def test_oom_log_tail_without_status_overrides_even_full_artifacts(tmp_path, settings_by_case):
    case = _write_case(tmp_path, CONFIGS[0], "lora_adamw", settings_by_case)
    (case / "run_status.json").unlink()
    (case / "stderr.log").write_text("x" * 70000 + "\nChildFailedError: OutOfMemoryError\n")
    row = _row(tmp_path)
    assert row["status"] == "oom"
    assert row["validation_loss"] == 2.5
    assert row["time_per_step_s"] is None
    assert not row["eligible_for_comparison"]


@pytest.mark.parametrize("artifact", ["run_manifest.json", "run_status.json", "profile.rank0.json"])
def test_wrong_json_shapes_do_not_crash_screen(tmp_path, settings_by_case, artifact):
    case = _write_case(tmp_path, CONFIGS[0], "lora_adamw", settings_by_case)
    _write_json(case / artifact, ["not", "an", "object"])
    rows = report.load_screen(output_base=tmp_path)
    assert len(rows) == 12
    assert not _row(tmp_path)["eligible_for_comparison"]
    assert _row(tmp_path)["measurement_warning"]


def test_malformed_nested_profile_preserves_log_detected_oom(tmp_path, settings_by_case):
    case = _write_case(tmp_path, CONFIGS[0], "lora_adamw", settings_by_case)
    (case / "run_status.json").unlink()
    (case / "stderr.log").write_text("CUDA error: out of memory\n")
    _mutate(case / "profile.rank0.json", lambda profile: profile.update(timings=[]))
    row = _row(tmp_path)
    assert row["status"] == "oom"
    assert row["validation_loss"] == 2.5
    assert not row["eligible_for_comparison"]
    assert row["measurement_status"] == "invalid"
    assert row["measurement_warning"]


def test_report_rows_are_json_safe_even_when_bad_metadata_contains_nan(tmp_path, settings_by_case):
    case = _write_case(tmp_path, CONFIGS[0], "lora_adamw", settings_by_case)
    _mutate(case / "profile.rank0.json", lambda profile: profile["metadata"].update(trainable_parameter_dtypes=[float("nan")]))
    rows = report.load_screen(output_base=tmp_path)
    json.dumps(rows, allow_nan=False)
    assert not _row(tmp_path)["eligible_for_comparison"]


def test_invalid_config_errors_propagate(tmp_path):
    config = copy.deepcopy(CONFIGS[0])
    config["lora_alpha"] = 16
    path = tmp_path / "invalid.json"
    _write_json(path, config)
    with pytest.raises(ValueError, match="lora_alpha"):
        report.load_screen([path], tmp_path)
    with pytest.raises(ValueError, match="own output root"):
        report.load_screen([screen.DEFAULT_CONFIGS[0]] * 2, tmp_path)


def test_report_cli_and_namespace_import_are_stdlib_only(tmp_path):
    script = Path(report.__file__)
    result = subprocess.run(
        [sys.executable, "-S", str(script), "--output-base", str(tmp_path)],
        capture_output=True, text=True, check=True,
    )
    assert len(json.loads(result.stdout)) == 12
    imported = subprocess.run(
        [sys.executable, "-S", "-c", "from scripts.qwen_resource_screen_report import load_screen; print(callable(load_screen))"],
        cwd=screen.REPO_ROOT, capture_output=True, text=True, check=True,
    )
    assert imported.stdout.strip() == "True"
    assert not list(tmp_path.iterdir())