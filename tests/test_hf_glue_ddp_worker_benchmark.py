import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "benchmark_hf_glue_ddp_workers.py"


def _load_module():
    module_name = "tests_benchmark_hf_glue_ddp_workers_module"
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _make_args(**overrides):
    defaults = dict(
        task_name="mnli",
        nproc_per_node=2,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=1,
        max_steps=10,
        seed=1234,
        output_file=Path("output/hf_glue_ddp_workers/report.json"),
        model_name_or_path="roberta-base",
        target_modules="query,value",
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_parse_methods_deduplicates_and_preserves_order() -> None:
    bench = _load_module()
    parsed = bench._parse_methods("scaled_psilora,scaled_psilora_async,scaled_psilora")
    assert parsed == ["scaled_psilora", "scaled_psilora_async"]


def test_parse_methods_rejects_unknown() -> None:
    bench = _load_module()
    with pytest.raises(ValueError, match="Unsupported methods"):
        bench._parse_methods("scaled_psilora,unknown")


def test_parse_workers_deduplicates_and_validates() -> None:
    bench = _load_module()
    assert bench._parse_workers("2,4,2,8") == [2, 4, 8]
    with pytest.raises(ValueError, match="must be >= 0"):
        bench._parse_workers("2,-1")


def test_build_case_command_contains_ddp_worker_and_method_flags(tmp_path: Path) -> None:
    bench = _load_module()
    args = _make_args()
    command = bench._build_case_command(
        method="scaled_psilora_async",
        workers=4,
        output_dir=tmp_path / "run",
        args=args,
    )
    rendered = " ".join(command)
    assert command[:4] == ["torchrun", "--standalone", "--nproc_per_node", "2"]
    assert "--task_name mnli" in rendered
    assert "--dataloader_num_workers 4" in rendered
    assert "--gradient_accumulation_steps 1" in rendered
    assert "--adapter_optimizer scaled_psilora_async" in rendered


def test_compute_speedups_by_worker_reports_expected_ratios() -> None:
    bench = _load_module()
    speedups = bench._compute_speedups_by_worker(
        [
            {"workers": 2, "method": "scaled_psilora", "train_steps_per_second": 10.0, "train_runtime": 1.0},
            {"workers": 2, "method": "scaled_psilora_async", "train_steps_per_second": 15.0, "train_runtime": 1.0},
            {"workers": 4, "method": "scaled_psilora", "train_steps_per_second": 20.0, "train_runtime": 1.0},
            {"workers": 4, "method": "scaled_psilora_async", "train_steps_per_second": 10.0, "train_runtime": 1.0},
        ]
    )
    assert speedups["2"]["async_vs_sync_speedup"] == pytest.approx(1.5)
    assert speedups["4"]["async_vs_sync_speedup"] == pytest.approx(0.5)


def test_build_markdown_report_includes_speedup_table() -> None:
    bench = _load_module()
    report = {
        "status": "ok",
        "command": "python scripts/benchmark_hf_glue_ddp_workers.py ...",
        "config": {
            "task_name": "mnli",
            "methods": ["scaled_psilora", "scaled_psilora_async"],
            "workers": [2, 4, 8],
            "nproc_per_node": 2,
            "effective_batch_size": 16,
            "max_steps": 50,
            "seed": 1234,
        },
        "cases": [
            {
                "workers": 2,
                "method": "scaled_psilora",
                "train_steps_per_second": 10.0,
                "train_runtime": 1.0,
                "output_dir": "output/a",
            }
        ],
        "speedups_by_worker": {
            "2": {
                "sync_method": "scaled_psilora",
                "async_method": "scaled_psilora_async",
                "sync_train_steps_per_second": 10.0,
                "async_train_steps_per_second": 12.0,
                "async_vs_sync_speedup": 1.2,
            }
        },
    }
    markdown = bench._build_markdown_report(report)
    assert "# HF GLUE DDP Worker Sweep Report" in markdown
    assert "| Workers | Sync Method | Async Method |" in markdown
    assert "1.200x" in markdown


def test_run_case_fails_fast_on_nonzero_returncode(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    bench = _load_module()

    def _fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args=kwargs.get("args", []), returncode=2, stdout="x", stderr="err")

    monkeypatch.setattr(bench.subprocess, "run", _fake_run)
    case = bench.BenchmarkCase(
        method="scaled_psilora",
        workers=2,
        output_dir=tmp_path / "case",
        command=["torchrun", "src/run_glue.py"],
    )
    with pytest.raises(RuntimeError, match="Case failed"):
        bench._run_case(case)


def test_run_case_fails_fast_when_metrics_artifacts_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bench = _load_module()

    def _fake_run(*args, **kwargs):
        return subprocess.CompletedProcess(args=kwargs.get("args", []), returncode=0, stdout="", stderr="")

    monkeypatch.setattr(bench.subprocess, "run", _fake_run)
    case = bench.BenchmarkCase(
        method="scaled_psilora_async",
        workers=8,
        output_dir=tmp_path / "case",
        command=["torchrun", "src/run_glue.py"],
    )
    with pytest.raises(RuntimeError, match="Missing expected artifact"):
        bench._run_case(case)
