
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_profile_benchmark.py"


def _load_profile_benchmark_module():
    module_name = "tests_run_profile_benchmark_module"
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_profile_benchmark_dry_run_matrix_and_step_settings() -> None:
    warmup_steps = 2
    measured_steps = 3
    total_steps = warmup_steps + measured_steps

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--dry-run",
            "--seed",
            "99",
            "--warmup-steps",
            str(warmup_steps),
            "--measured-steps",
            str(measured_steps),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    assert len(lines) == 20

    expected_labels = {
        "[toy:full]",
        "[toy:lora]",
        "[toy:svdlora]",
        "[toy:svdlora_randomized]",
        "[toy:svdlora_lanczos]",
        "[toy:psilora]",
        "[toy:psilora_async]",
        "[toy:scaled_psilora]",
        "[toy:scaled_psilora_async]",
        "[toy:f3_psilora]",
        "[hf_glue:full]",
        "[hf_glue:lora]",
        "[hf_glue:svdlora]",
        "[hf_glue:svdlora_randomized]",
        "[hf_glue:svdlora_lanczos]",
        "[hf_glue:psilora]",
        "[hf_glue:psilora_async]",
        "[hf_glue:scaled_psilora]",
        "[hf_glue:scaled_psilora_async]",
        "[hf_glue:f3_psilora]",
    }

    found_labels = {line.split(" ", 1)[0] for line in lines}
    assert found_labels == expected_labels

    for line in lines:
        if line.startswith("[toy:"):
            assert "seed=99" in line
            assert f"profile.warmup_steps={warmup_steps}" in line
            assert f"task.default_hyperparams.in_features={64 * total_steps}" in line
        if line.startswith("[hf_glue:"):
            assert "--profile_warmup_steps 2" in line
            assert "--max_steps 5" in line
            assert "--seed 99" in line
        if line.startswith("[toy:svdlora_randomized]"):
            assert "svdlora_projection_backend=randomized" in line
        if line.startswith("[toy:svdlora_lanczos]"):
            assert "svdlora_projection_backend=lanczos" in line
        if line.startswith("[hf_glue:svdlora_randomized]"):
            assert "--svdlora_projection_backend randomized" in line
        if line.startswith("[hf_glue:svdlora_lanczos]"):
            assert "--svdlora_projection_backend lanczos" in line
        if line.startswith("[hf_glue:psilora_async]"):
            assert "--adapter_optimizer psilora_async" in line
        if line.startswith("[hf_glue:scaled_psilora_async]"):
            assert "--adapter_optimizer scaled_psilora_async" in line
            assert "--psilora_kfac_metric true" in line
        if line.startswith("[toy:f3_psilora]"):
            assert "optimizer=f3_psilora" in line
            assert "psilora_betas=[0.9,0.99]" in line
        if line.startswith("[hf_glue:f3_psilora]"):
            assert "--adapter_optimizer f3_psilora" in line
            assert "--psilora_lookahead_iters 0" in line


def test_run_case_falls_back_to_regex_when_profile_has_no_structured_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    benchmark = _load_profile_benchmark_module()
    case_dir = tmp_path / "toy" / "scaled_psilora"
    case_dir.mkdir(parents=True, exist_ok=True)

    (case_dir / "profile.json").write_text(json.dumps({"timings": {}, "memory": {}, "steps": []}), encoding="utf-8")
    (case_dir / "profile.csv").write_text("step_index\n0\n", encoding="utf-8")

    def _fake_subprocess_run(*args, **kwargs):
        return subprocess.CompletedProcess(
            args=kwargs.get("args", []),
            returncode=0,
            stdout="Fallback SGD step on self.lora",
            stderr="",
        )

    monkeypatch.setattr(benchmark.subprocess, "run", _fake_subprocess_run)

    case = benchmark.BenchmarkCase(
        suite="toy",
        method="scaled_psilora",
        command=["python", "-m", "src.run"],
        case_dir=case_dir,
    )
    report = benchmark.run_case(
        case,
        fallback_pattern=benchmark.re.compile(benchmark.DEFAULT_FALLBACK_PATTERN, flags=benchmark.re.IGNORECASE),
    )

    assert report["status"] == "failed"
    assert report["fallback_regex_count"] == 1
    assert "fallback_regex_count=1" in report["failures"]


def test_profile_benchmark_dry_run_accepts_method_filter_and_custom_pattern() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--dry-run",
            "--methods",
            "psilora,scaled_psilora",
            "--fallback-pattern",
            "fallback .* step",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )

    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    assert len(lines) == 4
    assert {line.split(" ", 1)[0] for line in lines} == {
        "[toy:psilora]",
        "[toy:scaled_psilora]",
        "[hf_glue:psilora]",
        "[hf_glue:scaled_psilora]",
    }


def test_validate_hf_cache_env_paths_reports_invalid_directory_binding(tmp_path: Path) -> None:
    benchmark = _load_profile_benchmark_module()
    not_a_directory = tmp_path / "hf_cache_file"
    not_a_directory.write_text("x", encoding="utf-8")

    env = {
        "HF_HOME": str(not_a_directory),
        "HF_DATASETS_CACHE": str(tmp_path / "datasets_cache"),
        "TRANSFORMERS_CACHE": str(tmp_path / "transformers_cache"),
    }
    errors = benchmark.validate_hf_cache_env_paths(env)

    assert len(errors) == 1
    assert "HF_HOME=" in errors[0]
    assert "not a directory" in errors[0]


def test_main_fails_fast_when_hf_cache_preflight_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    benchmark = _load_profile_benchmark_module()

    args = types.SimpleNamespace(
        fallback_pattern=benchmark.DEFAULT_FALLBACK_PATTERN,
        dry_run=False,
        baseline_root=None,
    )
    monkeypatch.setattr(benchmark, "parse_args", lambda: args)
    monkeypatch.setattr(
        benchmark,
        "validate_hf_cache_env_paths",
        lambda env=None: ["HF_HOME=/read-only/cache (directory is not writable)"],
    )
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    exit_code = benchmark.main()
    captured = capsys.readouterr()

    assert exit_code == 2
    assert "HF cache preflight failed:" in captured.err
    assert "HF_HOME=/read-only/cache (directory is not writable)" in captured.err
    assert "does not override inherited HF cache env vars" in captured.err


def test_write_aggregate_reports_emits_markdown_with_baseline_deltas(tmp_path: Path) -> None:
    benchmark = _load_profile_benchmark_module()
    output_root = tmp_path / "after"
    baseline_root = tmp_path / "before"

    case_reports = [
        {
            "suite": "toy",
            "method": "psilora",
            "device": "cpu",
            "status": "ok",
            "failures": [],
            "returncode": 0,
            "stdout": "toy/psilora/stdout.log",
            "stderr": "toy/psilora/stderr.log",
            "profile_json": "toy/psilora/profile.json",
            "profile_csv": "toy/psilora/profile.csv",
            "fallback_regex_count": 0,
            "mean_step_time_s": 1.5,
            "max_cuda_peak_allocated_bytes": 192,
            "max_cuda_peak_reserved_bytes": 320,
            "command": "python -m src.run method=lora optimizer=psilora",
        }
    ]
    baseline_report = {
        "cases": [
            {
                "suite": "toy",
                "method": "psilora",
                "status": "ok",
                "mean_step_time_s": 1.0,
                "max_cuda_peak_allocated_bytes": 128,
                "max_cuda_peak_reserved_bytes": 240,
            }
        ]
    }
    run_metadata = {
        "seed": 1234,
        "warmup_steps": 0,
        "measured_steps": 1,
        "trace_steps": 0,
        "methods": ["psilora", "scaled_psilora"],
        "fallback_pattern": benchmark.DEFAULT_FALLBACK_PATTERN,
        "invocation": "python scripts/run_profile_benchmark.py --methods psilora,scaled_psilora",
    }

    benchmark.write_aggregate_reports(
        output_root,
        case_reports,
        run_metadata=run_metadata,
        baseline_root=baseline_root,
        baseline_report=baseline_report,
    )

    report_path = output_root / "report.md"
    assert report_path.exists()
    report_text = report_path.read_text(encoding="utf-8")

    assert "# Runtime Profile Benchmark Report" in report_text
    assert "## Run Metadata" in report_text
    assert "## Baseline Comparison" in report_text
    assert "| toy | psilora | ok -> ok | +0.500000 | +50.00% | +64 | +80 |" in report_text
    assert "`toy:psilora`" in report_text
