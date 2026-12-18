import importlib.util
import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "benchmark_hook_vs_lora_grad_stats.py"


def _load_module():
    module_name = "tests_benchmark_hook_vs_grad_stats_module"
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_default_markdown_output_file_is_sibling_report_md(tmp_path: Path) -> None:
    bench = _load_module()
    output_file = tmp_path / "custom_name.json"
    markdown_path = bench._default_markdown_output_file(output_file)
    assert markdown_path == tmp_path / "report.md"


def test_build_markdown_report_includes_overhead_lines() -> None:
    bench = _load_module()
    report = {
        "status": "ok",
        "command": "python scripts/benchmark_hook_vs_lora_grad_stats.py ...",
        "seed": 1234,
        "config": {
            "device": "cpu",
            "batch_size": 8,
            "in_features": 16,
            "hidden_features": 16,
            "out_features": 16,
            "depth": 2,
            "rank": 2,
            "warmup_steps": 0,
            "measured_steps": 1,
        },
        "modes": {
            "hook_factors": {
                "backward_time_s": {"mean": 0.2},
                "stats_time_s": {"mean": 0.3},
                "step_time_s": {"mean": 0.6},
            },
            "lora_grad_stats": {
                "backward_time_s": {"mean": 0.1},
                "stats_time_s": {"mean": 0.01},
                "step_time_s": {"mean": 0.2},
            },
        },
        "deltas": {
            "backward_time_overhead_pct_hook_vs_grad": 100.0,
            "step_time_overhead_pct_hook_vs_grad": 200.0,
        },
    }
    markdown = bench._build_markdown_report(report)
    assert "# Hook vs LoRA Grad Stats Benchmark" in markdown
    assert "Backward overhead (hook vs grad): `100.00%`" in markdown
    assert "Step overhead (hook vs grad): `200.00%`" in markdown


def test_script_writes_json_and_markdown_with_expected_fields(tmp_path: Path) -> None:
    output_file = tmp_path / "report.json"
    markdown_file = tmp_path / "report.md"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--device",
            "cpu",
            "--warmup-steps",
            "0",
            "--measured-steps",
            "1",
            "--batch-size",
            "4",
            "--in-features",
            "16",
            "--hidden-features",
            "16",
            "--out-features",
            "16",
            "--depth",
            "2",
            "--rank",
            "2",
            "--output-file",
            str(output_file),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Hook-vs-grad stats benchmark complete" in completed.stdout
    assert output_file.exists()
    assert markdown_file.exists()

    payload = json.loads(output_file.read_text(encoding="utf-8"))
    assert payload["benchmark"] == "hook_vs_lora_grad_stats"
    assert payload["status"] == "ok"
    assert "backward_time_overhead_pct_hook_vs_grad" in payload["deltas"]
    assert "step_time_overhead_pct_hook_vs_grad" in payload["deltas"]
    assert payload["artifacts"]["json"] == str(output_file)
    assert payload["artifacts"]["markdown"] == str(markdown_file)
