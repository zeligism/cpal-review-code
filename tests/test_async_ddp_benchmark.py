import importlib.util
import sys
from pathlib import Path

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "benchmark_async_ddp.py"


def _load_async_ddp_module():
    module_name = "tests_benchmark_async_ddp_module"
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _make_method_reports(*, delta: float, sync_sps: float = 100.0, async_sps: float = 80.0):
    sync_tensor = torch.tensor([1.0, 2.0], dtype=torch.float64)
    async_tensor = torch.tensor([1.0 + delta, 2.0 - delta], dtype=torch.float64)
    return {
        "psilora": {
            "rank0_lora_weights": {"layer.lora_A": sync_tensor},
            "global_samples_per_s": sync_sps,
            "step_time_s": {"mean": 1.0},
        },
        "psilora_async": {
            "rank0_lora_weights": {"layer.lora_A": async_tensor},
            "global_samples_per_s": async_sps,
            "step_time_s": {"mean": 1.2},
        },
    }


def test_parse_methods_deduplicates_in_order() -> None:
    bench = _load_async_ddp_module()
    parsed = bench._parse_methods("psilora, psilora ,scaled_psilora")
    assert parsed == ["psilora", "scaled_psilora"]


def test_parse_methods_rejects_unknown() -> None:
    bench = _load_async_ddp_module()
    with pytest.raises(ValueError, match="Unsupported methods"):
        bench._parse_methods("psilora,unknown")


def test_parse_pairs_accepts_valid_entries_and_rejects_invalid_entries() -> None:
    bench = _load_async_ddp_module()
    assert bench._parse_pairs("") == []
    assert bench._parse_pairs("psilora:psilora_async") == [("psilora", "psilora_async")]
    with pytest.raises(ValueError, match="Invalid pair"):
        bench._parse_pairs("psilora->psilora_async")
    with pytest.raises(ValueError, match="Unsupported parity pair"):
        bench._parse_pairs("psilora:unknown")


def test_parse_args_accepts_reduce_scatter_metric_comm_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    bench = _load_async_ddp_module()
    monkeypatch.setattr(sys, "argv", ["benchmark_async_ddp.py", "--metric-comm-mode", "reduce_scatter"])

    args = bench.parse_args()

    assert args.metric_comm_mode == "reduce_scatter"


def test_compute_pair_parity_reports_expected_values() -> None:
    bench = _load_async_ddp_module()
    sync_state = {"w": torch.tensor([1.0, 2.0], dtype=torch.float64)}
    async_state = {"w": torch.tensor([1.0, 2.5], dtype=torch.float64)}
    parity = bench._compute_pair_parity(sync_state, async_state)
    assert parity["max_absolute_delta"] == pytest.approx(0.5)
    assert parity["max_relative_delta"] == pytest.approx(0.5 / (5.0**0.5))


def test_pair_report_passes_under_threshold_even_if_async_is_slower() -> None:
    bench = _load_async_ddp_module()
    method_reports = _make_method_reports(delta=1e-8, sync_sps=100.0, async_sps=70.0)
    pair = bench._evaluate_pair_report(
        sync_method="psilora",
        async_method="psilora_async",
        method_reports=method_reports,
        rel_threshold=1e-4,
        abs_threshold=1e-6,
    )
    assert pair["pass"] is True
    assert pair["async_vs_sync_speedup"] == pytest.approx(0.7)
    assert pair["throughput_report_only"] is True


def test_parity_pair_failures_drive_failed_status() -> None:
    bench = _load_async_ddp_module()
    method_reports = _make_method_reports(delta=1e-2, sync_sps=100.0, async_sps=120.0)
    parity_report, failed_pairs, skipped_pairs = bench._evaluate_parity_pairs(
        method_reports=method_reports,
        parity_pairs=[("psilora", "psilora_async")],
        rel_threshold=1e-4,
        abs_threshold=1e-6,
    )
    assert skipped_pairs == []
    assert failed_pairs == ["psilora:psilora_async"]
    assert parity_report["psilora:psilora_async"]["pass"] is False
    assert bench._compute_benchmark_status(failed_pairs) == "failed_parity"


def test_throughput_is_report_only_and_does_not_fail_when_parity_passes() -> None:
    bench = _load_async_ddp_module()
    method_reports = _make_method_reports(delta=0.0, sync_sps=100.0, async_sps=30.0)
    parity_report, failed_pairs, skipped_pairs = bench._evaluate_parity_pairs(
        method_reports=method_reports,
        parity_pairs=[("psilora", "psilora_async")],
        rel_threshold=1e-4,
        abs_threshold=1e-6,
    )
    pair = parity_report["psilora:psilora_async"]
    assert skipped_pairs == []
    assert pair["pass"] is True
    assert pair["async_vs_sync_speedup"] < 1.0
    assert failed_pairs == []
    assert bench._compute_benchmark_status(failed_pairs) == "ok"


def test_markdown_helpers_use_default_path_and_include_parity_summary(tmp_path: Path) -> None:
    bench = _load_async_ddp_module()
    output_file = tmp_path / "custom_output.json"
    markdown_file = bench._default_markdown_output_file(output_file)
    assert markdown_file == tmp_path / "report.md"

    report = {
        "status": "ok",
        "command": "torchrun --standalone ...",
        "world_size": 2,
        "device": "cpu",
        "is_distributed": True,
        "seed": 1234,
        "methods": {
            "psilora": {
                "step_time_s": {"mean": 1.0},
                "global_samples_per_s": 100.0,
                "max_rank_lora_delta": 0.0,
            }
        },
        "parity": {
            "psilora:psilora_async": {
                "pass": True,
                "max_relative_delta": 0.0,
                "max_absolute_delta": 0.0,
                "async_vs_sync_speedup": 0.8,
            }
        },
        "parity_failed_pairs": [],
        "parity_skipped_pairs": [],
        "config": {"parity_rel_threshold": 1e-4, "parity_abs_threshold": 1e-6},
    }
    markdown_text = bench._build_markdown_report(report)
    assert "# Async DDP Benchmark Report" in markdown_text
    assert "Throughput fields are informational only and do not affect pass/fail." in markdown_text
    assert "psilora:psilora_async" in markdown_text
