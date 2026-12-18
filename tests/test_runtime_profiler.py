
import json
from unittest.mock import patch

import pytest

pytest.importorskip("torch")
import torch

from runtime_profiler import RuntimeProfiler, RuntimeProfilerConfig


def test_runtime_profiler_emits_expected_schema(tmp_path) -> None:
    output_file = tmp_path / "profile.json"
    csv_file = tmp_path / "profile.csv"

    profiler = RuntimeProfiler(
        RuntimeProfilerConfig(
            enabled=True,
            output_file=str(output_file),
            csv_output_file=str(csv_file),
            warmup_steps=1,
            trace_steps=0,
            profile_name="unit_check",
        )
    )

    profiler.start()
    profiler.start_step(global_step=0)
    profiler.record_phase_time("forward", 0.01)
    profiler.record_phase_time("backward", 0.02)
    profiler.record_phase_time("optimizer", 0.03)
    profiler.record_step_metrics({"projection_time_s": 0.04, "metric_time_s": 0.06})
    profiler.end_step()
    profiler.start_step(global_step=1)
    profiler.record_phase_time("forward", 0.11)
    profiler.record_phase_time("backward", 0.12)
    profiler.record_phase_time("optimizer", 0.13)
    profiler.record_step_metrics({"projection_time_s": 0.14, "metric_time_s": 0.16})
    profiler.end_step()

    report = profiler.finalize()

    assert output_file.exists()
    assert csv_file.exists()

    loaded = json.loads(output_file.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == 3
    assert loaded["num_steps"] == 2
    assert loaded["num_measured_steps"] == 1

    for timing_key in (
        "wall_time_s",
        "forward_time_s",
        "backward_time_s",
        "optimizer_time_s",
        "projection_metric_time_s",
    ):
        timing_stats = loaded["timings"][timing_key]
        for stat_key in ("sum", "mean", "min", "max"):
            assert isinstance(timing_stats[stat_key], float)

    assert loaded["timings"]["forward_time_s"]["mean"] == pytest.approx(0.11)
    assert loaded["timings"]["backward_time_s"]["mean"] == pytest.approx(0.12)
    assert loaded["timings"]["optimizer_time_s"]["mean"] == pytest.approx(0.13)
    assert loaded["timings"]["projection_metric_time_s"]["mean"] == pytest.approx(0.30)

    memory = loaded["memory"]
    assert isinstance(memory["max_cuda_peak_allocated_bytes"], int)
    assert isinstance(memory["max_cuda_peak_reserved_bytes"], int)

    measured_step = loaded["steps"][1]
    assert measured_step["forward_time_s"] == pytest.approx(0.11)
    assert measured_step["backward_time_s"] == pytest.approx(0.12)
    assert measured_step["optimizer_time_s"] == pytest.approx(0.13)
    assert measured_step["projection_metric_time_s"] == pytest.approx(0.30)

    assert report["profile_name"] == "unit_check"


def test_runtime_profiler_synchronizes_and_resets_at_measured_boundary(tmp_path) -> None:
    profiler = RuntimeProfiler(
        RuntimeProfilerConfig(enabled=True, output_file=str(tmp_path / "profile.json"), warmup_steps=1)
    )

    with (
        patch("runtime_profiler.torch.cuda.is_available", return_value=True),
        patch("runtime_profiler.torch.cuda.synchronize") as synchronize,
        patch("runtime_profiler.torch.cuda.reset_peak_memory_stats") as reset_peak,
        patch("runtime_profiler.torch.cuda.max_memory_allocated", side_effect=[1000, 200]),
        patch("runtime_profiler.torch.cuda.max_memory_reserved", side_effect=[1500, 250]),
    ):
        profiler.start_step(global_step=0)
        profiler.end_step()
        profiler.start_step(global_step=1)
        profiler.end_step()
        report = profiler.finalize()

    assert synchronize.call_count == 4
    reset_peak.assert_called_once_with()
    assert report["memory"]["max_cuda_peak_allocated_bytes"] == 200
    assert report["memory"]["max_cuda_peak_reserved_bytes"] == 250
    assert report["memory"]["max_cuda_peak_allocated_including_warmup_bytes"] == 1000
    assert report["memory"]["max_cuda_peak_reserved_including_warmup_bytes"] == 1500


def test_warmup_only_is_not_reported_as_measured(tmp_path) -> None:
    profiler = RuntimeProfiler(RuntimeProfilerConfig(
        enabled=True, output_file=str(tmp_path / "profile.json"), warmup_steps=50,
    ))
    with patch("runtime_profiler.torch.cuda.is_available", return_value=False):
        profiler.start_step()
        profiler.end_step()
        report = profiler.finalize()
    assert report["num_steps"] == 1
    assert report["num_measured_steps"] == 0
    assert report["timings"]["wall_time_s"]["mean"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_real_cuda_larger_warmup_allocation_is_retained(tmp_path) -> None:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    profiler = RuntimeProfiler(RuntimeProfilerConfig(
        enabled=True, output_file=str(tmp_path / "profile.json"), warmup_steps=1,
    ))
    profiler.start_step(0)
    warmup = torch.empty(16 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    profiler.end_step()
    del warmup
    torch.cuda.empty_cache()
    profiler.start_step(1)
    measured = torch.empty(1024, device="cuda", dtype=torch.uint8)
    profiler.end_step()
    report = profiler.finalize()
    assert report["memory"]["max_cuda_peak_allocated_including_warmup_bytes"] > report["memory"]["max_cuda_peak_allocated_bytes"]
    assert report["memory"]["max_cuda_peak_reserved_including_warmup_bytes"] >= report["memory"]["max_cuda_peak_reserved_bytes"]
    del measured
