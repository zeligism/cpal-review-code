import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(filename: str, module_name: str):
    script_path = REPO_ROOT / "scripts" / filename
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_ddp_cost_geometry_matches_qwen_collective_counts() -> None:
    bench = _load_script(
        "benchmark_f_psilora_ddp_costs.py",
        "tests_benchmark_f_psilora_ddp_costs",
    )
    args = bench.parse_args([])
    shapes = bench._collective_shapes(args)

    assert len(shapes["metric"]) == 112
    assert len(shapes["projection"]) == 112
    assert sum(len(values) for values in shapes.values()) == 224
    assert sum(shapes["metric"]) == 136_192
    assert sum(shapes["projection"]) == 1_089_536
    assert 4 * sum(sum(values) for values in shapes.values()) == 4_902_912


def test_ddp_cost_parser_rejects_nonpositive_geometry() -> None:
    bench = _load_script(
        "benchmark_f_psilora_ddp_costs.py",
        "tests_benchmark_f_psilora_ddp_costs_invalid",
    )
    with pytest.raises(SystemExit):
        bench.parse_args(["--layers", "0"])


def test_qwen_diagnostic_defaults_build_four_gpu_matched_commands(tmp_path: Path) -> None:
    bench = _load_script(
        "benchmark_qwen_f_psilora_ddp_diagnostics.py",
        "tests_benchmark_qwen_f_psilora_ddp_diagnostics",
    )
    args = bench.parse_args(["--output-root", str(tmp_path)])

    assert tuple(args.cases) == bench.DEFAULT_CASES
    for case_name in args.cases:
        command = bench.build_case_command(args, bench.CASE_SPECS[case_name], tmp_path / case_name)
        command_text = " ".join(command)
        assert "--nproc_per_node 4" in command_text
        assert "--gradient_accumulation_steps 1" in command_text
        assert "--max_steps 250" in command_text
        assert "--profile_warmup_steps 50" in command_text
        assert "--profile_trace_steps 5" in command_text
        assert f"--profile_trace_dir {tmp_path / case_name / 'trace'}" in command_text


def test_qwen_diagnostic_no_clip_override_is_isolated(tmp_path: Path) -> None:
    bench = _load_script(
        "benchmark_qwen_f_psilora_ddp_diagnostics.py",
        "tests_benchmark_qwen_f_psilora_ddp_no_clip",
    )
    args = bench.parse_args(["--output-root", str(tmp_path)])

    for case_name, case in bench.CASE_SPECS.items():
        command = bench.build_case_command(args, case, tmp_path / case_name)
        max_grad_norm_indices = [index for index, token in enumerate(command) if token == "--max_grad_norm"]
        if case_name in {"f_psilora_rf0_no_clip", "f_psilora_rf0_compiled_no_clip"}:
            assert len(max_grad_norm_indices) == 1
            assert command[max_grad_norm_indices[0] + 1] == "0.0"
        else:
            assert max_grad_norm_indices == []


def test_qwen_diagnostic_accepts_single_gpu_compiled_crossed_cases(tmp_path: Path) -> None:
    bench = _load_script(
        "benchmark_qwen_f_psilora_ddp_diagnostics.py",
        "tests_benchmark_qwen_f_psilora_single_gpu",
    )
    args = bench.parse_args(
        [
            "--output-root",
            str(tmp_path),
            "--num-gpus",
            "1",
            "--cases",
            "f_psilora_rf0_compiled_reference",
            "f_psilora_rf0_compiled_no_clip",
        ]
    )

    assert args.num_gpus == 1
    for case_name in args.cases:
        command = bench.build_case_command(args, bench.CASE_SPECS[case_name], tmp_path / case_name)
        command_text = " ".join(command)
        assert "--nproc_per_node 1" in command_text
        assert "--gradient_accumulation_steps 4" in command_text
        assert "--psilora_compile_projection" in command


def test_qwen_diagnostic_manifest_reports_clipping_delta(tmp_path: Path) -> None:
    bench = _load_script(
        "benchmark_qwen_f_psilora_ddp_diagnostics.py",
        "tests_benchmark_qwen_f_psilora_ddp_manifest",
    )
    args = bench.parse_args(["--output-root", str(tmp_path)])
    cases = [
        {
            "case": "f_psilora_rf0_reference",
            "slowest_rank_mean_step_time_s": 0.8,
            "validation_loss": 2.20,
        },
        {
            "case": "f_psilora_rf0_no_clip",
            "slowest_rank_mean_step_time_s": 0.6,
            "validation_loss": 2.25,
        },
    ]

    bench._write_manifest(args, cases)

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"]["gradient_accumulation_steps"] == 1
    assert manifest["interpretation"]["clipping_cost_s"] == pytest.approx(0.2)
    assert manifest["interpretation"]["clipping_speedup"] == pytest.approx(4.0 / 3.0)
    assert manifest["interpretation"]["no_clip_validation_loss_delta"] == pytest.approx(0.05)
    assert manifest["cases"][0]["tokens_per_second"] == pytest.approx(32 * 1024 / 0.8)


def test_qwen_diagnostic_case_summary_reports_slowest_rank_and_losses(tmp_path: Path) -> None:
    bench = _load_script(
        "benchmark_qwen_f_psilora_ddp_diagnostics.py",
        "tests_benchmark_qwen_f_psilora_case_summary",
    )
    case = bench.CASE_SPECS["f_psilora_rf0_reference"]
    case_dir = tmp_path / case.name
    trainer_dir = case_dir / "trainer"
    trainer_dir.mkdir(parents=True)
    (trainer_dir / "all_results.json").write_text(
        json.dumps({"eval_loss": 2.2, "train_loss": 2.3}),
        encoding="utf-8",
    )
    for rank, mean_step in ((0, 0.8), (1, 0.9)):
        (case_dir / f"profile.rank{rank}.json").write_text(
            json.dumps(
                {
                    "rank": rank,
                    "world_size": 2,
                    "num_measured_steps": 100,
                    "timings": {"wall_time_s": {"mean": mean_step}},
                    "memory": {
                        "max_cuda_peak_allocated_bytes": 100 + rank,
                        "max_cuda_peak_reserved_bytes": 200 + rank,
                    },
                    "metrics": {
                        "clip_coef": {"mean": 0.5 + rank * 0.1},
                        "clip_active": {"mean": 1.0},
                    },
                    "trace_file": f"trace/rank{rank}/hf_clm_trace.json",
                }
            ),
            encoding="utf-8",
        )

    summary = bench._load_case_summary(case, case_dir)

    assert summary["slowest_rank"] == 1
    assert summary["slowest_rank_mean_step_time_s"] == pytest.approx(0.9)
    assert summary["rank_mean_step_time_s"][0] == {"rank": 0, "mean_step_time_s": 0.8}
    assert summary["validation_loss"] == pytest.approx(2.2)
    assert summary["train_loss"] == pytest.approx(2.3)
    assert summary["clip_metrics"]["clip_coef"]["mean"] == pytest.approx(0.6)
    assert summary["clip_metrics"]["clip_active"]["mean"] == pytest.approx(1.0)


def test_qwen_diagnostic_continues_after_failed_case_and_writes_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    bench = _load_script(
        "benchmark_qwen_f_psilora_ddp_diagnostics.py",
        "tests_benchmark_qwen_f_psilora_failure_continuation",
    )
    completed_cases: list[str] = []

    def fake_run(command, **_kwargs):
        case_name = Path(command[command.index("--output_dir") + 1]).parent.name
        completed_cases.append(case_name)
        return subprocess.CompletedProcess(command, returncode=1 if case_name == "f_psilora_rf0_reference" else 0)

    def fake_summary(case, _case_dir):
        return {
            "case": case.name,
            "method": case.method,
            "slowest_rank_mean_step_time_s": 1.0,
            "validation_loss": 2.0,
        }

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    monkeypatch.setattr(bench, "_load_case_summary", fake_summary)

    exit_code = bench.main(
        [
            "--output-root",
            str(tmp_path),
            "--cases",
            "lora_adamw_reference",
            "f_psilora_rf0_reference",
            "f_psilora_rf0_compiled_reference",
            "--num-gpus",
            "1",
            "--global-batch-size",
            "8",
            "--warmup-steps",
            "1",
            "--measured-steps",
            "1",
            "--trace-steps",
            "0",
        ]
    )

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert exit_code == 1
    assert completed_cases == [
        "lora_adamw_reference",
        "f_psilora_rf0_reference",
        "f_psilora_rf0_compiled_reference",
    ]
    assert manifest["status"] == "partial_failure"
    assert [case["case"] for case in manifest["cases"]] == [
        "lora_adamw_reference",
        "f_psilora_rf0_compiled_reference",
    ]
    assert manifest["failed_cases"][0]["case"] == "f_psilora_rf0_reference"


def test_trace_summary_classifies_cuda_work_and_discovers_case(tmp_path: Path) -> None:
    summarize = _load_script(
        "summarize_qwen_f_psilora_traces.py",
        "tests_summarize_qwen_f_psilora_traces",
    )
    trace_path = tmp_path / "f_psilora_rf0_reference" / "trace" / "rank0" / "hf_clm_trace.json"
    trace_path.parent.mkdir(parents=True)
    trace_path.write_text(
        json.dumps(
            {
                "traceEvents": [
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "name": "ncclDevKernel_AllReduce",
                        "ts": 0,
                        "dur": 100,
                    },
                    {
                        "ph": "X",
                        "cat": "kernel",
                        "name": "ampere_bf16_s16816gemm",
                        "ts": 100,
                        "dur": 200,
                    },
                    {
                        "ph": "X",
                        "cat": "cpu_op",
                        "name": "aten::mm",
                        "ts": 0,
                        "dur": 50,
                    },
                    {
                        "ph": "X",
                        "cat": "user_annotation",
                        "name": "ProfilerStep#50",
                        "ts": 0,
                        "dur": 400,
                    },
                    {
                        "ph": "X",
                        "cat": "user_annotation",
                        "name": "ProfilerStep#50",
                        "ts": 0,
                        "dur": 400,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    discovered = summarize.discover_case_traces(tmp_path, rank=0)
    summary = summarize.summarize_trace(discovered["f_psilora_rf0_reference"], top=10)

    assert summary["profiler_step_count"] == 1
    assert summary["profiler_step_annotation_count"] == 2
    assert summary["cuda"]["event_count"] == 2
    assert summary["cuda"]["nccl_event_count"] == 1
    assert summary["cuda"]["gemm_event_count"] == 1
    assert summary["cuda"]["summed_kernel_ms"] == pytest.approx(0.3)
    assert summary["cuda"]["summed_kernel_ms_per_step"] == pytest.approx(0.3)
    assert summary["cpu"]["top_operators"][0]["name"] == "ProfilerStep#50"


def test_trace_summary_discovers_single_gpu_trace(tmp_path: Path) -> None:
    summarize = _load_script(
        "summarize_qwen_f_psilora_traces.py",
        "tests_summarize_qwen_f_psilora_single_gpu_traces",
    )
    trace_path = tmp_path / "f_psilora_rf0_compiled_no_clip" / "trace" / "hf_clm_trace.json"
    trace_path.parent.mkdir(parents=True)
    trace_path.write_text(json.dumps({"traceEvents": []}), encoding="utf-8")

    discovered = summarize.discover_case_traces(tmp_path, rank=0)

    assert discovered == {"f_psilora_rf0_compiled_no_clip": trace_path}


def test_trace_comparison_reports_per_step_kernel_categories() -> None:
    summarize = _load_script(
        "summarize_qwen_f_psilora_traces.py",
        "tests_summarize_qwen_f_psilora_comparison",
    )

    def case(kernel: float, gemm: float, reduction: float) -> dict:
        return {
            "cuda": {
                "summed_kernel_ms_per_step": kernel,
                "summed_gemm_ms_per_step": gemm,
                "summed_nccl_ms_per_step": 0.0,
                "kernel_categories": {
                    "gemm": {"total_ms_per_step": gemm},
                    "reduction": {"total_ms_per_step": reduction},
                    "other": {"total_ms_per_step": kernel - gemm - reduction},
                },
            }
        }

    comparisons = summarize._comparison(
        {
            "lora_adamw_reference": case(623.29, 318.45, 20.0),
            "f_psilora_rf0_no_clip": case(672.10, 339.45, 25.0),
            "f_psilora_rf0_reference": case(752.66, 411.72, 29.0),
        }
    )

    clipping = comparisons["rf0_reference_minus_no_clip"]
    residual = comparisons["rf0_no_clip_minus_lora"]
    assert clipping["cuda_kernel_ms_per_step"] == pytest.approx(80.56)
    assert clipping["gemm_ms_per_step"] == pytest.approx(72.27)
    assert clipping["non_gemm_non_nccl_ms_per_step"] == pytest.approx(8.29)
    assert clipping["kernel_category_ms_per_step"]["reduction"] == pytest.approx(4.0)
    assert residual["cuda_kernel_ms_per_step"] == pytest.approx(48.81)
    assert residual["gemm_ms_per_step"] == pytest.approx(21.0)