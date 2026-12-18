import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from benchmark_qwen_resources import DEFAULT_METHODS, build_command, estimate_resource_terms, main, method_specs, parse_args, summarize_training, summarize_attribution


def test_resource_estimator_reproduces_saved_qv_screen_state():
    config = {"hidden_size": 1536, "intermediate_size": 8960, "num_attention_heads": 12,
              "num_key_value_heads": 2, "num_hidden_layers": 28}
    for rank, adamw_mib in ((8, 8.3129), (64, 66.5004)):
        terms = estimate_resource_terms(config, targets="q_proj,v_proj", rank=rank,
                                        metric_rank=4, retained_tokens=256)
        assert terms["adamw_state_bytes"] / 2**20 == pytest.approx(adamw_mib, abs=.0001)
        assert terms["diagonal_state_bytes"] / 2**20 == pytest.approx(1.5586, abs=.0001)
        assert terms["lowrank_state_bytes"] / 2**20 == pytest.approx(11.9663, abs=.0001)


def test_resource_estimator_tracks_hook_cost_and_rejects_unknown_targets():
    config = {"hidden_size": 1536, "intermediate_size": 8960, "num_attention_heads": 12,
              "num_key_value_heads": 2, "num_hidden_layers": 28}
    short = estimate_resource_terms(config, targets="up_proj,down_proj", rank=128,
                                    metric_rank=8, retained_tokens=256)
    long = estimate_resource_terms(config, targets="up_proj,down_proj", rank=128,
                                   metric_rank=8, retained_tokens=1024)
    assert short["modules"] == 56
    assert long["bf16_hook_factor_upper_bound_bytes"] == 4 * short["bf16_hook_factor_upper_bound_bytes"]
    assert long["lowrank_state_bytes"] == short["lowrank_state_bytes"]
    assert short["adamw_state_bytes"] > 6 * short["lowrank_state_bytes"]
    for targets in ("all-linear", "up_proj,up_proj"):
        with pytest.raises(ValueError, match="distinct"):
            estimate_resource_terms(config, targets=targets, rank=128, metric_rank=8, retained_tokens=256)


def test_resource_snapshot_counts_descriptor_storage_and_excludes_scratch_alias():
    from types import SimpleNamespace
    import torch
    from benchmark_qwen_resources import optimizer_storage_snapshot

    backing = torch.zeros(10)
    descriptor = SimpleNamespace(vector=backing[2:5], nested=[torch.zeros(2)])
    descriptor.cycle = descriptor
    optimizer = SimpleNamespace(state={"parameter": {"raw": backing, "descriptor": descriptor}},
                                _scratch_buffers={"alias": backing[4:], "work": torch.zeros(3)})
    report = optimizer_storage_snapshot(SimpleNamespace(optimizer=optimizer))
    assert report["registered_state_bytes"] == 48
    assert report["direct_tensor_state_bytes"] == 40
    assert report["nested_state_bytes"] == 8
    assert report["exclusive_scratch_bytes"] == 12
    assert report["accounted_union_bytes"] == 60


def test_resource_callback_snapshots_after_timing_and_keeps_step_gap(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import torch
    import hf_adapter_utils
    import benchmark_qwen_resources as benchmark

    class Callback:
        def on_step_begin(self, args, state, control, **kwargs):
            self.profiler._current_step = {"start_time": benchmark.time.perf_counter()}

        def on_step_end(self, args, state, control, **kwargs):
            self.profiler.step_records.append({"is_warmup": len(self.profiler.step_records) == 0,
                                               "wall_time_s": .1, "cuda_peak_allocated_bytes": 100})

        def on_train_end(self, args, state, control, **kwargs):
            self.finished = True

    monkeypatch.setattr(hf_adapter_utils, "HFProfilerCallback", Callback)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    ticks = iter((10., 11., 20., 21., 30., 31.))
    monkeypatch.setattr(benchmark.time, "perf_counter", lambda: next(ticks))
    benchmark.install_resource_accounting()
    callback = Callback()
    callback.profiler = SimpleNamespace(step_records=[], warmup_steps=1, output_file=tmp_path / "profile.json")
    optimizer = SimpleNamespace(state={}, _scratch_buffers={})
    for unused in range(3):
        callback.on_step_begin(None, None, None)
        callback.on_step_end(None, None, None)
    callback.on_train_end(None, None, None, optimizer=optimizer)
    rank = __import__("os").environ.get("RANK", "0")
    report = json.loads((tmp_path / f"resource_snapshot.rank{rank}.json").read_text())
    assert callback.finished
    assert report["measured_steps"] == 2
    assert report["continuous_window_s"] == 11
    assert report["continuous_s_per_update"] == 5.5
    assert report["synchronized_step_mean_s"] == .1
    assert report["accounted_union_bytes"] == 0


@pytest.mark.parametrize("scale", [1e-4, 1., 1e4])
def test_single_packet_norm_probe_matches_rounded_bf16_gradient(scale, monkeypatch):
    import torch
    from src.psilora.optimizers.base import LoRAFactorBatch
    from benchmark_lowrank_inverse_cache import install_single_packet_norm_probe

    torch.manual_seed(0)
    inputs = torch.randn(16, 64) * scale
    gradients = torch.randn(16, 96) * scale
    original = LoRAFactorBatch.grad_norm_square
    monkeypatch.setattr(LoRAFactorBatch, "grad_norm_square", original)
    expected = (gradients.to(torch.bfloat16).T @ inputs.to(torch.bfloat16)).float().square().sum()
    install_single_packet_norm_probe()
    actual = LoRAFactorBatch([inputs], [gradients]).grad_norm_square(clip_norm_mode="bf16_output", return_tensor=True)
    torch.testing.assert_close(actual, expected, rtol=5e-7, atol=0)
    accumulated = LoRAFactorBatch([inputs, inputs], [gradients, gradients])
    assert accumulated.grad_norm_square(clip_norm_mode="bf16_output") == original(accumulated, clip_norm_mode="bf16_output")


def test_norm_probe_patches_the_actual_hf_factor_class(monkeypatch):
    import torch
    import hf_optimizer_utils
    import importlib
    from benchmark_lowrank_inverse_cache import install_single_packet_norm_probe

    owner = next(base for base in hf_optimizer_utils.ScaledPSILoraOptimizer.__mro__
                 if base.__module__.endswith(".optimizers.base"))
    batch_type = importlib.import_module(owner.__module__).LoRAFactorBatch
    monkeypatch.setattr(batch_type, "grad_norm_square", batch_type.grad_norm_square)
    counts = install_single_packet_norm_probe(batch_type)
    batch = batch_type([torch.ones(4, 8)], [torch.ones(4, 12)])
    assert batch.grad_norm_square(clip_norm_mode="bf16_output") == pytest.approx(1536, rel=5e-7)
    assert counts == {"optimized": 1, "fallback": 0}


@pytest.mark.parametrize("metric_type", ["diagonal", "lowrank"])
def test_norm_probe_preserves_clipped_optimizer_trajectory(metric_type, monkeypatch):
    import torch
    from src.models import LoRALinear
    from src.psilora.optimizers import ScaledPSILoraOptimizer
    from src.psilora.optimizers.base import LoRAFactorBatch
    from benchmark_lowrank_inverse_cache import install_single_packet_norm_probe

    torch.manual_seed(11)
    reference = LoRALinear(in_features=12, out_features=8, rank=4, bias=False)
    candidate = LoRALinear(in_features=12, out_features=8, rank=4, bias=False)
    candidate.load_state_dict(reference.state_dict())
    options = dict(lr=.03, lookahead_iters=0, prox_reg=.01, betas=(0., .95), damping=.1,
                   metric_type=metric_type, metric_rank_multiplier=.5, precondition_frequency=5,
                   kfac_metric=True, metric_power=.5, max_grad_norm=.05, clip_norm_mode="bf16_output")
    optimizers = [ScaledPSILoraOptimizer(model.parameters(), model_context=model, **options)
                  for model in (reference, candidate)]
    original = LoRAFactorBatch.grad_norm_square
    monkeypatch.setattr(LoRAFactorBatch, "grad_norm_square", original)
    for unused in range(20):
        inputs, targets = torch.randn(16, 12), torch.randn(16, 8)
        for model, optimizer in zip((reference, candidate), optimizers):
            optimizer.zero_grad()
            torch.nn.functional.mse_loss(model(inputs), targets).backward()
            LoRAFactorBatch.grad_norm_square = original
            if model is candidate:
                counts = install_single_packet_norm_probe()
            optimizer.step()
            if model is candidate:
                assert counts["optimized"] == 1
        assert optimizers[0]._last_clip_coef < 1
        assert optimizers[1]._last_clip_total_norm == pytest.approx(optimizers[0]._last_clip_total_norm, rel=1e-5)
        torch.testing.assert_close(candidate.lora_A, reference.lora_A, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(candidate.lora_B, reference.lora_B, rtol=1e-4, atol=1e-6)


def test_resource_accounting_and_fused_adamw_preserve_f_recipe(tmp_path):
    args = parse_args(["--resource-accounting", "--adamw-implementation", "adamw_torch_fused", "--dry-run"])
    for method in ("lora_adamw", "f_psilora_rfr_no_grad"):
        command = build_command(args, method, tmp_path / method)
        assert command[4:8] == ["scripts/benchmark_lowrank_inverse_cache.py", "--qwen-training", "--transform-candidate", "reference"]
        assert command[8] == "--resource-accounting"
        assert command[command.index("--optim") + 1] == ("adamw_torch_fused" if method == "lora_adamw" else "sgd")
        if method != "lora_adamw":
            assert command[command.index("--psilora_precondition_frequency") + 1] == "5"
            assert command[command.index("--psilora_damping") + 1] == "1e-5"


def test_main_records_nccl_transport_setting(tmp_path, monkeypatch):
    monkeypatch.setenv("NCCL_P2P_DISABLE", "1")
    monkeypatch.setattr("benchmark_qwen_resources.subprocess.run",
                        lambda command, **kwargs: subprocess.CompletedProcess(command, 0))
    assert main(["--output-root", str(tmp_path), "--methods", "lora_adamw"]) == 0
    config = json.loads((tmp_path / "lora_adamw" / "run_config.json").read_text())
    assert config["nccl_p2p_disable"] == "1"


def test_compiled_no_grad_variant_is_opt_in_and_keeps_diagonal_recipe(tmp_path):
    args = parse_args(["--methods", "f_psilora_rf0_compiled_no_grad", "--dry-run"])
    command = build_command(args, args.methods[0], tmp_path)
    assert "--psilora_compile_projection" in command
    assert command[command.index("--psilora_no_lora_autograd_grads") + 1] == "true"
    assert command[command.index("--psilora_metric_type") + 1] == "diagonal"
    assert command[command.index("--psilora_beta2") + 1] == "0.99"
    assert args.methods[0] not in DEFAULT_METHODS


def test_method_learning_rate_overrides_leave_other_recipes_unchanged(tmp_path):
    args = parse_args(["--methods", "lora_adamw", "f_psilora_rfr_no_grad",
                       "--learning-rate", "f_psilora_rfr_no_grad", ".05", "--dry-run"])
    baseline = build_command(args, "lora_adamw", tmp_path)
    candidate = build_command(args, "f_psilora_rfr_no_grad", tmp_path)
    assert baseline[baseline.index("--learning_rate") + 1] == "5e-4"
    assert candidate[candidate.index("--learning_rate") + 1] == "0.05"
    assert candidate[candidate.index("--psilora_precondition_frequency") + 1] == "5"


def test_clipping_candidate_is_opt_in_and_preserves_optimizer_configuration(tmp_path):
    args = parse_args(["--methods", "f_psilora_rfr_no_grad", "--clip-norm-candidate", "vector_norm", "--dry-run"])
    command = build_command(args, args.methods[0], tmp_path)
    assert command[8:10] == ["--clip-norm-candidate", "vector_norm"]
    assert command[command.index("--psilora_clip_norm_mode") + 1] == "bf16_output"
    assert command[command.index("--psilora_damping") + 1] == "1e-5"
    with pytest.raises(SystemExit):
        parse_args(["--methods", "lora_adamw", "--clip-norm-candidate", "vector_norm"])


@pytest.mark.parametrize("override", [("lora_adamw", "nan"), ("lora_adamw", "0"),
                                     ("lora_adamw", "bad"), ("missing", ".1")])
def test_learning_rate_overrides_reject_invalid_values(override):
    with pytest.raises(SystemExit):
        parse_args(["--learning-rate", *override])


def test_ddp_timeout_is_recorded_in_command_and_must_be_positive(tmp_path):
    args = parse_args(["--ddp-timeout", "180", "--dry-run"])
    command = build_command(args, "lora_adamw", tmp_path)
    assert command[command.index("--ddp_timeout") + 1] == "180"
    with pytest.raises(SystemExit):
        parse_args(["--ddp-timeout", "0"])


def test_peak_summary_uses_worst_rank_and_preserves_warmup_peak(tmp_path):
    from benchmark_qwen_resources import summarize_peak_memory

    for method in ("lora_adamw", "f_psilora_rfr_no_grad"):
        case = tmp_path / method
        (case / "trainer").mkdir(parents=True)
        config = {"model": "tiny", "rank": 128, "target_modules": "up_proj,down_proj", "num_gpus": 2,
                  "precision": "bf16", "gradient_checkpointing": True, "block_size": 256,
                  "global_batch_size": 2, "per_device_train_batch_size": 1, "gradient_accumulation_steps": 1,
                  "warmup_steps": 1, "measured_steps": 2, "seed": 0, "method": method}
        (case / "run_config.json").write_text(json.dumps(config))
        (case / "trainer" / "all_results.json").write_text(json.dumps({"eval_loss": 2.5}))
        for rank in (0, 1):
            peak = (1000 if method == "lora_adamw" else 800) + 10 * rank
            steps = [{"is_warmup": index == 0, "cuda_peak_allocated_bytes": peak,
                      "cuda_peak_reserved_bytes": peak + 100} for index in range(3)]
            (case / f"profile.rank{rank}.json").write_text(json.dumps({"steps": steps}))
            snapshot = {"measured_steps": 2, "training_including_warmup_peak_allocated_bytes": peak + 200,
                        "registered_state_bytes": 50, "exclusive_scratch_bytes": 10, "accounted_union_bytes": 60}
            (case / f"resource_snapshot.rank{rank}.json").write_text(json.dumps(snapshot))
    report = summarize_peak_memory(tmp_path)
    assert report["matched_comparisons"][0]["peak_allocated_saved_bytes"] == 200
    assert report["matched_comparisons"][0]["relative_peak_reduction"] == pytest.approx(200 / 1010)
    assert report["matched_comparisons"][0]["including_warmup_saved_bytes"] == 200
    assert report["matched_comparisons"][0]["relative_including_warmup_peak_reduction"] == pytest.approx(200 / 1210)
    assert report["runs"][0]["measured_peak_allocated_bytes"] == 810
    interrupted = tmp_path / "interrupted"
    interrupted.mkdir()
    interrupted_config = interrupted / "run_config.json"
    interrupted_config.write_text(json.dumps(dict(config, method="f_psilora_rf0_no_grad")))
    with pytest.raises(ValueError, match="Incomplete benchmark"):
        summarize_peak_memory(tmp_path)
    report = summarize_peak_memory(tmp_path, allow_incomplete=True)
    incomplete = next(row for row in report["runs"] if row["status"] == "incomplete")
    assert incomplete["including_warmup_peak_allocated_bytes"] is None
    assert len(report["matched_comparisons"]) == 1
    interrupted_config.unlink()
    snapshot["measured_steps"] = 1
    (case / "resource_snapshot.rank1.json").write_text(json.dumps(snapshot))
    with pytest.raises(ValueError, match="step count mismatch"):
        summarize_peak_memory(tmp_path)


def test_attribution_summary_excludes_trace_and_reports_nested_rank_intervals(tmp_path):
    for method in ("f_psilora_rf0", "f_psilora_rfr"):
        case = tmp_path / method
        (case / "trainer").mkdir(parents=True)
        config = {"method": method, "num_gpus": 2, "cuda_attribution": True,
                  "warmup_steps": 2, "trace_steps": 1, "measured_steps": 5, "seed": 0}
        (case / "run_config.json").write_text(json.dumps(config))
        (case / "trainer" / "all_results.json").write_text("{}")
        for rank in (0, 1):
            steps = []
            for index in range(7):
                refresh = method == "f_psilora_rfr" and index == 4
                metrics = {"attrib_stream_optimizer_s": .12, "attrib_stream_forward_s": .3,
                           "attrib_stream_backward_s": .5, "attrib_stream_raw_stats_s": .03,
                           "attrib_stream_raw_factor_s": .02 if refresh else 0.,
                           "attrib_stream_transform_s": .02, "attrib_stream_projection_s": .04,
                           "attrib_stream_metric_inverse_s": .01, "attrib_calls_raw_factor": 112 if refresh else 0}
                steps.append({"step_index": index, "global_step": index, "is_warmup": index < 2,
                              "wall_time_s": 1. + rank * .001, "metrics": metrics})
            (case / f"profile.rank{rank}.json").write_text(json.dumps({"rank": rank, "steps": steps}))
    report = summarize_attribution(tmp_path)
    lowrank = next(row for row in report["runs"] if row["method"] == "f_psilora_rfr")
    assert lowrank["steps"] == 4 and lowrank["rank"] == 1
    assert lowrank["refresh_steps"] == 1 and lowrank["ordinary_steps"] == 3
    assert lowrank["mean_rank_wall_s"] == pytest.approx(1.0005)
    phases = lowrank["mean_rank_stream_intervals_s"]
    assert phases["raw_stats_excluding_factor"] == pytest.approx(.025)
    assert phases["optimizer_other"] == pytest.approx(.03)
    assert phases["projection"] == pytest.approx(.04)
    assert phases["outside_macro_intervals"] == pytest.approx(.0805)
    assert report["mean_rank_lowrank_minus_diagonal_s"]["wall"] == 0
    config["block_size"] = 512
    (case / "run_config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="block_size"):
        summarize_attribution(tmp_path)


def test_default_resource_matrix_keeps_matched_budget(tmp_path) -> None:
    args = parse_args(["--output-root", str(tmp_path), "--dry-run"])
    adamw_methods = {"lora_adamw", "rplora_adamw", "lora_pro", "rsvdlora", "lora_one", "dora"}

    assert set(method_specs(args.rank)) - set(DEFAULT_METHODS) == {
        "f_psilora_rf0_compiled", "f_psilora_rf0_compiled_no_grad", "galore",
    }
    for method in DEFAULT_METHODS:
        command = build_command(args, method, tmp_path / method)
        command_text = " ".join(command)
        assert "--max_steps 120" in command_text
        assert "--profile_warmup_steps 20" in command_text
        assert "--block_size 1024" in command_text
        assert "--gradient_accumulation_steps 4" in command_text
        assert "--bf16" in command
        assert "--lora_rank 8" in command_text
        if method in adamw_methods:
            assert "--optim adamw_torch" in command_text
            assert "--adam_beta1 0.9 --adam_beta2 0.99 --adam_epsilon 1e-8" in command_text
        else:
            assert "--adam_beta2" not in command

        if method == "rplora_adamw":
            assert "--learning_rate 5e-4" in command_text
            assert "--psilora_prox_reg 1e-6" in command_text


def test_resource_matrix_enforces_minimum_measurement_budget() -> None:
    with pytest.raises(SystemExit):
        parse_args(["--warmup-steps", "19"])
    with pytest.raises(SystemExit):
        parse_args(["--measured-steps", "99"])


@pytest.mark.parametrize("option", ["--rank", "--metric-rank", "--block-size", "--global-batch-size", "--per-device-train-batch-size", "--precondition-frequency"])
def test_resource_matrix_rejects_nonpositive_sizes(option) -> None:
    with pytest.raises(SystemExit):
        parse_args([option, "0"])


@pytest.mark.parametrize("frequency_option", ["--precondition-frequency", "--metric-refresh-frequency"])
def test_short_sequence_high_rank_controls_are_matched(tmp_path, frequency_option) -> None:
    args = parse_args([
        "--rank", "64", "--metric-rank", "4", frequency_option, "10",
        "--num-gpus", "4", "--block-size", "256", "--global-batch-size", "4",
        "--per-device-train-batch-size", "1", "--target-modules", "q_proj,k_proj,v_proj,o_proj",
        "--no-gradient-checkpointing", "--dry-run",
    ])
    for method in ("lora_adamw", "f_psilora_rf0", "f_psilora_rfr", "f_psilora_rfr_no_grad"):
        command = build_command(args, method, tmp_path / method)
        text = " ".join(command)
        assert "--lora_rank 64 --lora_alpha 64" in text
        assert "--block_size 256" in text
        assert "--gradient_accumulation_steps 1" in text
        assert "--target_modules q_proj,k_proj,v_proj,o_proj" in text
        assert "--gradient_checkpointing" not in command
        if "rfr" in method:
            assert "--psilora_metric_rank_multiplier 0.0625" in text
            assert "--psilora_precondition_frequency 10" in text
        else:
            assert "--psilora_metric_rank_multiplier" not in command
            assert "--psilora_precondition_frequency" not in command


@pytest.mark.parametrize("variant", ["batched_transform", "deferred_checks"])
def test_experimental_transform_uses_training_entry_and_preserves_recipe(variant, tmp_path):
    args = parse_args(["--methods", "f_psilora_rfr", "--metric-transform", variant,
                       "--preprocessing-num-workers", "8", "--dry-run"])
    command = build_command(args, "f_psilora_rfr", tmp_path)
    assert command[4:8] == ["scripts/benchmark_lowrank_inverse_cache.py", "--qwen-training", "--transform-candidate", variant]
    assert "--psilora_metric_rank_multiplier 1" in " ".join(command)
    assert "--psilora_precondition_frequency 5" in " ".join(command)
    assert "--psilora_damping 1e-5" in " ".join(command)
    assert "--learning_rate 0.2" in " ".join(command)
    assert "--preprocessing_num_workers 8" in " ".join(command)
    with pytest.raises(SystemExit):
        parse_args(["--methods", "lora_adamw", "--metric-transform", variant])


def test_new_controls_preserve_legacy_diagnostic_namespace(tmp_path) -> None:
    from argparse import Namespace

    args = Namespace(model="Qwen/Qwen2.5-1.5B", num_gpus=4, block_size=1024,
                     global_batch_size=32, per_device_train_batch_size=8, rank=8,
                     warmup_steps=20, measured_steps=100, seed=0)
    command = build_command(args, "f_psilora_rfr", tmp_path)
    assert "--psilora_metric_rank_multiplier 1" in " ".join(command)
    assert "--psilora_precondition_frequency 5" in " ".join(command)
    assert "--gradient_checkpointing" in command


@pytest.mark.parametrize("method", ["lora_adamw", "f_psilora_rf0", "f_psilora_rfr"])
def test_cuda_attribution_uses_same_entry_for_all_matched_methods(method, tmp_path):
    args = parse_args(["--methods", method, "--cuda-attribution", "--trace-steps", "5", "--dry-run"])
    command = build_command(args, method, tmp_path)
    assert command[4:9] == ["scripts/benchmark_lowrank_inverse_cache.py", "--qwen-training", "--transform-candidate",
                             "reference", "--cuda-attribution"]
    assert "--profile_runtime" in command
    assert command[command.index("--profile_trace_steps") + 1] == "5"
    assert "--max_steps 120" in " ".join(command)


def test_shared_input_variant_preserves_training_recipe(tmp_path):
    args = parse_args(["--methods", "f_psilora_rfr", "--metric-transform", "shared_inputs", "--dry-run"])
    command = build_command(args, "f_psilora_rfr", tmp_path)
    assert command[4:8] == ["scripts/benchmark_lowrank_inverse_cache.py", "--qwen-training", "--transform-candidate", "shared_inputs"]
    assert command[command.index("--psilora_precondition_frequency") + 1] == "5"
    assert command[command.index("--psilora_beta2") + 1] == "0.95"
    assert command[command.index("--psilora_damping") + 1] == "1e-5"
    assert command[command.index("--psilora_lookahead_iters") + 1] == "0"


def test_qwen_method_specs_match_existing_experiment_configuration() -> None:
    specs = method_specs(rank=8)

    assert "--lora_one_init_batch_size 1" in " ".join(specs["lora_one"].args)

    diagonal = " ".join(specs["f_psilora_rf0"].args)
    assert "--psilora_beta2 0.99" in diagonal
    assert "--psilora_metric_type diagonal" in diagonal
    assert "--psilora_momentum_rank_multiplier 1e-10" in diagonal
    assert "--psilora_compile_projection" not in diagonal

    compiled_diagonal = " ".join(specs["f_psilora_rf0_compiled"].args)
    assert "--psilora_beta2 0.99" in compiled_diagonal
    assert "--psilora_metric_type diagonal" in compiled_diagonal
    assert "--psilora_momentum_rank_multiplier 1e-10" in compiled_diagonal
    assert "--psilora_compile_projection" in compiled_diagonal

    no_grad_diagonal = " ".join(specs["f_psilora_rf0_no_grad"].args)
    assert "--psilora_beta2 0.99" in no_grad_diagonal
    assert "--psilora_metric_type diagonal" in no_grad_diagonal
    assert "--psilora_compile_projection" not in no_grad_diagonal
    assert "--psilora_no_lora_autograd_grads true" in no_grad_diagonal

    lowrank = " ".join(specs["f_psilora_rfr"].args)
    assert "--psilora_beta2 0.95" in lowrank
    assert "--psilora_metric_type lowrank" in lowrank
    assert "--psilora_metric_rank_multiplier 1" in lowrank
    assert "--psilora_momentum_rank_multiplier 1e-10" in lowrank
    assert "--psilora_precondition_frequency 5" in lowrank

    no_grad_lowrank = " ".join(specs["f_psilora_rfr_no_grad"].args)
    assert "--psilora_beta2 0.95" in no_grad_lowrank
    assert "--psilora_metric_type lowrank" in no_grad_lowrank
    assert "--psilora_metric_rank_multiplier 1" in no_grad_lowrank
    assert "--psilora_momentum_rank_multiplier 1e-10" in no_grad_lowrank
    assert "--psilora_precondition_frequency 5" in no_grad_lowrank
    assert "--psilora_no_lora_autograd_grads true" in no_grad_lowrank

    fast_f_psilora_methods = {
        "f_psilora_rf0",
        "f_psilora_rf0_compiled",
        "f_psilora_rf0_compiled_no_grad",
        "f_psilora_rf0_no_grad",
        "f_psilora_rfr",
        "f_psilora_rfr_no_grad",
    }
    for method in fast_f_psilora_methods:
        method_args = " ".join(specs[method].args)
        assert "--psilora_clip_norm_mode bf16_output" in method_args
        assert "--psilora_min_update_prox_reg 1e-6" in method_args
        assert "--psilora_min_momentum_prox_reg 1e-6" in method_args
        assert "--psilora_min_metric_prox_reg 1e-6" in method_args

    for method in set(specs) - fast_f_psilora_methods:
        assert "--psilora_clip_norm_mode" not in specs[method].args


def test_historical_experiment_launchers_keep_reference_f_psilora_recipe() -> None:
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    for script_name in (
        "run_compare_methods_glue_roberta.sh",
        "run_compare_methods_wikitext_qwen_1_5b.sh",
    ):
        script = (scripts_dir / script_name).read_text(encoding="utf-8")
        assert "psilora_clip_norm_mode" not in script
        assert "psilora_no_lora_autograd_grads" not in script


def test_main_only_runs_experiments(monkeypatch, tmp_path) -> None:
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, returncode=0)

    monkeypatch.setattr(subprocess, "run", run)

    assert main(["--output-root", str(tmp_path), "--methods", "lora_adamw"]) == 0
    assert len(commands) == 1
    assert str(tmp_path / "lora_adamw" / "trainer") in commands[0]
    assert not (tmp_path / "results.csv").exists()
    assert not (tmp_path / "results.json").exists()


def test_training_summary_uses_slowest_rank_and_matched_quality(tmp_path):
    for variant, loss, base_time in (("reference", 2., 1.), ("batched_transform", 2.002, .9)):
        case_dir = tmp_path / "seed0" / variant / "f_psilora_rfr"
        (case_dir / "trainer").mkdir(parents=True)
        (case_dir / "trainer" / "all_results.json").write_text(json.dumps({"eval_loss": loss, "train_loss": 2.1}))
        config = {"seed": 0, "num_gpus": 4, "global_tokens_per_step": 32768, "metric_rank": 8}
        (case_dir / "run_config.json").write_text(json.dumps(config))
        for rank in range(4):
            profile = {"rank": rank, "world_size": 4, "num_measured_steps": 200,
                       "timings": {"wall_time_s": {"mean": base_time + rank * .01}},
                       "memory": {"max_cuda_peak_allocated_bytes": 100, "max_cuda_peak_reserved_bytes": 200}}
            (case_dir / f"profile.rank{rank}.json").write_text(json.dumps(profile))
    report = summarize_training(tmp_path)
    comparison = report["paired_comparisons"][0]
    assert comparison["step_time_saved_ms"] == pytest.approx(100)
    assert comparison["relative_perplexity_delta"] == pytest.approx(.0020020013)
    assert comparison["quality_within_pilot_tolerance"] is True
    assert len(report["runs"]) == 2
    config_path = tmp_path / "seed0" / "batched_transform" / "f_psilora_rfr" / "run_config.json"
    config = json.loads(config_path.read_text())
    config["metric_rank"] = 4
    config_path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="Unmatched"):
        summarize_training(tmp_path)


def test_run_records_token_budget_and_rejects_configuration_reuse(monkeypatch, tmp_path) -> None:
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    flags = ["--output-root", str(tmp_path), "--methods", "f_psilora_rfr",
             "--rank", "64", "--metric-rank", "4", "--block-size", "256",
             "--num-gpus", "4", "--global-batch-size", "4", "--per-device-train-batch-size", "1"]
    assert main(flags) == 0
    config_path = tmp_path / "f_psilora_rfr" / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["metric_rank"] == 4
    assert config["global_tokens_per_step"] == 1024
    assert config["local_retained_token_budget"] == 256
    assert config["gradient_accumulation_steps"] == 1
    assert config["command"] == commands[0]
    assert main([*flags, "--block-size", "128"]) == 2
    assert len(commands) == 1
    assert json.loads(config_path.read_text(encoding="utf-8")) == config


def test_main_skips_completed_experiments(monkeypatch, tmp_path, capsys) -> None:
    completed_case = tmp_path / "lora_adamw"
    (completed_case / "trainer").mkdir(parents=True)
    (completed_case / "trainer" / "all_results.json").write_text("{}", encoding="utf-8")
    (completed_case / "profile.json").write_text("{}", encoding="utf-8")
    commands = []

    def run(command, **_kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, returncode=0)

    monkeypatch.setattr(subprocess, "run", run)

    assert main([
        "--output-root", str(tmp_path),
        "--methods", "lora_adamw", "dora",
    ]) == 0
    assert len(commands) == 1
    assert str(tmp_path / "dora" / "trainer") in commands[0]
    assert "[lora_adamw] skipping completed run" in capsys.readouterr().out


def test_notebook_discovers_and_aggregates_completed_runs(monkeypatch, tmp_path) -> None:
    case_dir = tmp_path / "lora_adamw"
    trainer_dir = case_dir / "trainer"
    trainer_dir.mkdir(parents=True)
    (trainer_dir / "all_results.json").write_text(json.dumps({"eval_loss": 2.5}), encoding="utf-8")
    for rank, step_time, allocated, reserved, state_bytes in (
        (0, 2.0, 100, 300, 500),
        (1, 2.5, 200, 250, 600),
    ):
        profile = {
            "world_size": 2,
            "warmup_steps": 20,
            "num_measured_steps": 100,
            "timings": {"wall_time_s": {"mean": step_time}},
            "memory": {
                "max_cuda_peak_allocated_bytes": allocated,
                "max_cuda_peak_reserved_bytes": reserved,
            },
            "metrics": {"optimizer_state_tensor_bytes": {"max": state_bytes}},
        }
        (case_dir / f"profile.rank{rank}.json").write_text(json.dumps(profile), encoding="utf-8")

    monkeypatch.setenv("QWEN_RESOURCE_OUTPUT", str(tmp_path))
    notebook_path = Path(__file__).resolve().parents[1] / "notebooks" / "plot_qwen_resource_comparison.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    namespace = {}
    for cell in code_cells[:2]:
        exec(compile("\n".join(cell["source"]), str(notebook_path), "exec"), namespace)

    assert "f_psilora_rf0_no_grad" in namespace["METHOD_LABELS"]
    assert "f_psilora_rfr_no_grad" in namespace["METHOD_LABELS"]
    row = namespace["results"].iloc[0]
    assert row["validation_loss"] == 2.5
    assert row["peak_allocated_gpu_bytes"] == 200
    assert row["peak_reserved_gpu_bytes"] == 300
    assert row["optimizer_state_tensor_bytes_per_device"] == 600
    assert row["time_per_step_s"] == 2.5
    assert row["tokens_per_second"] == pytest.approx(32 * 1024 / 2.5)