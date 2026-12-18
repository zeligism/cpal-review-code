"""Numerical guards for the benchmark-only cached inverse-action candidate."""

import sys
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from benchmark_lowrank_inverse_cache import BatchedTransformTrainingProbe, CachedInverseProbe, batched_metric_powers, numerical_checks, parse_args
import benchmark_lowrank_inverse_cache as benchmark_module
from src.models import LoRALinear
from src.psilora.optimizers import ScaledPSILoraOptimizer
import src.psilora.optimizers.scaled as scaled_module
from src.psilora.utils import DiagLowRankMetricPower, scaled_low_rank_sum


@pytest.mark.parametrize("power_mode", ["additive", "whitened"])
@pytest.mark.parametrize("power", [0.0, 0.5, 1.0])
def test_cached_inverse_matches_reference_and_forward(power_mode, power):
    torch.manual_seed(1234)
    factor, diag, rows = torch.randn(4, 16) * .1, torch.rand(16) + .3, torch.randn(8, 16)
    old = DiagLowRankMetricPower(factor, diag=diag, power=power, power_mode=power_mode)
    new = CachedInverseProbe(factor, diag=diag, power=power, power_mode=power_mode)
    torch.testing.assert_close(new.solve_right(rows), old.solve_right(rows), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(new.solve_left(rows.T), old.solve_left(rows.T), rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(new.mul_right(rows), old.mul_right(rows), rtol=0, atol=0)
    assert (new._inverse_basis is not None) == (power_mode == "additive" and power > 0)


def test_failed_cholesky_status_retains_original_fallback():
    torch.manual_seed(1234)
    original = torch.linalg.cholesky_ex

    def failed(*args, **kwargs):
        chol, info = original(*args, **kwargs)
        return chol, torch.ones_like(info)

    with patch("torch.linalg.cholesky_ex", failed):
        factor, diag, rows = torch.randn(4, 16) * .1, torch.ones(16) * .3, torch.randn(8, 16)
        old = DiagLowRankMetricPower(factor, diag=diag, power=.5)
        new = CachedInverseProbe(factor, diag=diag, power=.5)
        assert new._inverse_basis is None
        torch.testing.assert_close(new.solve_right(rows), old.solve_right(rows), rtol=0, atol=0)


@pytest.mark.parametrize("power", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("preserve_matrix_ops", [False, True])
def test_batched_transform_matches_reference_with_mixed_spectral_ranks(power, preserve_matrix_ops):
    torch.manual_seed(1234)
    pairs = []
    for width, kind in ((16, "regular"), (16, "zero"), (16, "dependent"), (12, "regular")):
        factor = torch.randn(4, width) * .1
        if kind == "zero":
            factor.zero_()
        if kind == "dependent":
            factor[1].copy_(factor[0])
        pairs.append((factor, torch.rand(width) + .3))
    actual = batched_metric_powers(pairs, power=power, preserve_matrix_ops=preserve_matrix_ops)
    for descriptor, (factor, diag) in zip(actual, pairs):
        expected = DiagLowRankMetricPower(factor, diag=diag, power=power)
        rows = torch.randn(8, diag.shape[0])
        torch.testing.assert_close(descriptor.mul_right(rows), expected.mul_right(rows), rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(descriptor.solve_right(rows), expected.solve_right(rows), rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(descriptor.solve_left(rows.T), expected.solve_left(rows.T), rtol=2e-5, atol=2e-6)
        torch.testing.assert_close(descriptor.to_dense(), expected.to_dense(), rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("preserve_matrix_ops", [False, True])
def test_batched_transform_failed_status_retains_checked_fallback(preserve_matrix_ops):
    torch.manual_seed(1234)
    original = torch.linalg.cholesky_ex

    def failed(*args, **kwargs):
        chol, info = original(*args, **kwargs)
        return chol, torch.ones_like(info)

    factor, diag, rows = torch.randn(4, 16) * .1, torch.ones(16) * .3, torch.randn(8, 16)
    with patch("torch.linalg.cholesky_ex", failed):
        actual = batched_metric_powers([(factor, diag)], power=.5, preserve_matrix_ops=preserve_matrix_ops)[0]
        expected = DiagLowRankMetricPower(factor, diag=diag, power=.5)
        assert actual._woodbury_cholesky.numel() == 0
        torch.testing.assert_close(actual.solve_right(rows), expected.solve_right(rows), rtol=2e-5, atol=2e-6)


def test_batched_transform_full_projection_preserves_inverse_solves():
    torch.manual_seed(1234)
    wi, wo = torch.randn(4, 16) * .1, torch.randn(12, 4) * .1
    inputs, grads = torch.randn(32, 16), torch.randn(32, 12) / 32
    pairs = [(torch.randn(4, 16) * .1, torch.ones(16) * .3),
             (torch.randn(4, 12) * .1, torch.ones(12) * .3)]
    reference = [DiagLowRankMetricPower(factor, diag=diag, power=.5) for factor, diag in pairs]
    candidate = batched_metric_powers(pairs, power=.5)
    expected = scaled_low_rank_sum([(wi, wo), (inputs, grads.T)], [1, -.2], reference, num_iters=0, prox_reg=1e-5)
    with patch("torch.cholesky_solve", wraps=torch.cholesky_solve) as calls:
        actual = scaled_low_rank_sum([(wi, wo), (inputs, grads.T)], [1, -.2], candidate, num_iters=0, prox_reg=1e-5)
    assert calls.call_count == 4
    for current, old in zip(actual, expected):
        torch.testing.assert_close(current, old, rtol=3e-4, atol=3e-6)


def test_full_projection_keeps_proximal_solves_but_removes_woodbury_solves():
    torch.manual_seed(1234)
    wi, wo = torch.randn(4, 16) * .1, torch.randn(12, 4) * .1
    x, g = torch.randn(32, 16), torch.randn(32, 12) / 32
    ci, co = torch.randn(4, 16) * .1, torch.randn(4, 12) * .1
    outputs, counts = {}, {}
    for cls in (DiagLowRankMetricPower, CachedInverseProbe):
        metrics = cls(ci, diag=torch.ones(16) * .3, power=.5), cls(co, diag=torch.ones(12) * .3, power=.5)
        with patch("torch.cholesky_solve", wraps=torch.cholesky_solve) as calls:
            outputs[cls] = scaled_low_rank_sum([(wi, wo), (x, g.T)], [1, -.2], metrics, num_iters=0, prox_reg=1e-5)
            counts[cls] = calls.call_count
    assert counts[DiagLowRankMetricPower] == 4
    assert counts[CachedInverseProbe] == 2
    for actual, expected in zip(outputs[CachedInverseProbe], outputs[DiagLowRankMetricPower]):
        torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-6)


def test_stress_checks_report_both_norm_and_elementwise_errors():
    checks = numerical_checks(torch.device("cpu"), 1234)
    assert len(checks) == 24
    assert max(check["relative_norm"] for check in checks) < 1e-4
    assert all("elementwise_failures_rtol1e4_atol1e5" in check for check in checks)


def test_benchmark_requires_complete_refresh_cycles():
    with pytest.raises(SystemExit):
        parse_args(["--steps", "11"])
    with pytest.raises(SystemExit):
        parse_args(["--diag-floor", "0"])


@pytest.mark.parametrize("zero_state", [False, True])
@pytest.mark.parametrize("pack_reductions", [False, True])
def test_packed_metric_refresh_retains_reference_and_seed_fallback(zero_state, pack_reductions):
    torch.manual_seed(1234)
    model = LoRALinear(4, 3, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(model.parameters(), model_context=model, metric_type="lowrank",
                                      lookahead_iters=0, metric_prox_reg=1e-6, min_metric_prox_reg=1e-6,
                                      scale_prox_reg_with_lr=False)
    states, factors, coefficients = [], [], []
    for width in (16, 12, 16):
        weights = torch.randn(4, width) * .1
        if zero_state:
            weights.zero_()
        states.append({"metric_A": weights.clone(), "metric_B": weights.T.contiguous().clone()})
        factors.append(torch.randn(32, width))
        coefficients.append(.05 / 32)
    packed = [{key: value.clone() for key, value in state.items()} for state in states]
    for state, factor, coefficient in zip(states, factors, coefficients):
        optimizer._update_lowrank_metric_factor_lorsum(pstate=state, local_factor=factor, beta2=.95,
                                                     stat_coefficient=coefficient, group=optimizer.param_groups[0])
    benchmark_module.packed_metric_refresh(optimizer, packed, factors, coefficients, pack_reductions=pack_reductions)
    for actual, expected in zip(packed, states):
        for key in ("metric_A", "metric_B"):
            torch.testing.assert_close(actual[key], expected[key], rtol=1e-4, atol=1e-5)


def test_failed_numerical_gate_is_recorded_not_silently_benchmarked(monkeypatch, tmp_path):
    monkeypatch.setattr(benchmark_module, "numerical_checks", lambda *_args: [])

    def failed(*_args):
        raise AssertionError("projection tolerance exceeded")

    monkeypatch.setattr(benchmark_module, "benchmark", failed)
    output = tmp_path / "failed.json"
    with pytest.raises(AssertionError, match="projection tolerance"):
        benchmark_module.main(["--device", "cpu", "--output", str(output)])
    artifact = json.loads(output.read_text(encoding="utf-8"))
    assert artifact["status"] == "numerical_gate_failed"
    assert "timings" not in artifact


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("frequency", [1, 5])
def test_cached_inverse_short_optimizer_trajectory(device, frequency):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an explicitly selected free CUDA device")
    torch.manual_seed(31)
    reference_model = LoRALinear(96, 64, rank=8, bias=False).to(device)
    candidate_model = LoRALinear(96, 64, rank=8, bias=False).to(device)
    candidate_model.load_state_dict(reference_model.state_dict())
    for model in (reference_model, candidate_model):
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name in {"lora_A", "lora_B"})
    kwargs = dict(lr=.02, lookahead_iters=0, prox_reg=1e-5,
                  betas=(0., .95), damping=1e-5, metric_type="lowrank",
                  metric_power=.5, metric_rank_multiplier=1.,
                  precondition_frequency=frequency, max_grad_norm=.5,
                  loss_reduction="mean")
    reference = ScaledPSILoraOptimizer(reference_model.parameters(), model_context=reference_model, **kwargs)
    candidate = ScaledPSILoraOptimizer(candidate_model.parameters(), model_context=candidate_model, **kwargs)
    generator = torch.Generator().manual_seed(131)
    for _ in range(30):
        inputs = torch.randn(64, 96, generator=generator).to(device)
        targets = torch.randn(64, 64, generator=generator).to(device)
        for model, optimizer, cls in (
            (reference_model, reference, DiagLowRankMetricPower),
            (candidate_model, candidate, CachedInverseProbe),
        ):
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.mse_loss(model(inputs), targets).backward()
            with patch.object(scaled_module, "DiagLowRankMetricPower", cls):
                optimizer.step()
        with torch.no_grad():
            expected, actual = reference_model(inputs), candidate_model(inputs)
            torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-5)
            old_loss = torch.nn.functional.mse_loss(expected, targets)
            new_loss = torch.nn.functional.mse_loss(actual, targets)
            torch.testing.assert_close(new_loss, old_loss, rtol=1e-5, atol=1e-6)
            for old_param, new_param in zip(reference_model.parameters(), candidate_model.parameters()):
                torch.testing.assert_close(new_param, old_param, rtol=3e-4, atol=3e-5)


@pytest.mark.parametrize("variant", ["batched_transform", "deferred_checks"])
@pytest.mark.parametrize("frequency", [1, 5])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_batched_training_short_multilayer_trajectory(variant, frequency, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an explicitly selected free CUDA device")
    torch.manual_seed(31)
    reference_model = torch.nn.Sequential(LoRALinear(96, 64, rank=8, bias=False), torch.nn.Tanh(),
                                          LoRALinear(64, 48, rank=8, bias=False)).to(device)
    candidate_model = torch.nn.Sequential(LoRALinear(96, 64, rank=8, bias=False), torch.nn.Tanh(),
                                          LoRALinear(64, 48, rank=8, bias=False)).to(device)
    candidate_model.load_state_dict(reference_model.state_dict())
    for model in (reference_model, candidate_model):
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.endswith(("lora_A", "lora_B")))
    kwargs = dict(lr=.02, lookahead_iters=0, prox_reg=1e-5, betas=(0., .95), damping=1e-5,
                  metric_type="lowrank", metric_power=.5, metric_rank_multiplier=1.,
                  precondition_frequency=frequency, max_grad_norm=.5, loss_reduction="mean")
    reference = ScaledPSILoraOptimizer(reference_model.parameters(), model_context=reference_model, **kwargs)
    candidate = BatchedTransformTrainingProbe(candidate_model.parameters(), model_context=candidate_model,
                                             transform_variant=variant, **kwargs)
    generator = torch.Generator().manual_seed(131)
    for _ in range(30):
        inputs, targets = torch.randn(64, 96, generator=generator), torch.randn(64, 48, generator=generator)
        inputs, targets = inputs.to(device), targets.to(device)
        for model, optimizer in ((reference_model, reference), (candidate_model, candidate)):
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.mse_loss(model(inputs), targets).backward()
            optimizer.step()
        with torch.no_grad():
            expected, actual = reference_model(inputs), candidate_model(inputs)
            torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-5)
            torch.testing.assert_close(torch.nn.functional.mse_loss(actual, targets),
                                       torch.nn.functional.mse_loss(expected, targets), rtol=1e-5, atol=1e-6)


def test_training_entry_provides_real_optimizer_class(monkeypatch):
    from types import SimpleNamespace

    factory = SimpleNamespace(ScaledPSILoraOptimizer=ScaledPSILoraOptimizer)
    monkeypatch.setitem(sys.modules, "hf_optimizer_utils", factory)
    monkeypatch.setattr(sys, "argv", sys.argv.copy())
    monkeypatch.setattr(sys, "path", sys.path.copy())
    calls = []
    monkeypatch.setattr(benchmark_module.runpy, "run_path", lambda path, **kwargs: calls.append((path, kwargs)))
    benchmark_module.run_qwen_training(["--transform-candidate", "batched_transform", "--do_train"])
    assert issubclass(factory.ScaledPSILoraOptimizer, BatchedTransformTrainingProbe)
    assert factory.ScaledPSILoraOptimizer.__name__ == "TrainingCandidate"
    assert sys.argv[1:] == ["--do_train"]
    assert calls[0][1] == {"run_name": "__main__"}


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("frequency", [1, 5])
@pytest.mark.parametrize("accumulation", [1, 2])
def test_shared_input_metric_trajectory_and_divergent_input_fallback(device, frequency, accumulation, monkeypatch):
    import copy

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an explicitly selected free CUDA device")

    class PairedInputs(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q = LoRALinear(32, 32, rank=4, bias=False)
            self.v = LoRALinear(32, 8, rank=4, bias=False)
            self.q2 = LoRALinear(32, 32, rank=4, bias=False)
            self.v2 = LoRALinear(32, 8, rank=4, bias=False)
            self.separate = False

        def forward(self, inputs):
            second_inputs = inputs.tanh()
            return (self.q(inputs).square().mean() + self.v(inputs * 1.1 if self.separate else inputs).square().mean()
                    + self.q2(second_inputs).square().mean()
                    + self.v2(second_inputs * 1.1 if self.separate else second_inputs).square().mean())

    torch.manual_seed(31)
    reference_model, candidate_model = PairedInputs().to(device), PairedInputs().to(device)
    candidate_model.load_state_dict(reference_model.state_dict())
    for model in (reference_model, candidate_model):
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.endswith(("lora_A", "lora_B")))
    kwargs = dict(lr=.02, lookahead_iters=0, prox_reg=1e-5, betas=(0., .95), damping=1e-5,
                  metric_type="lowrank", metric_power=.5, metric_rank_multiplier=1.,
                  precondition_frequency=frequency, max_grad_norm=.5, start_preconditioning_step=1)
    reference = ScaledPSILoraOptimizer(reference_model.parameters(), model_context=reference_model, **kwargs)
    candidate = benchmark_module.SharedInputMetricTrainingProbe(candidate_model.parameters(), model_context=candidate_model, **kwargs)
    for step in range(30):
        inputs = torch.randn(16, 32, device=device)
        for model, optimizer in ((reference_model, reference), (candidate_model, candidate)):
            model.separate = 12 <= step < 19
            if step == 8:
                optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
            optimizer.zero_grad(set_to_none=True)
            for packet in (inputs,) if accumulation == 1 else (inputs, inputs * .5):
                model(packet).backward()
            if step == 4:
                globals_dict = ScaledPSILoraOptimizer._get_preconditioner_metrics.__globals__
                original_constructor = globals_dict["DiagLowRankMetricPower"]
                calls = []

                def fail_second_descriptor(*args, **kwargs):
                    calls.append(True)
                    if len(calls) == 2:
                        raise RuntimeError("forced canonical output refresh failure")
                    return original_constructor(*args, **kwargs)

                with monkeypatch.context() as patch:
                    patch.setitem(globals_dict, "DiagLowRankMetricPower", fail_second_descriptor)
                    optimizer.step()
            else:
                optimizer.step()
        for old_parameter, new_parameter in zip(reference_model.parameters(), candidate_model.parameters()):
            torch.testing.assert_close(new_parameter, old_parameter, rtol=0., atol=0.)
        for name in ("q", "v", "q2", "v2"):
            for side in ("lora_A", "lora_B"):
                old_state = reference.state[getattr(getattr(reference_model, name), side)]
                new_state = candidate.state[getattr(getattr(candidate_model, name), side)]
                for key in ("metric_diag", "metric_A", "metric_B"):
                    torch.testing.assert_close(new_state[key], old_state[key], rtol=0., atol=0.)
        assert candidate.get_runtime_metrics()["shared_input_sides"] == (2 if step < 12 and accumulation == 1 else 0)


@pytest.mark.parametrize("clone_input", [False, True])
def test_shared_input_hooks_and_reference_input_metrics(clone_input):
    from src.psilora.optimizers.base import LoRAFactorBatch

    class CapturedInputsOptimizer(ScaledPSILoraOptimizer):
        def _step_lora_module_from_factors(self, **kwargs):
            self.captured.append({"name": kwargs["name"], "weight_in": kwargs["weight_in"],
                                  "factors": LoRAFactorBatch([kwargs["input"]], [kwargs["grad_output"]])})
            return super()._step_lora_module_from_factors(**kwargs)

    class PairedInputs(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q = LoRALinear(32, 32, rank=4, bias=False)
            self.v = LoRALinear(32, 8, rank=4, bias=False)

        def forward(self, inputs):
            return self.q(inputs).square().mean() + self.v(inputs.clone() if clone_input else inputs).square().mean()

    torch.manual_seed(0)
    model = PairedInputs()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.endswith(("lora_A", "lora_B")))
    optimizer = CapturedInputsOptimizer(model.parameters(), model_context=model, metric_type="lowrank",
                                      betas=(0., .95), lookahead_iters=0, start_preconditioning_step=1,
                                      precondition_frequency=5)
    for _ in range(6):
        optimizer.zero_grad(set_to_none=True)
        model(torch.randn(16, 32)).backward()
        optimizer.captured = []
        optimizer.step()
        groups = benchmark_module.shared_input_groups(optimizer.captured)
        assert len(groups) == (0 if clone_input else 1)
        if groups:
            assert {record["name"].rsplit(".", 1)[-1] for record in groups[0]} == {"q", "v"}
        assert torch.count_nonzero(optimizer.state[model.q.lora_A]["metric_A"]) > 0
        for key in ("metric_diag", "metric_A", "metric_B"):
            torch.testing.assert_close(optimizer.state[model.q.lora_A][key], optimizer.state[model.v.lora_A][key],
                                       rtol=0., atol=0.)


def test_training_attribution_preserves_results_and_records_cpu_intervals(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    recorder = benchmark_module.TrainingAttributionRecorder()
    measured = recorder.wrap(lambda value: value.square(), "projection")
    values = torch.tensor([1., 2.])
    torch.testing.assert_close(measured(values), values.square())
    metrics = recorder.metrics()
    assert metrics["attrib_calls_projection"] == 1
    assert metrics["attrib_host_projection_s"] >= 0
    assert "attrib_stream_projection_s" not in metrics
    assert recorder.metrics() == {}


def test_training_attribution_records_failed_operation(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    recorder = benchmark_module.TrainingAttributionRecorder()

    def failed():
        raise ValueError("intentional diagnostic failure")

    with pytest.raises(ValueError):
        recorder.wrap(failed, "transform")()
    assert recorder.metrics()["attrib_calls_transform"] == 1