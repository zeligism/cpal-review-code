"""Parity and communication coverage for distributed low-rank metric ALS."""

from datetime import timedelta
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from src.models import LoRALinear
from src.psilora.optimizers import ScaledPSILoraOptimizer
import src.psilora.utils as utils
from test_optimizer_distributed_behavior import _require_gloo, _run_distributed_worker


class _GatheredReference(ScaledPSILoraOptimizer):
    def _update_lowrank_metric_factor_lorsum(
        self, *, pstate, local_factor, beta2, stat_coefficient, group,
    ):
        metric_A, metric_B = pstate["metric_A"], pstate["metric_B"]
        current = local_factor.to(device=metric_A.device, dtype=torch.float32)
        current = current.mul(stat_coefficient ** 0.5) if stat_coefficient > 0.0 else current[:0]
        if dist.is_initialized() and dist.get_world_size() > 1:
            current = current.mul(dist.get_world_size() ** -0.5)
            current = self._all_gather_padded_metric_rows(current)
        if current.numel() > 0 and not bool(torch.count_nonzero(metric_A)):
            self._copy_lowrank_metric_factor_(
                pstate, self._seed_lowrank_metric_factor(current, rank=metric_A.shape[0]),
            )
            return
        ridge = max(self._resolve_group_prox_reg(group, "metric_prox_reg"), group["min_metric_prox_reg"])
        next_A, next_B = utils.low_rank_sum(
            [(metric_A, metric_B), (current, current.T)], [beta2, 1.0],
            num_iters=max(1, int(group["lookahead_iters"])), prox_reg=ridge,
            output_dtype=torch.float32,
        )
        self._copy_lowrank_metric_factor_(pstate, 0.5 * (next_A + next_B.T))


@pytest.mark.parametrize("num_iters", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_local_contraction_sum_matches_generic_lorsum(num_iters, dtype):
    torch.manual_seed(1234)
    weight_in = torch.randn(3, 7).to(dtype)
    weight_out = torch.randn(7, 3).to(dtype)
    local = torch.randn(13, 7).to(dtype)
    snapshots = [tensor.clone() for tensor in (weight_in, weight_out, local)]
    actual = utils.distributed_low_rank_metric_sum(
        weight_in, weight_out, local, beta2=0.95, num_iters=num_iters, prox_reg=0.03,
    )
    expected = utils.low_rank_sum(
        [(weight_in, weight_out), (local, local.T)], [0.95, 1.0],
        num_iters=num_iters, prox_reg=0.03, output_dtype=torch.float32,
    )
    for current, reference in zip(actual, expected):
        torch.testing.assert_close(current, reference, rtol=0.0, atol=0.0)
    for original, snapshot in zip((weight_in, weight_out, local), snapshots):
        torch.testing.assert_close(original, snapshot, rtol=0.0, atol=0.0)


def test_contraction_sum_retains_checked_solve_fallback(monkeypatch):
    torch.manual_seed(1234)
    factor = torch.randn(3, 7)
    local = torch.randn(13, 7)
    original = torch.linalg.cholesky_ex

    def failed_status(*args, **kwargs):
        chol, info = original(*args, **kwargs)
        return chol, torch.ones_like(info)

    monkeypatch.setattr(torch.linalg, "cholesky_ex", failed_status)
    actual = utils.distributed_low_rank_metric_sum(
        factor, factor.T, local, beta2=0.95, prox_reg=0.03,
    )
    expected = utils.low_rank_sum(
        [(factor, factor.T), (local, local.T)], [0.95, 1.0],
        prox_reg=0.03, output_dtype=torch.float32,
    )
    for current, reference in zip(actual, expected):
        assert torch.isfinite(current).all()
        torch.testing.assert_close(current, reference, rtol=0.0, atol=0.0)


def _collective_parity_worker(rank, world_size, init_file, output_dir, *, backend="gloo"):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(rank)
        device = torch.device("cuda", rank)
    dist.init_process_group(
        backend, init_method=f"file://{init_file}", rank=rank, world_size=world_size,
        timeout=timedelta(seconds=90),
    )
    try:
        max_difference = 0.0
        # Unequal rows, an empty contributing rank, beta endpoints and multiple
        # alternating turns. All scaling is per rank, not global-token weighted.
        for dtype in (torch.float64, torch.float32):
            for beta2, sweeps, empty_rank in ((0.0, 1, False), (0.95, 2, False), (1.0, 3, True)):
                torch.manual_seed(1234)
                metric = torch.randn(3, 7, dtype=dtype).to(device)
                generator = torch.Generator().manual_seed(1234 + rank)
                rows = 0 if empty_rank and rank == 0 else 7 + 4 * rank
                current = torch.randn(rows, 7, generator=generator, dtype=dtype).to(device)
                current *= (0.05 / max(rows, 1)) ** 0.5 * world_size ** -0.5
                all_current = ScaledPSILoraOptimizer._all_gather_padded_metric_rows(current)
                with patch.object(utils, "LORSUM_DTYPE", dtype):
                    expected = utils.low_rank_sum(
                        [(metric, metric.T), (all_current, all_current.T)], [beta2, 1.0],
                        num_iters=sweeps, prox_reg=0.03, output_dtype=dtype,
                    )
                    original_reduce = dist.all_reduce
                    payloads = []

                    def tracked_reduce(tensor, **kwargs):
                        payloads.append(tuple(tensor.shape))
                        return original_reduce(tensor, **kwargs)

                    with patch.object(dist, "all_reduce", tracked_reduce), patch.object(
                        dist, "all_gather", side_effect=AssertionError("steady-state ALS must not gather factors"),
                    ):
                        actual = utils.distributed_low_rank_metric_sum(
                            metric, metric.T, current, beta2=beta2, num_iters=sweeps, prox_reg=0.03,
                        )
                    assert payloads == [(3, 7), (7, 3)] * sweeps
                    for value, reference in zip(actual, expected):
                        torch.testing.assert_close(
                            value, reference, rtol=1e-11 if dtype == torch.float64 else 3e-5,
                            atol=1e-11 if dtype == torch.float64 else 3e-6,
                        )
                        max_difference = max(max_difference, float((value - reference).abs().max()))
        _test_metric_refresh_branches(rank, world_size, device)
        training_differences = [
            _test_training_parity(rank, reduction, sweeps, frequency, seed, clip, device)
            for reduction, sweeps, frequency, seed, clip in (
                ("mean", 0, 2, 31, 0.5), ("sum", 2, 2, 31, 0.5),
                ("mean", 0, 5, 31, 0.5), ("sum", 2, 2, 75, 0.0),
            )
        ]
        torch.save(
            {"backend": backend, "world_size": world_size, "max_abs_difference": max_difference, "training": training_differences},
            Path(output_dir) / f"rank{rank}.pt",
        )
    finally:
        dist.destroy_process_group()


def _test_metric_refresh_branches(rank, world_size, device=torch.device("cpu")):
    torch.manual_seed(19)
    model = LoRALinear(7, 5, rank=3, bias=False).to(device)
    opt = ScaledPSILoraOptimizer(model.parameters(), model_context=model, metric_type="lowrank", prox_reg=0.03)
    group = opt.param_groups[0]
    factor = torch.randn(5 + rank, 7, device=device)
    pstate = opt.state[model.lora_A]
    reference = {key: value.clone() for key, value in pstate.items() if torch.is_tensor(value)}
    ref_opt = _GatheredReference(model.parameters(), model_context=model, metric_type="lowrank", prox_reg=0.03)
    kwargs = dict(local_factor=factor, beta2=0.95, stat_coefficient=0.05 / factor.shape[0], group=group)
    # Initial seed must remain identical to rank-ordered gathered initialization.
    opt._update_lowrank_metric_factor_lorsum(pstate=pstate, **kwargs)
    ref_opt._update_lowrank_metric_factor_lorsum(pstate=reference, **kwargs)
    torch.testing.assert_close(pstate["metric_A"], reference["metric_A"], rtol=0.0, atol=0.0)
    for coefficient in (0.05, 0.0):
        kwargs["stat_coefficient"] = coefficient
        with patch.object(dist, "all_gather", side_effect=AssertionError("initialized metric must not gather")):
            opt._update_lowrank_metric_factor_lorsum(pstate=pstate, **kwargs)
        ref_opt._update_lowrank_metric_factor_lorsum(pstate=reference, **kwargs)
        torch.testing.assert_close(pstate["metric_A"], reference["metric_A"], rtol=3e-5, atol=3e-6)
        torch.testing.assert_close(pstate["metric_B"], pstate["metric_A"].T, rtol=0.0, atol=0.0)
    # All-empty zero state must not try to concatenate an empty list of ranks.
    pstate["metric_A"].zero_()
    pstate["metric_B"].zero_()
    opt._update_lowrank_metric_factor_lorsum(
        pstate=pstate, local_factor=factor, beta2=0.95, stat_coefficient=0.0, group=group,
    )
    assert torch.isfinite(pstate["metric_A"]).all()
    assert torch.count_nonzero(pstate["metric_A"]) == 0
    # Seed correctly when this rank has no contribution but another rank does.
    kwargs["stat_coefficient"] = 0.0 if rank == 0 else 0.05
    opt._update_lowrank_metric_factor_lorsum(pstate=pstate, **kwargs)
    assert torch.count_nonzero(pstate["metric_A"]) > 0
    # Reseeding decisions are collective even if one restored rank is zero.
    if rank == 0:
        pstate["metric_A"].zero_()
        pstate["metric_B"].copy_(pstate["metric_A"].T)
    opt._update_lowrank_metric_factor_lorsum(pstate=pstate, **{**kwargs, "stat_coefficient": 0.05})
    gathered = [torch.empty_like(pstate["metric_A"]) for _ in range(world_size)]
    dist.all_gather(gathered, pstate["metric_A"])
    for other in gathered:
        torch.testing.assert_close(pstate["metric_A"], other, rtol=0.0, atol=0.0)


def _test_training_parity(rank, reduction, sweeps, frequency, seed, clip, device=torch.device("cpu")):
    torch.manual_seed(seed)
    current_model = LoRALinear(7, 5, rank=3, bias=False).to(device)
    reference_model = LoRALinear(7, 5, rank=3, bias=False).to(device)
    reference_model.load_state_dict(current_model.state_dict())
    for model in (current_model, reference_model):
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name in {"lora_A", "lora_B"})
    kwargs = dict(
        lr=0.02, lookahead_iters=sweeps, prox_reg=0.03, betas=(0.0, 0.95), damping=0.1,
        metric_type="lowrank", metric_power=0.5, metric_rank_multiplier=1.0,
        precondition_frequency=frequency, max_grad_norm=clip, loss_reduction=reduction,
    )
    current = ScaledPSILoraOptimizer(current_model.parameters(), model_context=current_model, **kwargs)
    reference = _GatheredReference(reference_model.parameters(), model_context=reference_model, **kwargs)
    generator = torch.Generator().manual_seed(100 + rank)
    max_parameter_difference = max_loss_relative_difference = 0.0
    for _ in range(12):
        inputs = torch.randn(8 + rank, 7, generator=generator).to(device)
        targets = torch.randn(8 + rank, 5, generator=generator).to(device)
        for model, optimizer in ((current_model, current), (reference_model, reference)):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction=reduction)
            loss.backward()
            optimizer.step()
        torch.testing.assert_close(current_model(inputs), reference_model(inputs), rtol=1e-4, atol=1e-5)
        with torch.no_grad():
            current_loss = torch.nn.functional.mse_loss(current_model(inputs), targets, reduction=reduction)
            reference_loss = torch.nn.functional.mse_loss(reference_model(inputs), targets, reduction=reduction)
            relative_difference = float((current_loss - reference_loss).abs() / reference_loss.clamp_min(1e-12))
            max_loss_relative_difference = max(max_loss_relative_difference, relative_difference)
            assert relative_difference < 1e-5
        for name in ("lora_A", "lora_B"):
            parameter = getattr(current_model, name)
            expected = getattr(reference_model, name)
            torch.testing.assert_close(parameter, expected, rtol=1e-4, atol=1e-5)
            max_parameter_difference = max(max_parameter_difference, float((parameter - expected).abs().max()))
            for key in ("metric_A", "metric_B", "metric_diag"):
                torch.testing.assert_close(current.state[parameter][key], reference.state[expected][key], rtol=5e-5, atol=5e-6)
        # Replication is required for the next ALS sweep and cached transform.
        for parameter in (current_model.lora_A, current_model.lora_B):
            others = [torch.empty_like(parameter) for _ in range(dist.get_world_size())]
            dist.all_gather(others, parameter)
            for other in others:
                torch.testing.assert_close(parameter, other, rtol=0.0, atol=0.0)
    return {
        "loss_reduction": reduction, "sweeps": sweeps, "frequency": frequency,
        "seed": seed, "max_grad_norm": clip,
        "max_parameter_abs_difference": max_parameter_difference,
        "max_loss_relative_difference": max_loss_relative_difference,
    }


def test_distributed_contractions_and_training_match_gathered_reference(tmp_path):
    _require_gloo()
    _run_distributed_worker(
        _collective_parity_worker, world_size=2,
        init_file=tmp_path / "init", output_dir=tmp_path,
    )
    for rank in range(2):
        result = torch.load(tmp_path / f"rank{rank}.pt", weights_only=True)
        assert result["max_abs_difference"] < 3e-5


def _nccl_parity_worker(rank, world_size, init_file, output_dir):
    _collective_parity_worker(rank, world_size, init_file, output_dir, backend="nccl")


@pytest.mark.skipif(os.environ.get("PSILORA_TEST_NCCL") != "1", reason="opt-in idle-GPU NCCL test")
@pytest.mark.parametrize("world_size", [2, 4])
def test_nccl_contractions_and_training_match_gathered_reference(tmp_path, world_size):
    if not dist.is_nccl_available() or torch.cuda.device_count() < world_size:
        pytest.skip(f"requires {world_size} explicitly selected idle CUDA devices and NCCL")
    _run_distributed_worker(
        _nccl_parity_worker, world_size=world_size,
        init_file=tmp_path / "init", output_dir=tmp_path,
    )
    for rank in range(world_size):
        result = torch.load(tmp_path / f"rank{rank}.pt", weights_only=True)
        assert result["backend"] == "nccl"
        assert result["max_abs_difference"] < 3e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dimension,rows", [(64, 17), (1536, 8192)])
@pytest.mark.parametrize("sweeps", [1, 2])
def test_cuda_contraction_arithmetic_matches_gathered_reference(dimension, rows, sweeps):
    torch.manual_seed(1234)
    metric = torch.randn(8, dimension, device="cuda")
    factors = [torch.randn(count, dimension, device="cuda") * 0.01 for count in (rows, rows + 6)]
    full = torch.cat(factors) * 2 ** -0.5
    # Emulate the two rank contributions on one otherwise-idle CUDA device.
    local = factors[0] * 2 ** -0.5
    other = factors[1] * 2 ** -0.5
    expected = utils.low_rank_sum(
        [(metric, metric.T), (full, full.T)], [0.95, 1.0], prox_reg=0.03, num_iters=sweeps,
    )
    original_solve = utils._solve
    solve_inputs = []

    def tracked_solve(system, rhs):
        result = original_solve(system, rhs)
        solve_inputs.append(result)
        return result

    def emulate_sum(tensor, **_kwargs):
        if len(solve_inputs) % 2 == 0:
            next_out_t = metric if not solve_inputs else solve_inputs[-1]
            tensor.add_((next_out_t @ other.T) @ other)
        else:
            # Use the actual first-turn result, not the gathered-reference iterate.
            tensor.add_(other.T @ (other @ solve_inputs[-1].T))

    with patch.object(dist, "is_initialized", return_value=True), patch.object(dist, "get_world_size", return_value=2), patch.object(dist, "all_reduce", emulate_sum), patch.object(utils, "_solve", tracked_solve):
        actual = utils.distributed_low_rank_metric_sum(
            metric, metric.T, local, beta2=0.95, prox_reg=0.03, num_iters=sweeps,
        )
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value, reference, rtol=3e-5, atol=3e-6)