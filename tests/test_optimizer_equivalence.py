import torch
import pytest

import src.psilora.optimizers.scaled as scaled_module
from src.models import LoRALinear
from src.psilora.optimizers import (
    AdamWWithPreconditionedLora,
    PSILORA_MODULE_KEY,
    PSILoraAsyncOptimizer,
    PSILoraOptimizer,
    PSILoraOptimizerProj,
    SGDWithPreconditionedLora,
    ScaledPSILoraAsyncOptimizer,
    ScaledPSILoraOptimizer,
)
from src.psilora.utils import (
    DiagLowRankMetricPower,
    _scaled_low_rank_sum_diagonal_two_factor,
    _solve,
    _solve_spd,
    low_rank_sum,
    precond_lora_grad_,
    row_gram_low_rank_factorization,
    scaled_low_rank_sum,
)


def _clone_lora_linear(model: LoRALinear) -> LoRALinear:
    clone = LoRALinear(
        in_features=model.in_features,
        out_features=model.out_features,
        rank=model.rank,
        bias=False,
    )
    clone.load_state_dict(model.state_dict())
    return clone


def _legacy_clip_coef(input: torch.Tensor, grad_output: torch.Tensor, max_grad_norm: float) -> float:
    norm_sq = torch.sum((input @ input.T) * (grad_output @ grad_output.T)).item()
    return min(max_grad_norm / (norm_sq ** 0.5 + 1e-6), 1.0)


class _LegacyScaledPSILoraOptimizer(ScaledPSILoraOptimizer):
    @staticmethod
    def _uses_production_fp32_path(group: dict) -> bool:
        return False


def _run_scaled_steps(
    *,
    model: LoRALinear,
    optimizer: ScaledPSILoraOptimizer,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
) -> None:
    for inputs, targets in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
        loss.backward()
        optimizer.step()


def _freeze_non_lora_params(model: LoRALinear) -> None:
    for name, param in model.named_parameters():
        if name not in {"lora_A", "lora_B"}:
            param.requires_grad_(False)


def _solve_with_jitter(matrix: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
    return torch.linalg.solve(matrix + eye.mul(1e-6), rhs)


def _assert_seen_prox_reg(values: list[float], expected: float) -> None:
    assert any(value == pytest.approx(expected) for value in values)


def test_rplora_preconditioned_gradients_match_official_equations() -> None:
    torch.manual_seed(19)
    weight_in = torch.randn(3, 7, requires_grad=True)
    weight_out = torch.randn(5, 3, requires_grad=True)
    grad_in = torch.randn_like(weight_in)
    grad_out = torch.randn_like(weight_out)
    regularization = 2e-3
    identity = torch.eye(3)
    expected_in = torch.linalg.solve(
        weight_out.detach().T @ weight_out.detach() + regularization * identity,
        grad_in,
    )
    expected_out = torch.linalg.solve(
        weight_in.detach() @ weight_in.detach().T + regularization * identity,
        grad_out.T,
    ).T
    weight_in.grad = grad_in.clone()
    weight_out.grad = grad_out.clone()

    attempts, failures = precond_lora_grad_(weight_in, weight_out, prox_reg=regularization)

    assert attempts == 2
    assert failures == 0
    assert torch.allclose(weight_in.grad, expected_in, atol=1e-6, rtol=1e-5)
    assert torch.allclose(weight_out.grad, expected_out, atol=1e-6, rtol=1e-5)


def test_rplora_singular_gram_uses_official_identity_fallback() -> None:
    weight_in = torch.zeros(2, 4, requires_grad=True)
    weight_out = torch.zeros(3, 2, requires_grad=True)
    grad_in = torch.randn_like(weight_in)
    grad_out = torch.randn_like(weight_out)
    weight_in.grad = grad_in.clone()
    weight_out.grad = grad_out.clone()

    attempts, failures = precond_lora_grad_(weight_in, weight_out, prox_reg=0.0)

    assert attempts == 2
    assert failures == 2
    assert torch.equal(weight_in.grad, grad_in)
    assert torch.equal(weight_out.grad, grad_out)


def test_rplora_sgd_step_matches_official_scaled_gradient_descent() -> None:
    torch.manual_seed(23)
    model = LoRALinear(in_features=7, out_features=5, rank=3, bias=False)
    _freeze_non_lora_params(model)
    model.lora_A.data.normal_()
    model.lora_B.data.normal_()
    grad_in = torch.randn_like(model.lora_A)
    grad_out = torch.randn_like(model.lora_B)
    model.lora_A.grad = grad_in.clone()
    model.lora_B.grad = grad_out.clone()
    weight_in_before = model.lora_A.detach().clone()
    weight_out_before = model.lora_B.detach().clone()
    learning_rate = 0.04
    regularization = 1e-3
    identity = torch.eye(model.rank)
    expected_in = weight_in_before - learning_rate * torch.linalg.solve(
        weight_out_before.T @ weight_out_before + regularization * identity,
        grad_in,
    )
    expected_out = weight_out_before - learning_rate * torch.linalg.solve(
        weight_in_before @ weight_in_before.T + regularization * identity,
        grad_out.T,
    ).T
    optimizer = SGDWithPreconditionedLora(
        model.parameters(),
        model_context=model,
        lr=learning_rate,
        prox_reg=regularization,
        momentum=0.0,
        max_grad_norm=0.0,
    )

    optimizer.step()

    assert optimizer.get_preconditioner_metrics() == {
        "rplora_precondition_attempts": 2,
        "rplora_euclidean_fallbacks": 0,
        "rplora_euclidean_fallback_rate": 0.0,
    }
    assert torch.allclose(model.lora_A, expected_in, atol=1e-6, rtol=1e-5)
    assert torch.allclose(model.lora_B, expected_out, atol=1e-6, rtol=1e-5)


def test_rplora_adamw_step_matches_official_precondition_then_adam() -> None:
    torch.manual_seed(29)
    model = LoRALinear(in_features=7, out_features=5, rank=3, bias=False)
    _freeze_non_lora_params(model)
    model.lora_A.data.normal_()
    model.lora_B.data.normal_()
    grad_in = torch.randn_like(model.lora_A)
    grad_out = torch.randn_like(model.lora_B)
    model.lora_A.grad = grad_in.clone()
    model.lora_B.grad = grad_out.clone()
    weight_in_before = model.lora_A.detach().clone()
    weight_out_before = model.lora_B.detach().clone()
    learning_rate = 3e-4
    regularization = 1e-3
    beta1, beta2 = 0.8, 0.95
    eps = 1e-7
    identity = torch.eye(model.rank)
    preconditioned_in = torch.linalg.solve(
        weight_out_before.T @ weight_out_before + regularization * identity,
        grad_in,
    )
    preconditioned_out = torch.linalg.solve(
        weight_in_before @ weight_in_before.T + regularization * identity,
        grad_out.T,
    ).T

    def expected_first_step(parameter: torch.Tensor, gradient: torch.Tensor) -> torch.Tensor:
        exp_avg = (1.0 - beta1) * gradient
        exp_avg_sq = (1.0 - beta2) * gradient.square()
        return parameter - learning_rate * exp_avg / (exp_avg_sq.sqrt() + eps)

    expected_in = expected_first_step(weight_in_before, preconditioned_in)
    expected_out = expected_first_step(weight_out_before, preconditioned_out)
    optimizer = AdamWWithPreconditionedLora(
        model.parameters(),
        model_context=model,
        lr=learning_rate,
        prox_reg=regularization,
        betas=(beta1, beta2),
        eps=eps,
        weight_decay=0.0,
        max_grad_norm=0.0,
        correct_bias=False,
    )

    optimizer.step()

    assert torch.allclose(model.lora_A, expected_in, atol=1e-6, rtol=1e-5)
    assert torch.allclose(model.lora_B, expected_out, atol=1e-6, rtol=1e-5)


def test_rplora_does_not_capture_unused_activation_factors() -> None:
    model = LoRALinear(in_features=7, out_features=5, rank=3, bias=False)
    _freeze_non_lora_params(model)
    optimizer = AdamWWithPreconditionedLora(
        model.parameters(),
        model_context=model,
        lr=1e-3,
        prox_reg=1e-3,
    )

    model(torch.randn(4, 7)).sum().backward()

    assert not optimizer.inputs
    assert not optimizer.grad_outputs
    assert not optimizer._factor_batches


@torch.no_grad()
def _manual_legacy_scaled_fista_step(optimizer: ScaledPSILoraOptimizer) -> None:
    group = optimizer.param_groups[0]
    lr = group["lr"]
    beta1, _ = group["betas"]
    group["step"] = group.get("step", 0) + 1
    max_grad_norm = group["max_grad_norm"]
    clip_coef = 1.0

    if max_grad_norm > 0.0:
        clip_coef = optimizer.clip_grads_(
            max_grad_norm,
            use_metric=False,
            use_lora_norm=False,
        )

    for name, module in optimizer.lora_modules.items():
        key = getattr(module, PSILORA_MODULE_KEY, name)
        input = optimizer.inputs.pop(key, None)
        grad_output = optimizer.grad_outputs.pop(key, None)
        optimizer.is_stale_grad_outputs[key] = True

        weight_in, weight_out = optimizer.get_lora_weights(module)
        optimizer._init_buffers(weight_in, weight_out)
        if input is None or grad_output is None:
            if weight_in.grad is None or weight_out.grad is None:
                continue
            optimizer._record_fallback_step()
            optimizer.sgd_step_(weight_in, lr)
            optimizer.sgd_step_(weight_out, lr)
            continue

        input = input.to(device=weight_in.device)
        grad_output = grad_output.to(device=weight_in.device)
        if input.dtype != torch.float32:
            input = input.to(dtype=torch.float32)
        if grad_output.dtype != torch.float32:
            grad_output = grad_output.to(dtype=torch.float32)
        if clip_coef != 1.0:
            input = input.mul(clip_coef)
        lr_step = group["lr"]

        metric_in, metric_out = optimizer.update_stats_and_get_preconditioner_metrics(
            weight_in, weight_out, input, grad_output
        )

        prox_reg = (
            group["lr"] * optimizer.defaults["prox_reg"]
            if optimizer.defaults["scale_prox_reg_with_lr"]
            else optimizer.defaults["prox_reg"]
        )
        prox_reg = max(prox_reg, 1e-5)

        pstate_in = optimizer.state[weight_in]
        pstate_out = optimizer.state[weight_out]
        if "prev" not in pstate_in and "prev" not in pstate_out:
            pstate_in["prev"] = weight_in.clone().detach()
            pstate_out["prev"] = weight_out.clone().detach()

        weight_in_proj, weight_out_proj = scaled_low_rank_sum(
            factors=[
                (weight_in, weight_out),
                (input, grad_output.T),
            ],
            coefficients=[1.0, -lr_step],
            metrics=(metric_in, metric_out),
            num_iters=optimizer.defaults["lookahead_iters"],
            prox_reg=prox_reg,
        )

        weight_in_heavyball, weight_out_heavyball = low_rank_sum(
            factors=(
                (weight_in_proj, weight_out_proj),
                (pstate_in["prev"], pstate_out["prev"]),
            ),
            coefficients=(1.0 + beta1, -beta1),
            num_iters=optimizer.defaults["lookahead_iters"],
            prox_reg=prox_reg,
        )

        pstate_in["prev"] = weight_in_proj.clone().detach()
        pstate_out["prev"] = weight_out_proj.clone().detach()
        weight_in.copy_(weight_in_heavyball)
        weight_out.copy_(weight_out_heavyball)


def test_psilora_step_matches_explicit_low_rank_sum_update() -> None:
    torch.manual_seed(13)
    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    optimizer = PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.07,
        lookahead_iters=2,
        prox_reg=0.03,
        momentum=0.0,
        dampening=0.0,
    )

    inputs = torch.randn(7, 5)
    targets = torch.randn(7, 4)
    loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
    loss.backward()

    module_key = getattr(model, PSILORA_MODULE_KEY)
    cached_input = optimizer.inputs[module_key].detach().clone()
    cached_grad_output = optimizer.grad_outputs[module_key].detach().clone()
    weight_in_before = model.lora_A.detach().clone()
    weight_out_before = model.lora_B.detach().clone()

    lr = optimizer.param_groups[0]["lr"]
    dampening = optimizer.param_groups[0]["dampening"]
    expected_in, expected_out = low_rank_sum(
        factors=(
            (weight_in_before, weight_out_before),
            (cached_input.to(weight_in_before.dtype), cached_grad_output.T.to(weight_in_before.dtype)),
        ),
        coefficients=(1.0, -lr * (1.0 - dampening)),
        num_iters=optimizer.defaults["lookahead_iters"],
        prox_reg=lr * optimizer.defaults["prox_reg"],
    )

    optimizer.step()

    assert torch.allclose(model.lora_A, expected_in, atol=1e-6, rtol=0.0)
    assert torch.allclose(model.lora_B, expected_out, atol=1e-6, rtol=0.0)
    assert optimizer.fallback_step_count == 0


def test_psilora_step_matches_expected_update_with_gradient_clipping() -> None:
    torch.manual_seed(131)
    max_grad_norm = 0.05
    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    optimizer = PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.07,
        lookahead_iters=2,
        prox_reg=0.03,
        momentum=0.0,
        dampening=0.0,
        max_grad_norm=max_grad_norm,
    )

    inputs = torch.randn(7, 5)
    targets = torch.randn(7, 4)
    loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
    loss.backward()

    module_key = getattr(model, PSILORA_MODULE_KEY)
    cached_input = optimizer.inputs[module_key].detach().clone()
    cached_grad_output = optimizer.grad_outputs[module_key].detach().clone()
    weight_in_before = model.lora_A.detach().clone()
    weight_out_before = model.lora_B.detach().clone()

    lr = optimizer.param_groups[0]["lr"]
    dampening = optimizer.param_groups[0]["dampening"]
    clip_coef = _legacy_clip_coef(cached_input, cached_grad_output, max_grad_norm=max_grad_norm)
    assert clip_coef < 1.0

    expected_in, expected_out = low_rank_sum(
        factors=(
            (weight_in_before, weight_out_before),
            (cached_input.to(weight_in_before.dtype), cached_grad_output.T.to(weight_in_before.dtype)),
        ),
        coefficients=(1.0, -lr * (1.0 - dampening) * clip_coef),
        num_iters=optimizer.defaults["lookahead_iters"],
        prox_reg=lr * optimizer.defaults["prox_reg"],
    )

    optimizer.step()

    assert torch.allclose(model.lora_A, expected_in, atol=1e-6, rtol=0.0)
    assert torch.allclose(model.lora_B, expected_out, atol=1e-6, rtol=0.0)


def test_psilora_gradient_accumulation_matches_single_batch_factor_update() -> None:
    torch.manual_seed(140)
    baseline = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    model_full = _clone_lora_linear(baseline)
    model_accum = _clone_lora_linear(baseline)

    kwargs = dict(
        lr=0.05,
        lookahead_iters=2,
        prox_reg=0.03,
        momentum=0.0,
        dampening=0.0,
    )
    optimizer_full = PSILoraOptimizer(model_full.parameters(), model_context=model_full, **kwargs)
    optimizer_accum = PSILoraOptimizer(model_accum.parameters(), model_context=model_accum, **kwargs)

    generator = torch.Generator().manual_seed(141)
    batches = [
        (torch.randn(3, 5, generator=generator), torch.randn(3, 4, generator=generator)),
        (torch.randn(4, 5, generator=generator), torch.randn(4, 4, generator=generator)),
    ]
    full_inputs = torch.cat([inputs for inputs, _ in batches], dim=0)
    full_targets = torch.cat([targets for _, targets in batches], dim=0)
    total_rows = full_inputs.shape[0]

    torch.nn.functional.mse_loss(model_full(full_inputs), full_targets, reduction="mean").backward()
    optimizer_full.step()

    for inputs, targets in batches:
        loss = torch.nn.functional.mse_loss(model_accum(inputs), targets, reduction="mean")
        loss = loss * (inputs.shape[0] / total_rows)
        loss.backward()
    optimizer_accum.step()

    assert torch.allclose(model_accum.lora_A, model_full.lora_A, atol=1e-6, rtol=1e-6)
    assert torch.allclose(model_accum.lora_B, model_full.lora_B, atol=1e-6, rtol=1e-6)


def test_scaled_psilora_gradient_accumulation_matches_single_batch_factor_update() -> None:
    torch.manual_seed(142)
    baseline = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    model_full = _clone_lora_linear(baseline)
    model_accum = _clone_lora_linear(baseline)

    kwargs = dict(
        lr=0.03,
        lookahead_iters=1,
        prox_reg=1e-2,
        betas=(0.0, 0.5),
        damping=0.1,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=0.5,
        loss_reduction="mean",
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )
    optimizer_full = ScaledPSILoraOptimizer(model_full.parameters(), model_context=model_full, **kwargs)
    optimizer_accum = ScaledPSILoraOptimizer(model_accum.parameters(), model_context=model_accum, **kwargs)

    generator = torch.Generator().manual_seed(143)
    batches = [
        (torch.randn(3, 5, generator=generator), torch.randn(3, 4, generator=generator)),
        (torch.randn(4, 5, generator=generator), torch.randn(4, 4, generator=generator)),
    ]
    full_inputs = torch.cat([inputs for inputs, _ in batches], dim=0)
    full_targets = torch.cat([targets for _, targets in batches], dim=0)
    total_rows = full_inputs.shape[0]

    torch.nn.functional.mse_loss(model_full(full_inputs), full_targets, reduction="mean").backward()
    optimizer_full.step()

    for inputs, targets in batches:
        loss = torch.nn.functional.mse_loss(model_accum(inputs), targets, reduction="mean")
        loss = loss * (inputs.shape[0] / total_rows)
        loss.backward()
    optimizer_accum.step()

    assert torch.allclose(model_accum.lora_A, model_full.lora_A, atol=1e-5, rtol=1e-5)
    assert torch.allclose(model_accum.lora_B, model_full.lora_B, atol=1e-5, rtol=1e-5)
    assert torch.allclose(
        optimizer_accum.state[model_accum.lora_A]["metric"],
        optimizer_full.state[model_full.lora_A]["metric"],
        atol=1e-6,
        rtol=1e-6,
    )
    assert torch.allclose(
        optimizer_accum.state[model_accum.lora_B]["metric"],
        optimizer_full.state[model_full.lora_B]["metric"],
        atol=1e-6,
        rtol=1e-6,
    )


def test_low_rank_sum_does_not_mutate_input_factors() -> None:
    torch.manual_seed(2026)
    weight_in = torch.randn(3, 6)
    weight_out = torch.randn(5, 3)
    grad_factor_in = torch.randn(4, 6)
    grad_factor_out = torch.randn(5, 4)

    before = (
        weight_in.clone(),
        weight_out.clone(),
        grad_factor_in.clone(),
        grad_factor_out.clone(),
    )

    low_rank_sum(
        factors=((weight_in, weight_out), (grad_factor_in, grad_factor_out)),
        coefficients=(1.0, -0.1),
        num_iters=2,
        prox_reg=1e-2,
    )

    assert torch.allclose(weight_in, before[0], atol=0.0, rtol=0.0)
    assert torch.allclose(weight_out, before[1], atol=0.0, rtol=0.0)
    assert torch.allclose(grad_factor_in, before[2], atol=0.0, rtol=0.0)
    assert torch.allclose(grad_factor_out, before[3], atol=0.0, rtol=0.0)


def test_low_rank_sum_zero_iters_returns_one_shot_solution() -> None:
    torch.manual_seed(2027)
    weight_in = torch.randn(3, 6)
    weight_out = torch.randn(5, 3)
    grad_factor_in = torch.randn(4, 6)
    grad_factor_out = torch.randn(5, 4)
    coefficients = (1.0, -0.17)
    prox_reg = 3e-2

    next_in, next_out = low_rank_sum(
        factors=((weight_in, weight_out), (grad_factor_in, grad_factor_out)),
        coefficients=coefficients,
        num_iters=0,
        prox_reg=prox_reg,
    )

    eye = torch.eye(weight_in.shape[0], dtype=torch.float32)
    expected_in_pivot = weight_in.mul(prox_reg)
    expected_in_pivot = expected_in_pivot.add((weight_out.T @ weight_out) @ weight_in, alpha=coefficients[0])
    expected_in_pivot = expected_in_pivot.add(
        (weight_out.T @ grad_factor_out) @ grad_factor_in,
        alpha=coefficients[1],
    )
    expected_in = _solve_with_jitter(weight_out.T @ weight_out + eye.mul(prox_reg), expected_in_pivot)

    expected_out_pivot = weight_out.mul(prox_reg)
    expected_out_pivot = expected_out_pivot.add(weight_out @ (weight_in @ weight_in.T), alpha=coefficients[0])
    expected_out_pivot = expected_out_pivot.add(
        grad_factor_out @ (grad_factor_in @ weight_in.T),
        alpha=coefficients[1],
    )
    expected_out = _solve_with_jitter(weight_in @ weight_in.T + eye.mul(prox_reg), expected_out_pivot.T).T

    assert not torch.allclose(next_in, weight_in)
    assert not torch.allclose(next_out, weight_out)
    assert torch.allclose(next_in, expected_in, atol=1e-6, rtol=1e-6)
    assert torch.allclose(next_out, expected_out, atol=1e-6, rtol=1e-6)


def test_low_rank_sum_zero_iters_updates_rank_one_momentum_from_zero_output_factor() -> None:
    torch.manual_seed(2028)
    momentum_in = torch.randn(1, 6)
    momentum_out = torch.zeros(5, 1)
    grad_factor_in = torch.randn(4, 6)
    grad_factor_out = torch.randn(5, 4)

    _, next_out = low_rank_sum(
        factors=((momentum_in, momentum_out), (grad_factor_in, grad_factor_out)),
        coefficients=(0.9, 0.1),
        num_iters=0,
        prox_reg=1e-2,
    )

    assert next_out.norm() > 0.0
    assert not torch.allclose(next_out, momentum_out)


def test_async_spd_solve_matches_checked_solve_for_rank_deficient_gram() -> None:
    torch.manual_seed(71)
    factor = torch.randn(2, 4)
    gram = factor.T @ factor
    rhs = torch.randn(4, 7)
    ridge = 3e-2

    expected = _solve(gram + torch.eye(gram.shape[0]).mul(ridge), rhs)
    actual = _solve_spd(gram.clone(), rhs, ridge=ridge)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("num_iters", [0, 1])
def test_diagonal_two_factor_specialization_matches_generic_projection(num_iters: int) -> None:
    torch.manual_seed(72)
    weight_in = torch.randn(3, 7)
    weight_out = torch.randn(5, 3)
    input = torch.randn(11, 7)
    grad_output = torch.randn(11, 5)
    metric_in = torch.rand(7).add_(0.5)
    metric_out = torch.rand(5).add_(0.5)
    coefficient = -0.07
    prox_reg = 2e-3

    expected = scaled_low_rank_sum(
        factors=[(weight_in, weight_out), (input, grad_output.T)],
        coefficients=[1.0, coefficient],
        metrics=(metric_in, metric_out),
        num_iters=num_iters,
        prox_reg=prox_reg,
    )
    actual = _scaled_low_rank_sum_diagonal_two_factor(
        weight_in,
        weight_out,
        input,
        grad_output,
        metric_in,
        metric_out,
        torch.tensor(coefficient),
        torch.tensor(prox_reg),
        num_iters > 0,
    )

    torch.testing.assert_close(actual[0], expected[0], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(actual[1], expected[1], rtol=1e-5, atol=1e-6)


def test_low_rank_sum_and_scaled_low_rank_sum_support_output_dtype_override() -> None:
    torch.manual_seed(71)
    weight_in = torch.randn(3, 6, dtype=torch.float16)
    weight_out = torch.randn(5, 3, dtype=torch.float16)
    grad_factor_in = torch.randn(4, 6, dtype=torch.float16)
    grad_factor_out = torch.randn(5, 4, dtype=torch.float16)

    low_rank_default = low_rank_sum(
        factors=((weight_in, weight_out), (grad_factor_in, grad_factor_out)),
        coefficients=(1.0, -0.1),
        num_iters=1,
        prox_reg=1e-2,
    )
    assert low_rank_default[0].dtype == torch.float16
    assert low_rank_default[1].dtype == torch.float16

    low_rank_fp32 = low_rank_sum(
        factors=((weight_in, weight_out), (grad_factor_in, grad_factor_out)),
        coefficients=(1.0, -0.1),
        num_iters=1,
        prox_reg=1e-2,
        output_dtype=torch.float32,
    )
    assert low_rank_fp32[0].dtype == torch.float32
    assert low_rank_fp32[1].dtype == torch.float32

    metric_in = torch.ones(weight_in.shape[1], dtype=torch.float32)
    metric_out = torch.ones(weight_out.shape[0], dtype=torch.float32)
    scaled_default = scaled_low_rank_sum(
        factors=((weight_in, weight_out), (grad_factor_in, grad_factor_out)),
        coefficients=(1.0, -0.1),
        metrics=(metric_in, metric_out),
        num_iters=1,
        prox_reg=1e-2,
    )
    assert scaled_default[0].dtype == torch.float16
    assert scaled_default[1].dtype == torch.float16

    scaled_fp32 = scaled_low_rank_sum(
        factors=((weight_in, weight_out), (grad_factor_in, grad_factor_out)),
        coefficients=(1.0, -0.1),
        metrics=(metric_in, metric_out),
        num_iters=1,
        prox_reg=1e-2,
        output_dtype=torch.float32,
    )
    assert scaled_fp32[0].dtype == torch.float32
    assert scaled_fp32[1].dtype == torch.float32


def test_scaled_psilora_uses_dedicated_update_momentum_and_metric_prox_regs(monkeypatch) -> None:
    torch.manual_seed(72)
    seen_low_rank_prox_regs: list[float] = []
    seen_scaled_prox_regs: list[float] = []

    original_low_rank_sum = scaled_module.low_rank_sum
    original_scaled_low_rank_sum = scaled_module.scaled_low_rank_sum

    def capture_low_rank_sum(*args, **kwargs):
        seen_low_rank_prox_regs.append(float(kwargs["prox_reg"]))
        return original_low_rank_sum(*args, **kwargs)

    def capture_scaled_low_rank_sum(*args, **kwargs):
        seen_scaled_prox_regs.append(float(kwargs["prox_reg"]))
        return original_scaled_low_rank_sum(*args, **kwargs)

    monkeypatch.setattr(scaled_module, "low_rank_sum", capture_low_rank_sum)
    monkeypatch.setattr(scaled_module, "scaled_low_rank_sum", capture_scaled_low_rank_sum)

    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    _freeze_non_lora_params(model)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        prox_reg=9e-2,
        update_prox_reg=1e-3,
        momentum_prox_reg=2e-6,
        metric_prox_reg=3e-3,
        min_metric_prox_reg=0.0,
        min_momentum_prox_reg=2e-3,
        min_update_prox_reg=0.0,
        betas=(0.9, 0.9),
        damping=1e-4,
        metric_type="lowrank",
        kfac_metric=True,
        metric_power=0.5,
        loss_reduction="mean",
        scale_prox_reg_with_lr=False,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )
    batches = [
        (torch.randn(3, 5), torch.randn(3, 4)),
        (torch.randn(3, 5), torch.randn(3, 4)),
    ]
    _run_scaled_steps(model=model, optimizer=optimizer, batches=batches)

    _assert_seen_prox_reg(seen_scaled_prox_regs, 1e-3)
    _assert_seen_prox_reg(seen_low_rank_prox_regs, 2e-3)
    _assert_seen_prox_reg(seen_low_rank_prox_regs, 3e-3)
    assert optimizer.defaults["prox_reg"] == pytest.approx(1e-3)


@pytest.mark.parametrize(("beta1", "expected_factor_count"), [(0.0, 2), (0.9, 3)])
def test_scaled_psilora_omits_zero_momentum_projection_factor(
    monkeypatch,
    beta1: float,
    expected_factor_count: int,
) -> None:
    factor_counts: list[int] = []
    original_scaled_low_rank_sum = scaled_module.scaled_low_rank_sum

    def capture_scaled_low_rank_sum(*args, **kwargs):
        factor_counts.append(len(kwargs["factors"]))
        return original_scaled_low_rank_sum(*args, **kwargs)

    monkeypatch.setattr(scaled_module, "scaled_low_rank_sum", capture_scaled_low_rank_sum)

    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    _freeze_non_lora_params(model)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(beta1, 0.99),
        damping=1e-5,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=0.5,
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    loss = torch.nn.functional.mse_loss(model(torch.randn(8, 5)), torch.randn(8, 4))
    loss.backward()
    optimizer.step()

    assert factor_counts == [expected_factor_count]


def test_scaled_low_rank_sum_metric_solve_can_follow_sample_contraction() -> None:
    torch.manual_seed(73)
    rank = 3
    in_features = 7
    out_features = 5
    factor_rows = 11
    weight_in = torch.randn(rank, in_features)
    weight_out = torch.randn(out_features, rank)
    factor_in = torch.randn(factor_rows, in_features)
    factor_out = torch.randn(out_features, factor_rows)
    metric_in = DiagLowRankMetricPower(
        torch.randn(2, in_features),
        diag=torch.rand(in_features).add(0.5),
        power=0.5,
    )
    metric_out = DiagLowRankMetricPower(
        torch.randn(2, out_features),
        diag=torch.rand(out_features).add(0.5),
        power=0.5,
    )

    precondition_first_in = (weight_out.T @ factor_out) @ metric_in.solve_right(factor_in)
    contract_first_in = metric_in.solve_right((weight_out.T @ factor_out) @ factor_in)
    assert torch.allclose(contract_first_in, precondition_first_in, atol=1e-5, rtol=1e-5)

    precondition_first_out = metric_out.solve_left(factor_out) @ (factor_in @ weight_in.T)
    contract_first_out = metric_out.solve_left(factor_out @ (factor_in @ weight_in.T))
    assert torch.allclose(contract_first_out, precondition_first_out, atol=1e-5, rtol=1e-5)


def test_scaled_psilora_metric_update_uses_clipped_factors() -> None:
    torch.manual_seed(314)
    max_grad_norm = 0.05
    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.0, 0.0),
        damping=0.0,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=1.0,
        loss_reduction="mean",
        max_grad_norm=max_grad_norm,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    inputs = torch.randn(7, 5)
    targets = torch.randn(7, 4)
    loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
    loss.backward()

    module_key = getattr(model, PSILORA_MODULE_KEY)
    cached_input = optimizer.inputs[module_key].detach().clone()
    cached_grad_output = optimizer.grad_outputs[module_key].detach().clone()
    clip_coef = _legacy_clip_coef(cached_input, cached_grad_output, max_grad_norm=max_grad_norm)
    assert clip_coef < 1.0

    batch_size = cached_input.shape[0]
    expected_metric_in = cached_input.square().sum(dim=0).mul(clip_coef ** 2 / batch_size)
    expected_metric_out = cached_grad_output.square().sum(dim=0).mul(batch_size)

    optimizer.step()

    metric_in = optimizer.state[model.lora_A]["metric"]
    metric_out = optimizer.state[model.lora_B]["metric"]
    assert torch.allclose(metric_in, expected_metric_in.to(metric_in.dtype), atol=1e-6, rtol=0.0)
    assert torch.allclose(metric_out, expected_metric_out.to(metric_out.dtype), atol=1e-6, rtol=0.0)


def test_scaled_psilora_naive_momentum_matches_legacy_f3_prox_step() -> None:
    torch.manual_seed(2718)
    lr = 0.03
    beta1 = 0.6
    damping = 0.25
    base_prox_reg = 1e-2
    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    with torch.no_grad():
        model.lora_B.normal_(mean=0.0, std=0.1)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=lr,
        lookahead_iters=0,
        prox_reg=base_prox_reg,
        betas=(beta1, 0.0),
        damping=damping,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=0.5,
        scaled_momentum_mode="naive",
        loss_reduction="mean",
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    inputs = torch.randn(7, 5)
    targets = torch.randn(7, 4)
    loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
    loss.backward()

    module_key = getattr(model, PSILORA_MODULE_KEY)
    cached_input = optimizer.inputs[module_key].detach().to(dtype=torch.float32)
    cached_grad_output = optimizer.grad_outputs[module_key].detach().to(dtype=torch.float32)
    weight_in_before = model.lora_A.detach().to(dtype=torch.float32).clone()
    weight_out_before = model.lora_B.detach().to(dtype=torch.float32).clone()
    initial_buf_in = torch.randn_like(weight_in_before)
    initial_buf_out = torch.randn_like(weight_out_before)
    optimizer.state[model.lora_A]["momentum_buffer"] = initial_buf_in.clone()
    optimizer.state[model.lora_B]["momentum_buffer"] = initial_buf_out.clone()

    batch_size = cached_input.shape[0]
    metric_in = cached_input.square().sum(dim=0).div(batch_size).add(damping).sqrt()
    metric_out = cached_grad_output.square().sum(dim=0).mul(batch_size).add(damping).sqrt()
    raw_grad_in = (cached_grad_output @ weight_out_before).T @ cached_input
    raw_grad_out = cached_grad_output.T @ (cached_input @ weight_in_before.T)
    precond_grad_in = raw_grad_in * metric_in.reciprocal().view(1, -1)
    precond_grad_out = metric_out.reciprocal().view(-1, 1) * raw_grad_out
    expected_buf_in = initial_buf_in.mul(beta1).add(precond_grad_in, alpha=1.0 - beta1)
    expected_buf_out = initial_buf_out.mul(beta1).add(precond_grad_out, alpha=1.0 - beta1)

    prox_reg = max(lr * base_prox_reg, optimizer.defaults["min_update_prox_reg"])
    eye = torch.eye(weight_in_before.shape[0], dtype=torch.float32)
    gram_out = weight_out_before.T @ (metric_out.view(-1, 1) * weight_out_before)
    expected_in_pivot = gram_out @ weight_in_before
    expected_in_pivot = expected_in_pivot.add(weight_in_before, alpha=prox_reg)
    expected_in_pivot = expected_in_pivot.add(expected_buf_in, alpha=-lr)
    expected_in = torch.linalg.solve(gram_out + eye.mul(prox_reg), expected_in_pivot)

    gram_in = weight_in_before @ (weight_in_before * metric_in.view(1, -1)).T
    expected_out_pivot = weight_out_before @ gram_in
    expected_out_pivot = expected_out_pivot.add(weight_out_before, alpha=prox_reg)
    expected_out_pivot = expected_out_pivot.add(expected_buf_out, alpha=-lr)
    expected_out = torch.linalg.solve(gram_in + eye.mul(prox_reg), expected_out_pivot.T).T

    optimizer.step()

    state_in = optimizer.state[model.lora_A]
    state_out = optimizer.state[model.lora_B]
    assert torch.allclose(state_in["momentum_buffer"], expected_buf_in, atol=1e-6, rtol=0.0)
    assert torch.allclose(state_out["momentum_buffer"], expected_buf_out, atol=1e-6, rtol=0.0)
    assert torch.allclose(model.lora_A, expected_in, atol=1e-6, rtol=0.0)
    assert torch.allclose(model.lora_B, expected_out, atol=1e-5, rtol=0.0)


def test_scaled_psilora_diagonal_metric_state_stays_raw_and_returns_transformed_workspace() -> None:
    torch.manual_seed(101)
    beta2 = 0.3
    damping = 0.2
    metric_power = 0.5
    init_metric_scale = 1.7

    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.0, beta2),
        damping=damping,
        metric_type="diagonal",
        init_metric_scale=init_metric_scale,
        kfac_metric=True,
        metric_power=metric_power,
        loss_reduction="mean",
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    inputs = torch.randn(7, 5)
    targets = torch.randn(7, 4)
    loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
    loss.backward()

    module_key = getattr(model, PSILORA_MODULE_KEY)
    cached_input = optimizer.inputs[module_key].detach().clone().to(torch.float32)
    cached_grad_output = optimizer.grad_outputs[module_key].detach().clone().to(torch.float32)
    optimizer._init_buffers(model.lora_A, model.lora_B)

    raw_metric_in_before = optimizer.state[model.lora_A]["metric"].detach().clone()
    raw_metric_out_before = optimizer.state[model.lora_B]["metric"].detach().clone()

    transformed_metric_in, transformed_metric_out = optimizer.update_stats_and_get_preconditioner_metrics(
        model.lora_A, model.lora_B, cached_input, cached_grad_output
    )

    batch_size = cached_input.shape[0]
    expected_raw_metric_in = raw_metric_in_before.mul(beta2).add(
        cached_input.square().sum(dim=0), alpha=(1.0 - beta2) / batch_size
    )
    expected_raw_metric_out = raw_metric_out_before.mul(beta2).add(
        cached_grad_output.square().sum(dim=0), alpha=(1.0 - beta2) * batch_size
    )
    expected_transformed_metric_in = expected_raw_metric_in.add(damping).pow(metric_power)
    expected_transformed_metric_out = expected_raw_metric_out.add(damping).pow(metric_power)

    raw_metric_in = optimizer.state[model.lora_A]["metric"]
    raw_metric_out = optimizer.state[model.lora_B]["metric"]
    assert raw_metric_in.dtype == torch.float32
    assert raw_metric_out.dtype == torch.float32
    assert torch.allclose(raw_metric_in, expected_raw_metric_in, atol=1e-6, rtol=0.0)
    assert torch.allclose(raw_metric_out, expected_raw_metric_out, atol=1e-6, rtol=0.0)
    assert torch.allclose(transformed_metric_in, expected_transformed_metric_in, atol=1e-6, rtol=0.0)
    assert torch.allclose(transformed_metric_out, expected_transformed_metric_out, atol=1e-6, rtol=0.0)

    metric_in_workspace = optimizer.state[model.lora_A]["metric_work"]
    metric_out_workspace = optimizer.state[model.lora_B]["metric_work"]
    assert transformed_metric_in.data_ptr() == metric_in_workspace.data_ptr()
    assert transformed_metric_out.data_ptr() == metric_out_workspace.data_ptr()


def test_scaled_psilora_diagonal_metric_workspace_is_reused_across_updates() -> None:
    torch.manual_seed(2026)

    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.0, 0.5),
        damping=0.1,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=0.5,
        loss_reduction="mean",
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    inputs = torch.randn(7, 5)
    targets = torch.randn(7, 4)
    loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
    loss.backward()

    module_key = getattr(model, PSILORA_MODULE_KEY)
    cached_input = optimizer.inputs[module_key].detach().clone().to(torch.float32)
    cached_grad_output = optimizer.grad_outputs[module_key].detach().clone().to(torch.float32)
    optimizer._init_buffers(model.lora_A, model.lora_B)

    transformed_metric_in_1, transformed_metric_out_1 = optimizer.update_stats_and_get_preconditioner_metrics(
        model.lora_A, model.lora_B, cached_input, cached_grad_output
    )
    in_ptr_1 = transformed_metric_in_1.data_ptr()
    out_ptr_1 = transformed_metric_out_1.data_ptr()

    transformed_metric_in_2, transformed_metric_out_2 = optimizer.update_stats_and_get_preconditioner_metrics(
        model.lora_A, model.lora_B, cached_input * 0.75, cached_grad_output * 1.25
    )
    in_ptr_2 = transformed_metric_in_2.data_ptr()
    out_ptr_2 = transformed_metric_out_2.data_ptr()

    assert in_ptr_1 == in_ptr_2
    assert out_ptr_1 == out_ptr_2


def test_scaled_psilora_production_fp32_state_is_persistent_across_steps() -> None:
    torch.manual_seed(31337)
    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.9, 0.99),
        damping=0.1,
        metric_type="diagonal",
        scaled_momentum_mode="normal",
        max_grad_norm=0.2,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    optimizer._init_buffers(model.lora_A, model.lora_B)
    state_in = optimizer.state[model.lora_A]
    state_out = optimizer.state[model.lora_B]
    # Simulate legacy / restored non-fp32 state to ensure the production path normalizes it once.
    state_in["metric"] = state_in["metric"].to(dtype=torch.float16)
    state_out["metric"] = state_out["metric"].to(dtype=torch.float16)
    state_in["momentum_factor"] = state_in["momentum_factor"].to(dtype=torch.float16)
    state_out["momentum_factor"] = state_out["momentum_factor"].to(dtype=torch.float16)
    state_in.pop("metric_work", None)
    state_out.pop("metric_work", None)

    first_input_ptr = None
    first_grad_ptr = None
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        inputs = torch.randn(8, 5)
        targets = torch.randn(8, 4)
        loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
        loss.backward()
        optimizer.step()

        state_in = optimizer.state[model.lora_A]
        state_out = optimizer.state[model.lora_B]
        assert state_in["metric"].dtype == torch.float32
        assert state_out["metric"].dtype == torch.float32
        assert state_in["metric_work"].dtype == torch.float32
        assert state_out["metric_work"].dtype == torch.float32
        assert state_in["momentum_factor"].dtype == torch.float32
        assert state_out["momentum_factor"].dtype == torch.float32
        assert "input_work_fp32" not in state_in
        assert "grad_output_work_fp32" not in state_in
        assert "_input_work_fp32" in optimizer._scratch_buffers
        assert "_grad_output_work_fp32" in optimizer._scratch_buffers
        input_work = optimizer._scratch_buffers["_input_work_fp32"]
        grad_work = optimizer._scratch_buffers["_grad_output_work_fp32"]
        assert input_work.dtype == torch.float32
        assert grad_work.dtype == torch.float32

        if first_input_ptr is None:
            first_input_ptr = input_work.data_ptr()
            first_grad_ptr = grad_work.data_ptr()
        else:
            assert input_work.data_ptr() == first_input_ptr
            assert grad_work.data_ptr() == first_grad_ptr


def test_scaled_psilora_production_path_matches_legacy_with_bounded_drift() -> None:
    torch.manual_seed(4242)
    baseline = LoRALinear(in_features=6, out_features=5, rank=3, bias=False)
    model_new = _clone_lora_linear(baseline)
    model_legacy = _clone_lora_linear(baseline)

    common_kwargs = dict(
        lr=0.03,
        lookahead_iters=1,
        prox_reg=1e-2,
        betas=(0.9, 0.95),
        damping=0.1,
        metric_type="diagonal",
        scaled_momentum_mode="normal",
        max_grad_norm=0.2,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )
    optimizer_new = ScaledPSILoraOptimizer(
        model_new.parameters(),
        model_context=model_new,
        **common_kwargs,
    )
    optimizer_legacy = _LegacyScaledPSILoraOptimizer(
        model_legacy.parameters(),
        model_context=model_legacy,
        **common_kwargs,
    )

    generator = torch.Generator().manual_seed(20260413)
    batches = [
        (
            torch.randn(8, 6, generator=generator),
            torch.randn(8, 5, generator=generator),
        )
        for _ in range(4)
    ]

    _run_scaled_steps(model=model_new, optimizer=optimizer_new, batches=batches)
    _run_scaled_steps(model=model_legacy, optimizer=optimizer_legacy, batches=batches)

    delta_in = (model_new.lora_A - model_legacy.lora_A).norm()
    delta_out = (model_new.lora_B - model_legacy.lora_B).norm()
    ref_in = model_legacy.lora_A.norm().clamp_min(1e-12)
    ref_out = model_legacy.lora_B.norm().clamp_min(1e-12)

    rel_in = (delta_in / ref_in).item()
    rel_out = (delta_out / ref_out).item()
    assert rel_in < 2e-2
    # lora_B can stay near zero for this tiny run, so also accept a small absolute delta bound.
    assert rel_out < 2e-2 or delta_out.item() < 5e-3


def test_scaled_psilora_fista_prev_buffers_are_reused_across_steps() -> None:
    torch.manual_seed(5150)
    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    _freeze_non_lora_params(model)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=1,
        prox_reg=1e-2,
        betas=(0.7, 0.9),
        damping=0.1,
        metric_type="diagonal",
        scaled_momentum_mode="fista",
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    prev_in_ptr = None
    prev_out_ptr = None
    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        inputs = torch.randn(8, 5)
        targets = torch.randn(8, 4)
        loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
        loss.backward()
        optimizer.step()

        pstate_in = optimizer.state[model.lora_A]
        pstate_out = optimizer.state[model.lora_B]
        assert pstate_in.get("prev_initialized") is True
        assert pstate_in["prev"].shape == model.lora_A.shape
        assert pstate_out["prev"].shape == model.lora_B.shape

        if prev_in_ptr is None:
            prev_in_ptr = pstate_in["prev"].data_ptr()
            prev_out_ptr = pstate_out["prev"].data_ptr()
        else:
            assert pstate_in["prev"].data_ptr() == prev_in_ptr
            assert pstate_out["prev"].data_ptr() == prev_out_ptr


def test_scaled_psilora_fista_matches_legacy_clone_reference() -> None:
    torch.manual_seed(9001)
    baseline = LoRALinear(in_features=6, out_features=5, rank=3, bias=False)
    model_new = _clone_lora_linear(baseline)
    model_legacy = _clone_lora_linear(baseline)
    _freeze_non_lora_params(model_new)
    _freeze_non_lora_params(model_legacy)

    common_kwargs = dict(
        lr=0.03,
        lookahead_iters=1,
        prox_reg=1e-2,
        betas=(0.8, 0.95),
        damping=0.1,
        metric_type="diagonal",
        scaled_momentum_mode="fista",
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )
    optimizer_new = ScaledPSILoraOptimizer(
        model_new.parameters(),
        model_context=model_new,
        **common_kwargs,
    )
    optimizer_legacy = ScaledPSILoraOptimizer(
        model_legacy.parameters(),
        model_context=model_legacy,
        **common_kwargs,
    )

    generator = torch.Generator().manual_seed(20260413)
    batches = [
        (
            torch.randn(8, 6, generator=generator),
            torch.randn(8, 5, generator=generator),
        )
        for _ in range(3)
    ]

    for inputs, targets in batches:
        optimizer_new.zero_grad(set_to_none=True)
        loss_new = torch.nn.functional.mse_loss(model_new(inputs), targets, reduction="mean")
        loss_new.backward()
        optimizer_new.step()

        optimizer_legacy.zero_grad(set_to_none=True)
        loss_legacy = torch.nn.functional.mse_loss(model_legacy(inputs), targets, reduction="mean")
        loss_legacy.backward()
        _manual_legacy_scaled_fista_step(optimizer_legacy)

    assert torch.allclose(model_new.lora_A, model_legacy.lora_A, atol=1e-6, rtol=0.0)
    assert torch.allclose(model_new.lora_B, model_legacy.lora_B, atol=1e-6, rtol=0.0)


def test_psilora_and_psilora_proj_match_when_momentum_is_disabled() -> None:
    torch.manual_seed(29)
    baseline = LoRALinear(in_features=6, out_features=5, rank=3, bias=False)
    model_psilora = _clone_lora_linear(baseline)
    model_proj = _clone_lora_linear(baseline)

    optimizer_psilora = PSILoraOptimizer(
        model_psilora.parameters(),
        model_context=model_psilora,
        lr=0.05,
        lookahead_iters=3,
        prox_reg=0.02,
        momentum=0.0,
        dampening=0.0,
    )
    optimizer_proj = PSILoraOptimizerProj(
        model_proj.parameters(),
        model_context=model_proj,
        lr=0.05,
        lookahead_iters=3,
        prox_reg=0.02,
        momentum=0.0,
        dampening=0.0,
    )

    generator = torch.Generator().manual_seed(97)
    for _ in range(4):
        inputs = torch.randn(8, 6, generator=generator)
        targets = torch.randn(8, 5, generator=generator)

        optimizer_psilora.zero_grad(set_to_none=True)
        optimizer_proj.zero_grad(set_to_none=True)

        loss_psilora = torch.nn.functional.mse_loss(model_psilora(inputs), targets, reduction="mean")
        loss_proj = torch.nn.functional.mse_loss(model_proj(inputs), targets, reduction="mean")
        loss_psilora.backward()
        loss_proj.backward()

        optimizer_psilora.step()
        optimizer_proj.step()

    assert torch.allclose(model_psilora.lora_A, model_proj.lora_A, atol=1e-6, rtol=0.0)
    assert torch.allclose(model_psilora.lora_B, model_proj.lora_B, atol=1e-6, rtol=0.0)
    assert optimizer_psilora.fallback_step_count == 0
    assert optimizer_proj.fallback_step_count == 0


def test_psilora_momentum_rank_multiplier_controls_momentum_buffer_rank() -> None:
    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    optimizer = PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.05,
        lookahead_iters=0,
        prox_reg=1e-2,
        momentum=0.0,
        momentum_rank_multiplier=4.0,
    )
    _run_scaled_steps(
        model=model,
        optimizer=optimizer,
        batches=[(torch.randn(4, 5), torch.randn(4, 4))],
    )

    expected_rank = max(1, round(model.lora_A.shape[0] * 4.0))
    momentum_in = optimizer.state[model.lora_A]["momentum_factor"]
    momentum_out = optimizer.state[model.lora_B]["momentum_factor"]
    assert momentum_in.shape[0] == expected_rank
    assert momentum_out.shape[1] == expected_rank


def test_scaled_psilora_momentum_rank_multiplier_controls_momentum_buffer_rank() -> None:
    model = LoRALinear(in_features=5, out_features=4, rank=3, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.9, 0.99),
        damping=0.1,
        metric_type="diagonal",
        momentum_rank_multiplier=2.0,
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )
    _run_scaled_steps(
        model=model,
        optimizer=optimizer,
        batches=[(torch.randn(4, 5), torch.randn(4, 4))],
    )

    expected_rank = max(1, round(model.lora_A.shape[0] * 2.0))
    momentum_in = optimizer.state[model.lora_A]["momentum_factor"]
    momentum_out = optimizer.state[model.lora_B]["momentum_factor"]
    assert momentum_in.shape[0] == expected_rank
    assert momentum_out.shape[1] == expected_rank


def test_scaled_psilora_metric_rank_multiplier_controls_lowrank_metric_rank() -> None:
    model = LoRALinear(in_features=6, out_features=5, rank=3, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.9, 0.99),
        damping=0.1,
        metric_type="lowrank",
        kfac_metric=True,
        metric_power=1.0,
        momentum_rank_multiplier=1.0,
        metric_rank_multiplier=2.0,
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )
    _run_scaled_steps(
        model=model,
        optimizer=optimizer,
        batches=[(torch.randn(4, 6), torch.randn(4, 5))],
    )

    expected_metric_rank = max(1, round(model.lora_A.shape[0] * 2.0))
    metric_in = optimizer.state[model.lora_A]["metric_A"]
    metric_out = optimizer.state[model.lora_B]["metric_A"]
    assert metric_in.shape[0] == expected_metric_rank
    assert metric_out.shape[0] == expected_metric_rank


def test_row_gram_low_rank_factorization_uses_column_gram_for_tall_factors(monkeypatch) -> None:
    torch.manual_seed(9451)
    factor = torch.randn(17, 5)
    eigh_shapes = []
    original_eigh = torch.linalg.eigh

    def _recording_eigh(matrix, *args, **kwargs):
        eigh_shapes.append(tuple(matrix.shape))
        return original_eigh(matrix, *args, **kwargs)

    monkeypatch.setattr(torch.linalg, "eigh", _recording_eigh)
    eigenvalues, vh, compressed_rows = row_gram_low_rank_factorization(factor)

    assert eigh_shapes == [(factor.shape[1], factor.shape[1])]
    assert torch.isfinite(eigenvalues).all()
    assert torch.isfinite(vh).all()
    assert torch.isfinite(compressed_rows).all()
    assert torch.allclose(
        compressed_rows.T @ compressed_rows,
        factor.T @ factor,
        atol=1e-5,
        rtol=1e-5,
    )


@pytest.mark.parametrize("power_mode", ["whitened", "additive"])
def test_diag_lowrank_metric_power_zero_factor_matches_diagonal(power_mode: str) -> None:
    torch.manual_seed(1002)
    factor = torch.zeros(3, 5)
    diag = torch.rand(5).add(0.2)
    rows = torch.randn(4, 5)
    columns = torch.randn(5, 2)
    power = 0.5

    metric = DiagLowRankMetricPower(factor, diag=diag, power=power, power_mode=power_mode)
    diag_power = diag.pow(power)

    assert torch.allclose(metric.mul_right(rows), rows * diag_power.view(1, -1), atol=1e-6, rtol=1e-6)
    assert torch.allclose(metric.mul_left(columns), diag_power.view(-1, 1) * columns, atol=1e-6, rtol=1e-6)
    assert torch.allclose(
        metric.solve_right(rows),
        rows * diag_power.reciprocal().view(1, -1),
        atol=1e-6,
        rtol=1e-6,
    )
    assert torch.allclose(metric.to_dense(), torch.diag(diag_power), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("power_mode", ["whitened", "additive"])
def test_diag_lowrank_metric_power_one_matches_dense_and_woodbury_inverse(power_mode: str) -> None:
    torch.manual_seed(1003)
    factor = torch.randn(4, 5)
    diag = torch.rand(5).add(0.3)
    rows = torch.randn(3, 5)
    columns = torch.randn(5, 2)

    metric = DiagLowRankMetricPower(factor, diag=diag, power=1.0, power_mode=power_mode)
    dense = torch.diag(diag) + factor.T @ factor

    assert torch.allclose(metric.to_dense(), dense, atol=2e-5, rtol=2e-5)
    assert torch.allclose(metric.mul_right(rows), rows @ dense, atol=2e-5, rtol=2e-5)
    assert torch.allclose(metric.mul_left(columns), dense @ columns, atol=2e-5, rtol=2e-5)
    assert torch.allclose(metric.solve_right(rows), torch.linalg.solve(dense, rows.T).T, atol=2e-5, rtol=2e-5)
    assert torch.allclose(metric.solve_left(columns), torch.linalg.solve(dense, columns), atol=2e-5, rtol=2e-5)


def test_diag_lowrank_metric_power_additive_uses_unwhitened_fractional_correction() -> None:
    torch.manual_seed(1004)
    factor = torch.randn(3, 5)
    diag = torch.rand(5).add(0.3)
    rows = torch.randn(4, 5)
    power = 0.5

    metric = DiagLowRankMetricPower(factor, diag=diag, power=power, power_mode="additive")
    eigenvalues, vh, _ = row_gram_low_rank_factorization(factor)
    expected_dense = torch.diag(diag.pow(power))
    expected_dense = expected_dense.add((vh.T * eigenvalues.pow(power).view(1, -1)) @ vh)

    assert metric._woodbury_cholesky.numel() > 0
    assert torch.allclose(metric.to_dense(), expected_dense, atol=2e-5, rtol=2e-5)
    assert torch.allclose(metric.mul_right(rows), rows @ expected_dense, atol=2e-5, rtol=2e-5)
    assert torch.allclose(metric.solve_right(rows), torch.linalg.solve(expected_dense, rows.T).T, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("metric_power", [1.0, 0.5, 0.25])
def test_scaled_psilora_lowrank_metric_powers_stay_finite(metric_power: float) -> None:
    torch.manual_seed(8181)
    model = LoRALinear(in_features=6, out_features=5, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=1,
        prox_reg=1e-2,
        betas=(0.2, 0.8),
        damping=0.1,
        metric_type="lowrank",
        kfac_metric=True,
        metric_power=metric_power,
        metric_rank_multiplier=3.0,
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    batches = [(torch.randn(8, 6), torch.randn(8, 5)) for _ in range(3)]
    _run_scaled_steps(model=model, optimizer=optimizer, batches=batches)

    state_tensors = [
        model.lora_A,
        model.lora_B,
        optimizer.state[model.lora_A]["metric_A"],
        optimizer.state[model.lora_A]["metric_B"],
        optimizer.state[model.lora_B]["metric_A"],
        optimizer.state[model.lora_B]["metric_B"],
    ]
    for tensor in state_tensors:
        assert torch.isfinite(tensor).all()
    assert torch.allclose(
        optimizer.state[model.lora_A]["metric_B"],
        optimizer.state[model.lora_A]["metric_A"].T,
        atol=0.0,
        rtol=0.0,
    )
    assert torch.isfinite(optimizer.state[model.lora_A]["metric_diag"]).all()
    assert torch.isfinite(optimizer.state[model.lora_B]["metric_diag"]).all()


@pytest.mark.parametrize("metric_rank_multiplier", [2.0, 4.0])
def test_scaled_psilora_lowrank_lorsum_glue_like_settings_stay_finite(metric_rank_multiplier: float) -> None:
    torch.manual_seed(8282)
    model = LoRALinear(in_features=8, out_features=6, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.2,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.9, 0.99),
        damping=1e-5,
        metric_type="lowrank",
        kfac_metric=True,
        metric_power=0.5,
        metric_rank_multiplier=metric_rank_multiplier,
        loss_reduction="mean",
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    batches = [(torch.randn(10, 8), torch.randn(10, 6)) for _ in range(4)]
    _run_scaled_steps(model=model, optimizer=optimizer, batches=batches)

    for tensor in [
        model.lora_A,
        model.lora_B,
        optimizer.state[model.lora_A]["metric_A"],
        optimizer.state[model.lora_A]["metric_B"],
        optimizer.state[model.lora_A]["metric_diag"],
        optimizer.state[model.lora_B]["metric_A"],
        optimizer.state[model.lora_B]["metric_B"],
        optimizer.state[model.lora_B]["metric_diag"],
    ]:
        assert torch.isfinite(tensor).all()


def test_scaled_psilora_lowrank_additive_power_mode_stays_finite() -> None:
    torch.manual_seed(8293)
    model = LoRALinear(in_features=8, out_features=6, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.2,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.9, 0.99),
        damping=1e-5,
        metric_type="lowrank",
        lowrank_diag_scale=0.5,
        lowrank_power_mode="additive",
        kfac_metric=True,
        metric_power=0.5,
        metric_rank_multiplier=2.0,
        loss_reduction="mean",
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    batches = [(torch.randn(10, 8), torch.randn(10, 6)) for _ in range(3)]
    _run_scaled_steps(model=model, optimizer=optimizer, batches=batches)

    for tensor in [
        model.lora_A,
        model.lora_B,
        optimizer.state[model.lora_A]["metric_A"],
        optimizer.state[model.lora_B]["metric_A"],
    ]:
        assert torch.isfinite(tensor).all()


def test_scaled_psilora_lowrank_lorsum_diagonal_floor_uses_metric_diag() -> None:
    torch.manual_seed(8383)
    model = LoRALinear(in_features=6, out_features=5, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.0, 0.8),
        damping=1e-5,
        metric_type="lowrank",
        kfac_metric=True,
        metric_power=0.5,
        metric_rank_multiplier=2.0,
        loss_reduction="mean",
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    inputs = torch.randn(9, 6)
    targets = torch.randn(9, 5)
    loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
    loss.backward()

    module_key = getattr(model, PSILORA_MODULE_KEY)
    cached_input = optimizer.inputs[module_key].detach().clone().to(torch.float32)
    cached_grad_output = optimizer.grad_outputs[module_key].detach().clone().to(torch.float32)
    optimizer._init_buffers(model.lora_A, model.lora_B)
    optimizer.update_stats_and_get_preconditioner_metrics(
        model.lora_A,
        model.lora_B,
        cached_input,
        cached_grad_output,
    )

    for pstate in [optimizer.state[model.lora_A], optimizer.state[model.lora_B]]:
        metric_diag = pstate["metric_diag"]
        lowrank_diag = pstate["metric_A"].square().sum(dim=0)
        diag_floor = optimizer._lowrank_metric_diag_floor(
            pstate,
            damping=1e-5,
            diag_scale=optimizer.param_groups[0]["lowrank_diag_scale"],
        )
        effective_diag = diag_floor + lowrank_diag

        assert torch.allclose(diag_floor, metric_diag + 1e-5, atol=1e-7, rtol=1e-6)
        assert torch.all(effective_diag >= metric_diag + 1e-5 - 1e-6)
        assert torch.all(effective_diag[metric_diag > 1e-8] > 1e-5)


def test_scaled_psilora_lowrank_diag_scale_controls_metric_diag_term() -> None:
    torch.manual_seed(8394)
    model = LoRALinear(in_features=6, out_features=5, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.0, 0.8),
        damping=1e-5,
        metric_type="lowrank",
        lowrank_diag_scale=0.25,
        kfac_metric=True,
        metric_power=0.5,
        metric_rank_multiplier=2.0,
        loss_reduction="mean",
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    optimizer._init_buffers(model.lora_A, model.lora_B)
    pstate = optimizer.state[model.lora_A]
    pstate["metric_diag"].copy_(torch.linspace(1.0, 2.0, pstate["metric_diag"].numel()))

    scaled_floor = optimizer._lowrank_metric_diag_floor(pstate, damping=1e-5, diag_scale=0.25)
    damping_only_floor = optimizer._lowrank_metric_diag_floor(pstate, damping=1e-5, diag_scale=0.0)

    assert torch.allclose(scaled_floor, pstate["metric_diag"] * 0.25 + 1e-5, atol=1e-7, rtol=1e-6)
    assert torch.allclose(damping_only_floor, torch.full_like(pstate["metric_diag"], 1e-5))


def test_scaled_psilora_lowrank_lorsum_correction_leaves_zero_initialization() -> None:
    torch.manual_seed(8395)
    model = LoRALinear(in_features=6, out_features=5, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.0, 0.8),
        damping=1e-5,
        metric_type="lowrank",
        lowrank_diag_scale=0.0,
        kfac_metric=True,
        metric_power=0.5,
        metric_rank_multiplier=2.0,
        loss_reduction="mean",
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    _run_scaled_steps(
        model=model,
        optimizer=optimizer,
        batches=[(torch.randn(9, 6), torch.randn(9, 5))],
    )

    metric_in_A = optimizer.state[model.lora_A]["metric_A"]
    metric_out_A = optimizer.state[model.lora_B]["metric_A"]
    assert torch.count_nonzero(metric_in_A) > 0
    assert torch.count_nonzero(metric_out_A) > 0
    assert torch.allclose(optimizer.state[model.lora_A]["metric_B"], metric_in_A.T, atol=0.0, rtol=0.0)
    assert torch.allclose(optimizer.state[model.lora_B]["metric_B"], metric_out_A.T, atol=0.0, rtol=0.0)


def test_scaled_psilora_lowrank_lorsum_initializes_as_diagonal_baseline() -> None:
    torch.manual_seed(8434)
    model = LoRALinear(in_features=6, out_features=5, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.9, 0.99),
        damping=0.1,
        init_metric_scale=1.0,
        metric_type="lowrank",
        kfac_metric=True,
        metric_power=0.5,
        metric_rank_multiplier=2.0,
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    optimizer._init_buffers(model.lora_A, model.lora_B)
    pstate_in = optimizer.state[model.lora_A]
    pstate_out = optimizer.state[model.lora_B]

    assert torch.count_nonzero(pstate_in["metric_A"]) == 0
    assert torch.count_nonzero(pstate_out["metric_A"]) == 0
    assert torch.allclose(pstate_in["metric_diag"], torch.ones_like(pstate_in["metric_diag"]))
    assert torch.allclose(pstate_out["metric_diag"], torch.ones_like(pstate_out["metric_diag"]))

    metric_in, metric_out = optimizer._get_preconditioner_metrics(
        model.lora_A,
        model.lora_B,
        perform_amortized=True,
    )
    rows = torch.randn(3, model.lora_A.shape[1])
    columns = torch.randn(model.lora_B.shape[0], 2)
    expected_scale = (1.0 + 0.1) ** 0.5
    assert torch.allclose(metric_in.mul_right(rows), rows * expected_scale, atol=1e-6, rtol=1e-6)
    assert torch.allclose(metric_out.mul_left(columns), columns * expected_scale, atol=1e-6, rtol=1e-6)


def test_scaled_psilora_lowrank_factor_refresh_obeys_precondition_frequency() -> None:
    torch.manual_seed(8484)
    model = LoRALinear(in_features=6, out_features=5, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.2, 0.8),
        damping=1e-5,
        metric_type="lowrank",
        kfac_metric=True,
        metric_power=0.5,
        metric_rank_multiplier=2.0,
        loss_reduction="mean",
        max_grad_norm=0.0,
        precondition_frequency=3,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    batches = [(torch.randn(8, 6), torch.randn(8, 5)) for _ in range(4)]
    _run_scaled_steps(model=model, optimizer=optimizer, batches=batches[:3])
    metric_A_after_refresh = optimizer.state[model.lora_A]["metric_A"].clone()
    metric_diag_after_refresh = optimizer.state[model.lora_A]["metric_diag"].clone()

    _run_scaled_steps(model=model, optimizer=optimizer, batches=batches[3:])

    assert torch.allclose(
        optimizer.state[model.lora_A]["metric_A"],
        metric_A_after_refresh,
        atol=0.0,
        rtol=0.0,
    )
    assert not torch.allclose(
        optimizer.state[model.lora_A]["metric_diag"],
        metric_diag_after_refresh,
        atol=0.0,
        rtol=0.0,
    )
    assert optimizer.get_runtime_metrics()["metric_skipped"] > 0


def test_scaled_psilora_lowrank_metric_diag_matches_exact_kfac_diagonal() -> None:
    torch.manual_seed(9090)
    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.03,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.0, 0.0),
        damping=0.1,
        init_metric_scale=0.0,
        metric_type="lowrank",
        kfac_metric=True,
        metric_power=0.5,
        metric_rank_multiplier=3.0,
        loss_reduction="mean",
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    inputs = torch.randn(7, 5)
    targets = torch.randn(7, 4)
    loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
    loss.backward()

    module_key = getattr(model, PSILORA_MODULE_KEY)
    cached_input = optimizer.inputs[module_key].detach().clone().to(torch.float32)
    cached_grad_output = optimizer.grad_outputs[module_key].detach().clone().to(torch.float32)
    optimizer._init_buffers(model.lora_A, model.lora_B)
    optimizer.update_stats_and_get_preconditioner_metrics(
        model.lora_A,
        model.lora_B,
        cached_input,
        cached_grad_output,
    )

    batch_size = cached_input.shape[0]
    expected_metric_in_diag = cached_input.square().sum(dim=0) / batch_size
    expected_metric_out_diag = cached_grad_output.square().sum(dim=0) * batch_size
    metric_in_A = optimizer.state[model.lora_A]["metric_A"]
    metric_out_A = optimizer.state[model.lora_B]["metric_A"]

    assert torch.allclose(
        optimizer.state[model.lora_A]["metric_diag"],
        expected_metric_in_diag,
        atol=2e-5,
        rtol=2e-5,
    )
    assert torch.allclose(
        optimizer.state[model.lora_B]["metric_diag"],
        expected_metric_out_diag,
        atol=2e-5,
        rtol=2e-5,
    )
    assert torch.isfinite(metric_in_A).all()
    assert torch.isfinite(metric_out_A).all()
    assert torch.allclose(optimizer.state[model.lora_A]["metric_B"], metric_in_A.T, atol=0.0, rtol=0.0)
    assert torch.allclose(optimizer.state[model.lora_B]["metric_B"], metric_out_A.T, atol=0.0, rtol=0.0)


def test_scaled_psilora_lowrank_rejects_unsupported_metric_settings() -> None:
    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    with pytest.raises(NotImplementedError, match="kfac_metric=True"):
        ScaledPSILoraOptimizer(
            model.parameters(),
            model_context=model,
            metric_type="lowrank",
            kfac_metric=False,
        )
    with pytest.raises(ValueError, match="positive `damping`"):
        ScaledPSILoraOptimizer(
            model.parameters(),
            model_context=model,
            metric_type="lowrank",
            kfac_metric=True,
            damping=0.0,
            metric_power=0.5,
        )


def test_scaled_psilora_precondition_cadence_refreshes_on_schedule() -> None:
    torch.manual_seed(7)
    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.07,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.9, 0.99),
        damping=1e-5,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=0.5,
        loss_reduction="mean",
        max_grad_norm=0.0,
        precondition_frequency=2,
        start_preconditioning_step=2,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    inputs = torch.randn(6, 5)
    targets = torch.randn(6, 4)
    loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
    loss.backward()
    optimizer.step()

    metric_ready_step1 = bool(optimizer.state[model.lora_A].get("metric_work_ready", False))
    assert metric_ready_step1 is False

    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
    loss.backward()
    optimizer.step()

    metric_ready_step2 = bool(optimizer.state[model.lora_A].get("metric_work_ready", False))
    assert metric_ready_step2 is True


def test_psilora_async_keeps_lora_grads_none_and_updates_weights() -> None:
    torch.manual_seed(11)
    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    optimizer = PSILoraAsyncOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.05,
        lookahead_iters=1,
        prox_reg=1e-2,
        momentum=0.0,
        max_grad_norm=0.0,
    )

    before_in = model.lora_A.detach().clone()
    before_out = model.lora_B.detach().clone()
    loss = torch.nn.functional.mse_loss(model(torch.randn(6, 5)), torch.randn(6, 4), reduction="mean")
    loss.backward()
    module_key = getattr(model, PSILORA_MODULE_KEY)

    assert module_key not in optimizer.grad_outputs
    assert model.lora_A.grad is None
    assert model.lora_B.grad is None

    optimizer.step()

    changed_in = not torch.allclose(model.lora_A, before_in, atol=0.0, rtol=0.0)
    changed_out = not torch.allclose(model.lora_B, before_out, atol=0.0, rtol=0.0)
    assert changed_in or changed_out


def test_psilora_async_matches_sync_reference_on_fixed_seed() -> None:
    torch.manual_seed(27)
    baseline = LoRALinear(in_features=6, out_features=5, rank=3, bias=False)
    model_sync = _clone_lora_linear(baseline)
    model_async = _clone_lora_linear(baseline)

    optimizer_sync = PSILoraOptimizer(
        model_sync.parameters(),
        model_context=model_sync,
        lr=0.05,
        lookahead_iters=1,
        prox_reg=2e-2,
        momentum=0.3,
        dampening=0.0,
        max_grad_norm=0.1,
    )
    optimizer_async = PSILoraAsyncOptimizer(
        model_async.parameters(),
        model_context=model_async,
        lr=0.05,
        lookahead_iters=1,
        prox_reg=2e-2,
        momentum=0.3,
        dampening=0.0,
        max_grad_norm=0.1,
    )

    generator = torch.Generator().manual_seed(1024)
    for _ in range(3):
        inputs = torch.randn(8, 6, generator=generator)
        targets = torch.randn(8, 5, generator=generator)

        optimizer_sync.zero_grad(set_to_none=True)
        optimizer_async.zero_grad(set_to_none=True)

        torch.nn.functional.mse_loss(model_sync(inputs), targets, reduction="mean").backward()
        torch.nn.functional.mse_loss(model_async(inputs), targets, reduction="mean").backward()
        optimizer_sync.step()
        optimizer_async.step()

    delta_in = (model_sync.lora_A - model_async.lora_A).norm()
    delta_out = (model_sync.lora_B - model_async.lora_B).norm()
    ref_in = model_sync.lora_A.norm().clamp_min(1e-12)
    ref_out = model_sync.lora_B.norm().clamp_min(1e-12)
    assert (delta_in / ref_in).item() < 3e-2
    assert (delta_out / ref_out).item() < 0.2 or delta_out.item() < 5e-3


def test_scaled_sync_no_grad_matches_standard_hook_update() -> None:
    torch.manual_seed(39)
    baseline = LoRALinear(in_features=6, out_features=5, rank=3, bias=False)
    model_reference = _clone_lora_linear(baseline)
    model_no_grad = _clone_lora_linear(baseline)
    common_kwargs = dict(
        lr=0.03,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.0, 0.95),
        damping=0.1,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=0.5,
        max_grad_norm=0.2,
        clip_norm_mode="bf16_output",
    )
    optimizer_reference = ScaledPSILoraOptimizer(
        model_reference.parameters(),
        model_context=model_reference,
        **common_kwargs,
    )
    optimizer_no_grad = ScaledPSILoraOptimizer(
        model_no_grad.parameters(),
        model_context=model_no_grad,
        no_lora_autograd_grads=True,
        **common_kwargs,
    )
    inputs_reference = torch.randn(8, 6, requires_grad=True)
    inputs_no_grad = inputs_reference.detach().clone().requires_grad_(True)
    targets = torch.randn(8, 5)

    outputs_reference = model_reference(inputs_reference)
    outputs_no_grad = model_no_grad(inputs_no_grad)
    assert torch.equal(outputs_reference, outputs_no_grad)
    torch.nn.functional.mse_loss(outputs_reference, targets).backward()
    torch.nn.functional.mse_loss(outputs_no_grad, targets).backward()

    reference_key = getattr(model_reference, PSILORA_MODULE_KEY)
    no_grad_key = getattr(model_no_grad, PSILORA_MODULE_KEY)
    assert model_reference.lora_A.grad is not None
    assert model_reference.lora_B.grad is not None
    assert model_no_grad.lora_A.grad is None
    assert model_no_grad.lora_B.grad is None
    assert torch.equal(inputs_reference.grad, inputs_no_grad.grad)
    assert torch.equal(optimizer_reference.inputs[reference_key], optimizer_no_grad.inputs[no_grad_key])
    assert torch.equal(
        optimizer_reference.grad_outputs[reference_key],
        optimizer_no_grad.grad_outputs[no_grad_key],
    )

    optimizer_reference.step()
    optimizer_no_grad.step()

    assert torch.equal(model_reference.lora_A, model_no_grad.lora_A)
    assert torch.equal(model_reference.lora_B, model_no_grad.lora_B)
    assert optimizer_reference._last_clip_total_norm == optimizer_no_grad._last_clip_total_norm
    assert optimizer_reference._last_clip_coef == optimizer_no_grad._last_clip_coef


def test_scaled_psilora_async_matches_sync_reference_on_fixed_seed() -> None:
    torch.manual_seed(44)
    baseline = LoRALinear(in_features=6, out_features=5, rank=3, bias=False)
    model_sync = _clone_lora_linear(baseline)
    model_async = _clone_lora_linear(baseline)

    common_kwargs = dict(
        lr=0.03,
        lookahead_iters=1,
        prox_reg=1e-2,
        betas=(0.9, 0.95),
        damping=0.1,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=0.5,
        scaled_momentum_mode="normal",
        max_grad_norm=0.2,
        precondition_frequency=1,
        start_preconditioning_step=1,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )
    optimizer_sync = ScaledPSILoraOptimizer(
        model_sync.parameters(),
        model_context=model_sync,
        **common_kwargs,
    )
    optimizer_async = ScaledPSILoraAsyncOptimizer(
        model_async.parameters(),
        model_context=model_async,
        **common_kwargs,
    )

    generator = torch.Generator().manual_seed(900)
    for _ in range(3):
        inputs = torch.randn(8, 6, generator=generator)
        targets = torch.randn(8, 5, generator=generator)

        optimizer_sync.zero_grad(set_to_none=True)
        optimizer_async.zero_grad(set_to_none=True)
        torch.nn.functional.mse_loss(model_sync(inputs), targets, reduction="mean").backward()
        torch.nn.functional.mse_loss(model_async(inputs), targets, reduction="mean").backward()
        optimizer_sync.step()
        optimizer_async.step()

    delta_in = (model_sync.lora_A - model_async.lora_A).norm()
    delta_out = (model_sync.lora_B - model_async.lora_B).norm()
    ref_in = model_sync.lora_A.norm().clamp_min(1e-12)
    ref_out = model_sync.lora_B.norm().clamp_min(1e-12)
    assert (delta_in / ref_in).item() < 5e-3
    assert (delta_out / ref_out).item() < 0.5 or delta_out.item() < 2e-3


@pytest.mark.parametrize("metric_type", ["dense", "lowrank"])
def test_scaled_psilora_async_unsupported_matrix_fails_fast(metric_type: str) -> None:
    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    with pytest.raises(NotImplementedError, match="metric_type=diagonal"):
        ScaledPSILoraAsyncOptimizer(
            model.parameters(),
            model_context=model,
            lr=0.05,
            lookahead_iters=0,
            prox_reg=1e-2,
            betas=(0.9, 0.99),
            damping=1e-5,
            metric_type=metric_type,
            kfac_metric=True,
            metric_power=0.5,
            loss_reduction="mean",
            max_grad_norm=0.0,
            adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
        )


def test_scaled_psilora_async_accepts_reduce_scatter_metric_comm_mode() -> None:
    model = LoRALinear(in_features=5, out_features=4, rank=2, bias=False)
    optimizer = ScaledPSILoraAsyncOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.05,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.9, 0.99),
        damping=1e-5,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=0.5,
        loss_reduction="mean",
        metric_comm_mode="reduce_scatter",
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )
    assert optimizer.param_groups[0]["metric_comm_mode"] == "reduce_scatter"


def test_clip_grads_skips_dense_gemm_when_use_lora_norm_or_lora_norm_mode(monkeypatch) -> None:
    from src.psilora.optimizers.base import LoRAFactorBatch

    torch.manual_seed(42)
    model = torch.nn.Sequential(
        LoRALinear(in_features=8, out_features=6, rank=2, bias=False),
        LoRALinear(in_features=6, out_features=4, rank=2, bias=False),
    )
    with torch.no_grad():
        for layer in model:
            layer.lora_B.normal_(0.0, 0.2)
    for layer in model:
        _freeze_non_lora_params(layer)

    opt = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.05,
        lookahead_iters=0,
        prox_reg=1e-3,
        betas=(0.0, 0.99),
        damping=1e-5,
        metric_type="diagonal",
        kfac_metric=True,
        max_grad_norm=0.5,
        clip_norm_mode="lora_norm",
    )
    x = torch.randn(10, 8)
    y = torch.randn(10, 4)
    loss = torch.nn.functional.mse_loss(model(x), y)
    loss.backward()

    expected_sq = sum(
        p.grad.float().square().sum().item()
        for p in model.parameters()
        if p.grad is not None
    )
    expected_norm = expected_sq ** 0.5
    expected_coef = min(0.5 / (expected_norm + 1e-6), 1.0)

    def _forbid_dense_norm(*args, **kwargs):
        raise AssertionError("grad_norm_square must not be called when clipping by LoRA norm")

    monkeypatch.setattr(LoRAFactorBatch, "grad_norm_square", _forbid_dense_norm)
    coef = opt.clip_grads_(0.5)
    assert coef == pytest.approx(expected_coef, rel=1e-6)
    assert opt._last_clip_total_norm == pytest.approx(expected_norm, rel=1e-6)


def test_clip_grads_lora_norm_matches_autograd_under_no_lora_autograd_grads() -> None:
    torch.manual_seed(43)
    ref_model = LoRALinear(in_features=8, out_features=6, rank=2, bias=False)
    with torch.no_grad():
        ref_model.lora_B.normal_(0.0, 0.3)
    _freeze_non_lora_params(ref_model)
    nograd_model = _clone_lora_linear(ref_model)
    _freeze_non_lora_params(nograd_model)

    ref_opt = ScaledPSILoraOptimizer(
        ref_model.parameters(),
        model_context=ref_model,
        lr=0.05,
        lookahead_iters=0,
        prox_reg=1e-3,
        betas=(0.0, 0.99),
        damping=1e-5,
        metric_type="diagonal",
        kfac_metric=True,
        max_grad_norm=0.25,
        clip_norm_mode="lora_norm",
        no_lora_autograd_grads=False,
    )
    nograd_opt = ScaledPSILoraOptimizer(
        nograd_model.parameters(),
        model_context=nograd_model,
        lr=0.05,
        lookahead_iters=0,
        prox_reg=1e-3,
        betas=(0.0, 0.99),
        damping=1e-5,
        metric_type="diagonal",
        kfac_metric=True,
        max_grad_norm=0.25,
        clip_norm_mode="lora_norm",
        no_lora_autograd_grads=True,
    )

    x1 = torch.randn(7, 8, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y = torch.randn(7, 6)
    torch.nn.functional.mse_loss(ref_model(x1), y).backward()
    torch.nn.functional.mse_loss(nograd_model(x2), y).backward()

    assert nograd_model.lora_A.grad is None
    assert nograd_model.lora_B.grad is None
    coef_ref = ref_opt.clip_grads_(0.25)
    coef_nograd = nograd_opt.clip_grads_(0.25)
    assert coef_nograd == pytest.approx(coef_ref, rel=1e-5)
    assert nograd_opt._last_clip_total_norm == pytest.approx(ref_opt._last_clip_total_norm, rel=1e-5)


def test_factor_norm_clipping_upper_bounds_exact_dense_grad_norm() -> None:
    from src.psilora.optimizers.base import LoRAFactorBatch

    torch.manual_seed(44)
    in1, in2 = torch.randn(5, 12, dtype=torch.bfloat16), torch.randn(7, 12, dtype=torch.bfloat16)
    go1, go2 = torch.randn(5, 9, dtype=torch.bfloat16), torch.randn(7, 9, dtype=torch.bfloat16)
    batch = LoRAFactorBatch([in1, in2], [go1, go2])

    factor_sq = batch.grad_norm_square(clip_norm_mode="factor_norm", return_tensor=True)
    assert torch.is_tensor(factor_sq)
    exact_sq = batch.grad_norm_square(clip_norm_mode="fp32", return_tensor=False)

    s_full = torch.cat([go1.float(), go2.float()], dim=0)
    x_full = torch.cat([in1.float(), in2.float()], dim=0)
    expected_factor_sq = float(s_full.square().sum() * x_full.square().sum())

    assert float(factor_sq.item()) == pytest.approx(expected_factor_sq, rel=1e-5)
    assert float(factor_sq.item()) + 1e-6 >= exact_sq

