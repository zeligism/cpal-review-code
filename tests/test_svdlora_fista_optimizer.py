import math

import torch

from src.psilora.svdlora_optimizers import SVDLoRAFISTA


def _scalar_param(value: float) -> torch.nn.Parameter:
    return torch.nn.Parameter(torch.tensor([value], dtype=torch.float64))


def test_step_without_closure_uses_existing_grads():
    param = _scalar_param(1.0)
    optimizer = SVDLoRAFISTA([param], lr=0.1, momentum=0.9)

    param.grad = torch.tensor([2.0], dtype=param.dtype)
    loss = optimizer.step()

    assert loss is None
    assert torch.allclose(param.detach(), torch.tensor([0.8], dtype=param.dtype))
    assert math.isclose(optimizer.param_groups[0]["t_k"], (1 + 5**0.5) / 2, rel_tol=1e-12)
    assert optimizer.param_groups[0]["momentum"] == 0.0


def test_step_with_loss_closure():
    param = _scalar_param(1.0)
    optimizer = SVDLoRAFISTA([param], lr=0.25)

    def closure():
        optimizer.zero_grad()
        loss = 0.5 * param.pow(2).sum()
        loss.backward()
        return loss

    loss = optimizer.step(closure)

    assert loss is not None
    assert math.isclose(float(loss.item()), 0.5, rel_tol=1e-12)
    assert torch.allclose(param.detach(), torch.tensor([0.75], dtype=param.dtype))


def test_step_with_tuple_closure_calls_project_back_once():
    param = _scalar_param(1.0)
    optimizer = SVDLoRAFISTA([param], lr=0.1)
    callback_calls = {"count": 0}

    def project_back():
        callback_calls["count"] += 1

    def closure():
        optimizer.zero_grad()
        loss = param.pow(2).sum()
        loss.backward()
        return loss, project_back

    loss = optimizer.step(closure)

    assert loss is not None
    assert callback_calls["count"] == 1
    assert torch.allclose(param.detach(), torch.tensor([0.8], dtype=param.dtype))


def test_fista_state_progression_is_deterministic():
    param = _scalar_param(1.0)
    optimizer = SVDLoRAFISTA([param], lr=0.1)

    param.grad = torch.tensor([1.0], dtype=param.dtype)
    optimizer.step()

    t1 = (1 + (1 + 4 * 1.0 * 1.0) ** 0.5) / 2
    assert math.isclose(optimizer.param_groups[0]["t_k"], t1, rel_tol=1e-12)
    assert torch.allclose(param.detach(), torch.tensor([0.9], dtype=param.dtype))

    param.grad = torch.tensor([1.0], dtype=param.dtype)
    optimizer.step()

    t2 = (1 + (1 + 4 * t1 * t1) ** 0.5) / 2
    alpha2 = (t1 - 1) / t2
    expected_x2 = 0.8 - 0.1 * alpha2
    assert math.isclose(optimizer.param_groups[0]["t_k"], t2, rel_tol=1e-12)
    assert torch.allclose(
        param.detach(), torch.tensor([expected_x2], dtype=param.dtype), atol=1e-12
    )


def test_preserves_legacy_update_math_on_tiny_tensor():
    param = torch.nn.Parameter(
        torch.tensor([[1.0, -2.0], [0.5, 3.0]], dtype=torch.float64)
    )
    optimizer = SVDLoRAFISTA([param], lr=0.2)

    grad1 = torch.tensor([[0.2, -0.1], [0.3, 0.4]], dtype=param.dtype)
    grad2 = torch.tensor([[0.5, 0.2], [-0.2, 0.1]], dtype=param.dtype)

    param.grad = grad1.clone()
    optimizer.step()

    expected_after_step1 = torch.tensor(
        [[1.0, -2.0], [0.5, 3.0]], dtype=param.dtype
    ) - 0.2 * grad1
    assert torch.allclose(param.detach(), expected_after_step1, atol=1e-12)

    t1 = (1 + (1 + 4 * 1.0 * 1.0) ** 0.5) / 2
    t2 = (1 + (1 + 4 * t1 * t1) ** 0.5) / 2
    alpha2 = (t1 - 1) / t2

    lookahead = expected_after_step1 + alpha2 * (
        expected_after_step1 - torch.tensor([[1.0, -2.0], [0.5, 3.0]], dtype=param.dtype)
    )
    expected_after_step2 = lookahead - 0.2 * grad2

    param.grad = grad2.clone()
    optimizer.step()

    assert torch.allclose(param.detach(), expected_after_step2, atol=1e-12)
