from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("peft")

from lora_one_for_hf import _initialize_module_from_gradient, initialize_lora_one


class _TinyRegressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 3, bias=False)

    def forward(self, input, labels):
        prediction = self.linear(input)
        return SimpleNamespace(loss=torch.nn.functional.mse_loss(prediction, labels))


def _make_lora_module(*, rank: int = 2):
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(
        torch.nn.Sequential(torch.nn.Linear(4, 3, bias=False)),
        LoraConfig(target_modules=["0"], r=rank, lora_alpha=rank, lora_dropout=0.0),
    )
    return model.base_model.model[0]


def test_lora_one_stable_initialization_matches_normalized_truncated_gradient() -> None:
    module = _make_lora_module(rank=2)
    gradient = torch.tensor(
        [
            [3.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )
    gamma = 8.0

    _initialize_module_from_gradient(module, gradient, gamma)

    lora_A = module.lora_A["default"].weight
    lora_B = module.lora_B["default"].weight
    U, S, Vh = torch.linalg.svd(-gradient, full_matrices=False)
    expected = U[:, :2] @ torch.diag(S[:2] / S[0] / gamma) @ Vh[:2, :]

    torch.testing.assert_close(lora_B @ lora_A, expected)


def test_lora_one_zero_gradient_produces_zero_adapter() -> None:
    module = _make_lora_module(rank=2)

    _initialize_module_from_gradient(module, torch.zeros(3, 4), gamma=8.0)

    assert torch.count_nonzero(module.lora_A["default"].weight) == 0
    assert torch.count_nonzero(module.lora_B["default"].weight) == 0


def test_initialize_lora_one_restores_model_state_and_keeps_adapter_trainable() -> None:
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(
        _TinyRegressor(),
        LoraConfig(target_modules=["linear"], r=2, lora_alpha=2, lora_dropout=0.0),
    )
    module = model.base_model.model.linear
    model.eval()
    requires_grad_before = {
        name: parameter.requires_grad for name, parameter in model.named_parameters()
    }
    dataset = [
        {
            "input": torch.tensor([1.0, 0.0, 0.0, 0.0]),
            "labels": torch.tensor([0.0, 1.0, 0.0]),
        },
        {
            "input": torch.tensor([0.0, 1.0, 0.0, 0.0]),
            "labels": torch.tensor([1.0, 0.0, 0.0]),
        },
    ]
    training_args = SimpleNamespace(
        adapter_method="lora",
        adapter_optimizer="lora_one",
        device=torch.device("cpu"),
        lora_one_init_batch_size=1,
        lora_one_init_iters=2,
        lora_one_gamma=8.0,
    )

    initialize_lora_one(
        model=model,
        train_dataset=dataset,
        data_collator=None,
        training_args=training_args,
    )

    assert torch.count_nonzero(module.lora_A["default"].weight) > 0
    assert torch.count_nonzero(module.lora_B["default"].weight) > 0
    assert model.training is False
    assert {
        name: parameter.requires_grad for name, parameter in model.named_parameters()
    } == requires_grad_before
    assert all(parameter.grad is None for parameter in model.parameters())