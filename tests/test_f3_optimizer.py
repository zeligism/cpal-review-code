import copy

import pytest
import torch
import torch.nn as nn

from src.models import LoRALinear
from src.psilora.optimizers import F3PSILoraOptimizer, ScaledPSILoraOptimizer


def _build_f3_optimizer(
    model: nn.Module,
    *,
    lr: float,
    prox_reg: float,
    beta1: float,
    beta2: float,
    damping: float,
    max_grad_norm: float = 0.0,
    loss_reduction: str = "mean",
) -> F3PSILoraOptimizer:
    return F3PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=lr,
        prox_reg=prox_reg,
        betas=(beta1, beta2),
        damping=damping,
        max_grad_norm=max_grad_norm,
        loss_reduction=loss_reduction,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )


def _build_scaled_lite_optimizer(
    model: nn.Module,
    *,
    lr: float,
    prox_reg: float,
    beta1: float,
    beta2: float,
    damping: float,
    max_grad_norm: float = 0.0,
    loss_reduction: str = "mean",
) -> ScaledPSILoraOptimizer:
    return ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=lr,
        lookahead_iters=0,
        prox_reg=prox_reg,
        betas=(beta1, beta2),
        damping=damping,
        max_grad_norm=max_grad_norm,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=0.5,
        loss_reduction=loss_reduction,
        momentum_rank_multiplier=1e-10,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )


def _assert_f3_matches_scaled_lite(
    batches: list[torch.Tensor],
    *,
    loss_reduction: str = "mean",
) -> None:
    torch.manual_seed(7)
    base_model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    with torch.no_grad():
        base_model.lora_B.normal_(mean=0.0, std=0.1)
    scaled_model = copy.deepcopy(base_model)
    f3_model = copy.deepcopy(base_model)

    kwargs = dict(lr=0.05, prox_reg=1e-2, beta1=0.9, beta2=0.9, damping=1e-4, loss_reduction=loss_reduction)
    torch.manual_seed(123)
    scaled_optimizer = _build_scaled_lite_optimizer(scaled_model, **kwargs)
    scaled_optimizer.set_loss_reduction(loss_reduction)
    torch.manual_seed(123)
    f3_optimizer = _build_f3_optimizer(f3_model, **kwargs)

    for batch in batches:
        scaled_loss = scaled_model(batch).pow(2)
        f3_loss = f3_model(batch).pow(2)
        if loss_reduction == "sum":
            scaled_loss = scaled_loss.sum()
            f3_loss = f3_loss.sum()
        else:
            scaled_loss = scaled_loss.mean()
            f3_loss = f3_loss.mean()
        scaled_loss.backward()
        f3_loss.backward()
    scaled_optimizer.step()
    f3_optimizer.step()

    assert torch.allclose(f3_model.lora_A, scaled_model.lora_A, atol=1e-5, rtol=1e-5)
    assert torch.allclose(f3_model.lora_B, scaled_model.lora_B, atol=1e-5, rtol=1e-5)

    scaled_state_in = scaled_optimizer.state[scaled_model.lora_A]
    scaled_state_out = scaled_optimizer.state[scaled_model.lora_B]
    f3_state_in = f3_optimizer.state[f3_model.lora_A]
    f3_state_out = f3_optimizer.state[f3_model.lora_B]
    for key in ["metric", "metric_work", "momentum_factor"]:
        assert torch.allclose(f3_state_in[key], scaled_state_in[key], atol=1e-5, rtol=1e-5)
        assert torch.allclose(f3_state_out[key], scaled_state_out[key], atol=1e-5, rtol=1e-5)


def test_f3_psilora_single_step_matches_scaled_lite() -> None:
    _assert_f3_matches_scaled_lite(
        [torch.randn(5, 4)],
        loss_reduction="mean",
    )


def test_f3_psilora_grad_accumulation_matches_scaled_lite_sum_reduction() -> None:
    _assert_f3_matches_scaled_lite(
        [torch.randn(5, 4), torch.randn(3, 4)],
        loss_reduction="sum",
    )


def test_f3_psilora_interface_does_not_accept_fixed_path_args() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    with pytest.raises(TypeError):
        F3PSILoraOptimizer(
            model.parameters(),
            model_context=model,
            lr=0.1,
            lookahead_iters=0,
        )
    with pytest.raises(TypeError):
        F3PSILoraOptimizer(
            model.parameters(),
            model_context=model,
            lr=0.1,
            metric_power=0.5,
        )


def test_f3_psilora_updates_non_lora_parameters_with_auxiliary_adam() -> None:
    torch.manual_seed(11)
    model = nn.Sequential(
        LoRALinear(in_features=4, out_features=3, rank=2, bias=False),
        nn.Linear(3, 1, bias=False),
    )
    optimizer = F3PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        prox_reg=1e-2,
        betas=(0.0, 0.9),
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-2, "weight_decay": 0.0},
    )
    head = model[1]
    before = head.weight.detach().clone()

    loss = model(torch.randn(6, 4)).pow(2).mean()
    loss.backward()
    optimizer.step()

    assert not torch.allclose(head.weight, before)
    assert "exp_avg" in optimizer.state[head.weight]


def test_f3_psilora_no_param_grad_path_disables_lora_param_grads() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = F3PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        no_lora_autograd_grads=True,
    )

    assert model.lora_A.requires_grad is False
    assert model.lora_B.requires_grad is False

    loss = model(torch.randn(5, 4)).pow(2).mean()
    loss.backward()

    assert optimizer._f3_accumulators
    optimizer.step()
    assert model.lora_A.grad is None
    assert model.lora_B.grad is None


def test_f3_psilora_no_param_grad_path_accumulates_through_frozen_stack() -> None:
    model = nn.Sequential(
        LoRALinear(in_features=4, out_features=5, rank=2, bias=False),
        nn.GELU(),
        LoRALinear(in_features=5, out_features=3, rank=2, bias=False),
        nn.Linear(3, 1, bias=False),
    )
    with torch.no_grad():
        model[0].lora_B.normal_(mean=0.0, std=0.1)
        model[2].lora_B.normal_(mean=0.0, std=0.1)
    optimizer = F3PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        no_lora_autograd_grads=True,
    )

    loss = model(torch.randn(6, 4)).pow(2).mean()
    loss.backward()

    assert len(optimizer._f3_accumulators) == 2
    for accumulator in optimizer._f3_accumulators.values():
        assert accumulator.grad_in.norm() > 0
        assert accumulator.grad_out.norm() > 0


def test_f3_psilora_repeated_no_param_grad_steps_stay_finite() -> None:
    torch.manual_seed(17)
    model = nn.Sequential(
        LoRALinear(in_features=4, out_features=6, rank=2, bias=False),
        nn.Tanh(),
        LoRALinear(in_features=6, out_features=3, rank=2, bias=False),
        nn.Linear(3, 1, bias=False),
    )
    with torch.no_grad():
        model[0].lora_B.normal_(mean=0.0, std=0.1)
        model[2].lora_B.normal_(mean=0.0, std=0.1)
    optimizer = F3PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.5,
        prox_reg=1e-5,
        betas=(0.9, 0.99),
        damping=1e-5,
        max_grad_norm=1.0,
        no_lora_autograd_grads=True,
    )

    for _ in range(120):
        optimizer.zero_grad(set_to_none=True)
        x = torch.randn(8, 4)
        target = torch.randn(8, 1)
        loss = (model(x) - target).pow(2).mean()
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()

    for parameter in model.parameters():
        assert torch.isfinite(parameter).all()


def test_f3_psilora_tiny_peft_roberta_no_grad_path_stays_finite() -> None:
    pytest.importorskip("peft")
    pytest.importorskip("transformers")
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import RobertaConfig, RobertaForSequenceClassification

    from async_lora_for_hf import AsyncNoGradLoRALinear

    torch.manual_seed(23)
    config = RobertaConfig(
        vocab_size=97,
        hidden_size=24,
        intermediate_size=32,
        num_attention_heads=4,
        num_hidden_layers=1,
        max_position_embeddings=32,
        num_labels=2,
    )
    model = RobertaForSequenceClassification(config)
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        target_modules=["query", "value"],
        r=4,
        lora_alpha=4,
        lora_dropout=0.1,
    )
    peft_config._register_custom_module({nn.Linear: AsyncNoGradLoRALinear})
    model = get_peft_model(model, peft_config)
    optimizer = F3PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.5,
        prox_reg=1e-5,
        betas=(0.9, 0.99),
        damping=1e-5,
        max_grad_norm=1.0,
        adam_args_for_other_parameters={"lr": 1e-4},
        no_lora_autograd_grads=True,
    )

    for _ in range(40):
        optimizer.zero_grad(set_to_none=True)
        input_ids = torch.randint(0, config.vocab_size, (4, 16))
        attention_mask = torch.ones_like(input_ids)
        labels = torch.randint(0, config.num_labels, (4,))
        loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
        assert torch.isfinite(loss)
        loss.backward()
        assert optimizer._f3_accumulators
        optimizer.step()

    for parameter in model.parameters():
        assert torch.isfinite(parameter).all()
