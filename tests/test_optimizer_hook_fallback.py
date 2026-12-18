
import pytest
import torch
import torch.nn as nn

from src.models import LoRALinear
from src.psilora.optimizers.base import LoRAFactorBatch
from src.psilora.optimizers import (
    AdamWWithLoRAPro,
    F3PSILoraOptimizer,
    PSILORA_MODULE_KEY,
    PSILoraAsyncOptimizer,
    PSILoraOptimizer,
    ScaledPSILoraAsyncOptimizer,
    ScaledPSILoraOptimizer,
)


class _PeftStyleLoRALinear(nn.Module):
    def __init__(self, *, in_features: int = 4, out_features: int = 3, rank: int = 2, active_adapters: list[str] | None = None):
        super().__init__()
        self.base_layer = nn.Linear(in_features, out_features, bias=False)
        self.lora_A = nn.ModuleDict(
            {
                "default": nn.Linear(in_features, rank, bias=False),
                "alt": nn.Linear(in_features, rank, bias=False),
            }
        )
        self.lora_B = nn.ModuleDict(
            {
                "default": nn.Linear(rank, out_features, bias=False),
                "alt": nn.Linear(rank, out_features, bias=False),
            }
        )
        self.r = {"default": rank, "alt": rank}
        self.active_adapters = list(active_adapters or ["default"])

    def _active_adapter(self) -> str:
        for adapter_name in self.active_adapters:
            if adapter_name in self.lora_A and adapter_name in self.lora_B:
                return adapter_name
        return "default"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        adapter = self._active_adapter()
        return self.base_layer(x) + self.lora_B[adapter](self.lora_A[adapter](x))


def _build_optimizer() -> tuple[LoRALinear, PSILoraOptimizer, str]:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=0.0,
        momentum=0.0,
    )
    module_key = getattr(model, PSILORA_MODULE_KEY)
    return model, optimizer, module_key


def _build_scaled_optimizer() -> tuple[LoRALinear, ScaledPSILoraOptimizer, str]:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.9, 0.99),
        damping=1e-5,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=0.5,
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )
    module_key = getattr(model, PSILORA_MODULE_KEY)
    return model, optimizer, module_key


def test_lora_hook_cache_populated_then_cleared_on_step() -> None:
    model, optimizer, module_key = _build_optimizer()

    inputs = torch.randn(5, 4)
    loss = model(inputs).pow(2).mean()
    loss.backward()

    assert module_key in optimizer.inputs
    assert module_key in optimizer.grad_outputs
    assert optimizer.inputs[module_key].shape == (5, 4)
    assert optimizer.grad_outputs[module_key].shape == (5, 3)
    assert optimizer.is_stale_grad_outputs[module_key] is False

    optimizer.step()

    assert module_key not in optimizer.inputs
    assert module_key not in optimizer.grad_outputs
    assert optimizer.is_stale_grad_outputs[module_key] is True
    assert optimizer.fallback_step_count == 0


def test_sync_hook_accumulates_after_complete_backward_pair() -> None:
    model, optimizer, module_key = _build_optimizer()

    first_loss = model(torch.randn(3, 4)).pow(2).mean()
    first_loss.backward()

    assert optimizer.inputs[module_key].shape == (3, 4)
    assert optimizer.grad_outputs[module_key].shape == (3, 3)
    assert optimizer.is_stale_grad_outputs[module_key] is False

    second_loss = model(torch.randn(4, 4)).pow(2).mean()
    second_loss.backward()

    assert optimizer.inputs[module_key].shape == (4, 4)
    assert optimizer.grad_outputs[module_key].shape == (4, 3)
    factor_batch = optimizer._factor_batches[module_key]
    assert len(factor_batch) == 2
    assert factor_batch.inputs[0].shape == (3, 4)
    assert factor_batch.grad_outputs[0].shape == (3, 3)
    assert factor_batch.inputs[1].shape == (4, 4)
    assert factor_batch.grad_outputs[1].shape == (4, 3)

    optimizer.step()
    assert optimizer.fallback_step_count == 0
    assert module_key not in optimizer._factor_batches


def test_psilora_sync_multi_packet_accumulation_avoids_concat(monkeypatch: pytest.MonkeyPatch) -> None:
    model, optimizer, module_key = _build_optimizer()
    torch_cat = torch.cat

    def _cat_should_not_run(*args, **kwargs):
        raise AssertionError("torch.cat should not run while accumulating sync PSI-LoRA packets")

    monkeypatch.setattr(torch, "cat", _cat_should_not_run)
    for _ in range(2):
        loss = model(torch.randn(5, 4)).pow(2).mean()
        loss.backward()

    assert len(optimizer._factor_batches[module_key]) == 2
    monkeypatch.setattr(torch, "cat", torch_cat)
    optimizer.step()
    assert module_key not in optimizer._factor_batches


def test_scaled_psilora_sync_multi_packet_accumulation_avoids_concat(monkeypatch: pytest.MonkeyPatch) -> None:
    model, optimizer, module_key = _build_scaled_optimizer()
    torch_cat = torch.cat

    def _cat_should_not_run(*args, **kwargs):
        raise AssertionError("torch.cat should not run while accumulating sync scaled PSI-LoRA packets")

    monkeypatch.setattr(torch, "cat", _cat_should_not_run)
    for _ in range(2):
        loss = model(torch.randn(5, 4)).pow(2).mean()
        loss.backward()

    assert len(optimizer._factor_batches[module_key]) == 2
    monkeypatch.setattr(torch, "cat", torch_cat)
    optimizer.step()
    assert module_key not in optimizer._factor_batches


def test_fallback_step_counter_increments_when_cache_is_missing() -> None:
    model, optimizer, module_key = _build_optimizer()

    # First perform one regular step so the hook caches are consumed.
    loss = model(torch.randn(4, 4)).pow(2).mean()
    loss.backward()
    optimizer.step()

    assert module_key not in optimizer.inputs
    assert module_key not in optimizer.grad_outputs

    # Trigger fallback by providing LoRA grads without corresponding hook caches.
    model.lora_A.grad = torch.ones_like(model.lora_A)
    model.lora_B.grad = torch.ones_like(model.lora_B)
    before = optimizer.fallback_step_count
    optimizer.step()

    assert optimizer.fallback_step_count == before + 1


def test_scaled_fallback_step_counter_increments_when_cache_is_missing() -> None:
    model, optimizer, module_key = _build_scaled_optimizer()

    loss = model(torch.randn(4, 4)).pow(2).mean()
    loss.backward()
    optimizer.step()

    assert module_key not in optimizer.inputs
    assert module_key not in optimizer.grad_outputs

    model.lora_A.grad = torch.ones_like(model.lora_A)
    model.lora_B.grad = torch.ones_like(model.lora_B)
    before = optimizer.fallback_step_count
    optimizer.step()

    assert optimizer.fallback_step_count == before + 1


def test_scaled_missing_cache_without_grads_skips_without_fallback_increment() -> None:
    model, optimizer, module_key = _build_scaled_optimizer()

    loss = model(torch.randn(4, 4)).pow(2).mean()
    loss.backward()
    optimizer.step()

    assert module_key not in optimizer.inputs
    assert module_key not in optimizer.grad_outputs
    model.lora_A.grad = None
    model.lora_B.grad = None
    before = optimizer.fallback_step_count
    optimizer.step()

    assert optimizer.fallback_step_count == before


def test_clip_grads_does_not_mutate_cached_lora_factors() -> None:
    model, optimizer, module_key = _build_optimizer()

    loss = model(torch.randn(6, 4)).pow(2).mean()
    loss.backward()

    cached_input = optimizer.inputs[module_key].detach().clone()
    cached_grad_output = optimizer.grad_outputs[module_key].detach().clone()

    clip_coef = optimizer.clip_grads_(max_grad_norm=0.05)

    assert 0.0 < clip_coef <= 1.0
    assert torch.allclose(optimizer.inputs[module_key], cached_input, atol=0.0, rtol=0.0)
    assert torch.allclose(optimizer.grad_outputs[module_key], cached_grad_output, atol=0.0, rtol=0.0)


def test_clip_grads_supports_mixed_cached_factor_dtypes() -> None:
    model, optimizer, module_key = _build_optimizer()

    optimizer.inputs[module_key] = torch.randn(5, 4, dtype=torch.float32)
    optimizer.grad_outputs[module_key] = torch.randn(5, 3, dtype=torch.bfloat16)

    clip_coef = optimizer.clip_grads_(max_grad_norm=0.05)
    assert 0.0 < clip_coef <= 1.0


def test_bf16_output_clip_norm_matches_bf16_gemm_with_fp32_accumulation() -> None:
    torch.manual_seed(29)
    inputs = [torch.randn(5, 4), torch.randn(3, 4)]
    grad_outputs = [torch.randn(5, 3), torch.randn(3, 3)]
    batch = LoRAFactorBatch(inputs, grad_outputs)

    expected_grad = sum(
        (
            grad_output.to(torch.bfloat16).T
            @ input.to(torch.bfloat16)
        ).to(torch.float32)
        for input, grad_output in zip(inputs, grad_outputs)
    )

    actual = batch.grad_norm_square(clip_norm_mode="bf16_output")

    assert actual == pytest.approx(expected_grad.square().sum().item(), rel=0.0, abs=0.0)


def test_bf16_output_clip_norm_synchronizes_once_across_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(31)
    model = nn.Sequential(
        LoRALinear(in_features=4, out_features=3, rank=2, bias=False),
        LoRALinear(in_features=3, out_features=2, rank=2, bias=False),
    )
    optimizer = PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        max_grad_norm=0.05,
        clip_norm_mode="bf16_output",
    )
    model(torch.randn(6, 4)).square().mean().backward()

    original_item = torch.Tensor.item
    item_calls = 0

    def counted_item(tensor, *args, **kwargs):
        nonlocal item_calls
        item_calls += 1
        return original_item(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "item", counted_item)
    optimizer.clip_grads_(max_grad_norm=0.05)

    assert item_calls == 1


def test_clip_norm_mode_rejects_unknown_backend() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    with pytest.raises(ValueError, match="clip_norm_mode"):
        PSILoraOptimizer(
            model.parameters(),
            model_context=model,
            clip_norm_mode="unknown",
        )


def test_scaled_runtime_metrics_report_clipping_decision() -> None:
    torch.manual_seed(19)
    model, optimizer, _ = _build_scaled_optimizer()
    optimizer.param_groups[0]["max_grad_norm"] = 0.05

    loss = model(torch.randn(6, 4)).pow(2).mean().mul(100.0)
    loss.backward()
    optimizer.step()

    metrics = optimizer.get_runtime_metrics()
    assert metrics["clip_time_s"] >= 0.0
    assert metrics["clip_total_norm"] > 0.05
    assert 0.0 < metrics["clip_coef"] < 1.0
    assert metrics["clip_active"] == 1


@pytest.mark.parametrize("metric_type", ["diagonal", "lowrank"])
def test_scaled_sync_no_grad_mode_updates_from_hook_factors(metric_type: str) -> None:
    torch.manual_seed(37)
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.0, 0.99),
        damping=1e-5,
        metric_type=metric_type,
        kfac_metric=True,
        metric_power=0.5,
        no_lora_autograd_grads=True,
    )
    before_in = model.lora_A.detach().clone()
    before_out = model.lora_B.detach().clone()

    model(torch.randn(6, 4)).square().mean().backward()

    assert model.lora_A.grad is None
    assert model.lora_B.grad is None
    optimizer.step()
    assert optimizer.fallback_step_count == 0
    assert not torch.equal(model.lora_A, before_in) or not torch.equal(model.lora_B, before_out)


def test_scaled_checkpoint_recompute_keeps_hook_factor_rows_aligned() -> None:
    from torch.utils.checkpoint import checkpoint

    class _CheckpointedLoRA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return checkpoint(self.layer, x, use_reentrant=False)

    model = _CheckpointedLoRA()
    optimizer = ScaledPSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.9, 0.99),
        damping=1e-5,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=0.5,
        max_grad_norm=0.05,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    inputs = torch.randn(5, 4, requires_grad=True)
    targets = torch.randn(5, 3)
    loss = torch.nn.functional.mse_loss(model(inputs), targets, reduction="mean")
    loss.backward()

    module_key = getattr(model.layer, PSILORA_MODULE_KEY)
    assert optimizer.inputs[module_key].shape == (5, 4)
    assert optimizer.grad_outputs[module_key].shape == (5, 3)

    optimizer.step()
    assert optimizer.fallback_step_count == 0


def test_lora_pro_adamw_fallback_step_counter_increments_on_missing_grads() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = AdamWWithLoRAPro(model.parameters(), model_context=model, lr=0.01, weight_decay=0.0)

    assert optimizer.fallback_step_count == 0
    optimizer.step()
    assert optimizer.fallback_step_count == 1


def test_params_first_constructor_with_model_context_is_supported() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=0.0,
        momentum=0.0,
    )

    loss = model(torch.randn(4, 4)).pow(2).mean()
    loss.backward()
    optimizer.step()

    assert isinstance(optimizer, PSILoraOptimizer)


def test_from_model_constructor_is_supported() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = PSILoraOptimizer.from_model(
        model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=0.0,
        momentum=0.0,
    )

    assert isinstance(optimizer, PSILoraOptimizer)


def test_missing_model_context_raises_clear_error() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    with pytest.raises(TypeError):
        PSILoraOptimizer(
            model.parameters(),
            lr=0.1,
            lookahead_iters=0,
            prox_reg=0.0,
            momentum=0.0,
        )


def test_psilora_async_does_not_persist_grad_output_cache_and_keeps_lora_grads_none() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = PSILoraAsyncOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=0.0,
        momentum=0.0,
    )

    loss = model(torch.randn(5, 4)).pow(2).mean()
    loss.backward()
    module_key = getattr(model, PSILORA_MODULE_KEY)

    assert module_key not in optimizer.grad_outputs
    assert model.lora_A.grad is None
    assert model.lora_B.grad is None

    optimizer.step()
    assert module_key not in optimizer.grad_outputs


def test_psilora_async_single_packet_step_avoids_concat(monkeypatch: pytest.MonkeyPatch) -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = PSILoraAsyncOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=0.0,
        momentum=0.0,
    )

    loss = model(torch.randn(5, 4)).pow(2).mean()
    loss.backward()

    def _cat_should_not_run(*args, **kwargs):
        raise AssertionError("torch.cat should not run for single-packet async step")

    monkeypatch.setattr(torch, "cat", _cat_should_not_run)
    optimizer.step()


def test_psilora_async_multi_packet_step_avoids_concat(monkeypatch: pytest.MonkeyPatch) -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = PSILoraAsyncOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=0.0,
        momentum=0.0,
    )

    for _ in range(2):
        loss = model(torch.randn(5, 4)).pow(2).mean()
        loss.backward()

    def _cat_should_not_run(*args, **kwargs):
        raise AssertionError("torch.cat should not run for multi-packet async step")

    monkeypatch.setattr(torch, "cat", _cat_should_not_run)
    optimizer.step()


def test_psilora_async_packet_queue_is_bounded() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = PSILoraAsyncOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=0.0,
        momentum=0.0,
        async_packet_queue_size=1,
    )
    module_key = getattr(model, PSILORA_MODULE_KEY)

    for _ in range(2):
        loss = model(torch.randn(5, 4)).pow(2).mean()
        loss.backward()

    assert len(optimizer._async_packets[module_key]) == 1
    assert optimizer._async_packets_dropped >= 1
    optimizer.step()


def test_psilora_async_no_param_grad_path_disables_lora_param_grads() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = PSILoraAsyncOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=0.0,
        momentum=0.0,
        no_lora_autograd_grads=True,
    )

    assert model.lora_A.requires_grad is False
    assert model.lora_B.requires_grad is False

    loss = model(torch.randn(5, 4)).pow(2).mean()
    loss.backward()
    optimizer.step()

    assert model.lora_A.grad is None
    assert model.lora_B.grad is None


def test_psilora_async_no_param_grad_path_enables_custom_bridge_and_clears_proxy_grad() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = PSILoraAsyncOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=0.0,
        momentum=0.0,
        no_lora_autograd_grads=True,
    )

    assert bool(getattr(model, "_psilora_no_lora_autograd_bridge_enabled")) is True

    loss = model(torch.randn(5, 4)).pow(2).mean()
    loss.backward()
    proxy = getattr(model, "_psilora_no_lora_autograd_bridge_proxy")
    assert proxy.grad is None
    proxy.grad = torch.ones_like(proxy)

    optimizer.step()
    assert proxy.grad is None


def test_psilora_async_no_param_grad_path_requires_custom_module_support() -> None:
    model = _PeftStyleLoRALinear(active_adapters=["default"])
    with pytest.raises(RuntimeError, match="custom no-grad LoRA modules"):
        PSILoraAsyncOptimizer(
            model.parameters(),
            model_context=model,
            lr=0.1,
            lookahead_iters=0,
            prox_reg=0.0,
            momentum=0.0,
            no_lora_autograd_grads=True,
        )


def test_psilora_async_can_retain_lora_autograd_grads_when_opted_out() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = PSILoraAsyncOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=0.0,
        momentum=0.0,
        no_lora_autograd_grads=False,
    )

    assert model.lora_A.requires_grad is True
    assert model.lora_B.requires_grad is True

    loss = model(torch.randn(5, 4)).pow(2).mean()
    loss.backward()
    optimizer.step()

    assert model.lora_A.grad is None
    assert model.lora_B.grad is None


def test_scaled_psilora_async_does_not_persist_grad_output_cache() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = ScaledPSILoraAsyncOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.9, 0.99),
        damping=1e-5,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=0.5,
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    loss = model(torch.randn(5, 4)).pow(2).mean()
    loss.backward()
    module_key = getattr(model, PSILORA_MODULE_KEY)

    assert module_key not in optimizer.grad_outputs
    assert model.lora_A.grad is None
    assert model.lora_B.grad is None

    optimizer.step()
    assert module_key not in optimizer.grad_outputs


def test_scaled_psilora_async_single_packet_step_avoids_concat(monkeypatch: pytest.MonkeyPatch) -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = ScaledPSILoraAsyncOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.9, 0.99),
        damping=1e-5,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=0.5,
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    loss = model(torch.randn(5, 4)).pow(2).mean()
    loss.backward()

    def _cat_should_not_run(*args, **kwargs):
        raise AssertionError("torch.cat should not run for single-packet scaled async step")

    monkeypatch.setattr(torch, "cat", _cat_should_not_run)
    optimizer.step()


def test_scaled_psilora_async_multi_packet_step_avoids_concat(monkeypatch: pytest.MonkeyPatch) -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = ScaledPSILoraAsyncOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.9, 0.99),
        damping=1e-5,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=0.5,
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    for _ in range(2):
        loss = model(torch.randn(5, 4)).pow(2).mean()
        loss.backward()

    def _cat_should_not_run(*args, **kwargs):
        raise AssertionError("torch.cat should not run for multi-packet scaled async step")

    monkeypatch.setattr(torch, "cat", _cat_should_not_run)
    optimizer.step()


def test_scaled_psilora_async_forward_recompute_input_cache_avoids_concat(monkeypatch: pytest.MonkeyPatch) -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = ScaledPSILoraAsyncOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.9, 0.99),
        damping=1e-5,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=0.5,
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )

    _ = model(torch.randn(5, 4))

    def _cat_should_not_run(*args, **kwargs):
        raise AssertionError("torch.cat should not run when async forward hooks fire before backward")

    monkeypatch.setattr(torch, "cat", _cat_should_not_run)
    loss = model(torch.randn(5, 4)).pow(2).mean()
    loss.backward()
    optimizer.step()


def test_f3_psilora_grad_accumulation_avoids_concat(monkeypatch: pytest.MonkeyPatch) -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = F3PSILoraOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        prox_reg=1e-2,
        betas=(0.9, 0.99),
        damping=1e-5,
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
    )
    module_key = getattr(model, PSILORA_MODULE_KEY)

    for _ in range(2):
        loss = model(torch.randn(5, 4)).pow(2).mean()
        loss.backward()

    assert module_key in optimizer._f3_accumulators
    assert optimizer._f3_accumulators[module_key].batch_size == 10
    assert optimizer._f3_accumulators[module_key].grad_in.shape == model.lora_A.shape
    assert optimizer._f3_accumulators[module_key].grad_out.shape == model.lora_B.shape
    assert module_key not in optimizer.inputs

    def _cat_should_not_run(*args, **kwargs):
        raise AssertionError("torch.cat should not run for f3_psilora accumulation or step")

    monkeypatch.setattr(torch, "cat", _cat_should_not_run)
    optimizer.step()

    assert module_key not in optimizer._f3_accumulators


def test_scaled_psilora_async_no_param_grad_path_disables_lora_param_grads() -> None:
    model = LoRALinear(in_features=4, out_features=3, rank=2, bias=False)
    optimizer = ScaledPSILoraAsyncOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=1e-2,
        betas=(0.9, 0.99),
        damping=1e-5,
        metric_type="diagonal",
        kfac_metric=True,
        metric_power=0.5,
        max_grad_norm=0.0,
        adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
        no_lora_autograd_grads=True,
    )

    assert model.lora_A.requires_grad is False
    assert model.lora_B.requires_grad is False

    loss = model(torch.randn(5, 4)).pow(2).mean()
    loss.backward()
    optimizer.step()

    assert model.lora_A.grad is None
    assert model.lora_B.grad is None


def test_scaled_psilora_async_no_param_grad_path_requires_custom_module_support() -> None:
    model = _PeftStyleLoRALinear(active_adapters=["default"])
    with pytest.raises(RuntimeError, match="custom no-grad LoRA modules"):
        ScaledPSILoraAsyncOptimizer(
            model.parameters(),
            model_context=model,
            lr=0.1,
            lookahead_iters=0,
            prox_reg=1e-2,
            betas=(0.9, 0.99),
            damping=1e-5,
            metric_type="diagonal",
            kfac_metric=True,
            metric_power=0.5,
            max_grad_norm=0.0,
            adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
            no_lora_autograd_grads=True,
        )


def test_psilora_async_supports_single_active_peft_adapter_container() -> None:
    torch.manual_seed(123)
    model = _PeftStyleLoRALinear(active_adapters=["default"])
    optimizer = PSILoraAsyncOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=0.0,
        momentum=0.0,
    )

    loss = model(torch.randn(5, 4)).pow(2).mean()
    loss.backward()
    optimizer.step()

    module_key = getattr(model, PSILORA_MODULE_KEY)
    assert optimizer._pinned_adapter_by_key[module_key] == "default"


def test_psilora_async_rejects_multiple_active_peft_adapters() -> None:
    model = _PeftStyleLoRALinear(active_adapters=["default", "alt"])

    with pytest.raises(NotImplementedError, match="one active adapter per module"):
        PSILoraAsyncOptimizer(
            model.parameters(),
            model_context=model,
            lr=0.1,
            lookahead_iters=0,
            prox_reg=0.0,
            momentum=0.0,
        )


def test_psilora_async_rejects_adapter_switch_after_init() -> None:
    model = _PeftStyleLoRALinear(active_adapters=["default"])
    optimizer = PSILoraAsyncOptimizer(
        model.parameters(),
        model_context=model,
        lr=0.1,
        lookahead_iters=0,
        prox_reg=0.0,
        momentum=0.0,
    )
    model.active_adapters = ["alt"]

    with pytest.raises(RuntimeError, match="detected adapter switch"):
        loss = model(torch.randn(4, 4)).pow(2).mean()
        loss.backward()

    del optimizer


def test_scaled_psilora_async_rejects_multiple_active_peft_adapters() -> None:
    model = _PeftStyleLoRALinear(active_adapters=["default", "alt"])

    with pytest.raises(NotImplementedError, match="one active adapter per module"):
        ScaledPSILoraAsyncOptimizer(
            model.parameters(),
            model_context=model,
            lr=0.1,
            lookahead_iters=0,
            prox_reg=1e-2,
            betas=(0.9, 0.99),
            damping=1e-5,
            metric_type="diagonal",
            kfac_metric=True,
            metric_power=0.5,
            max_grad_norm=0.0,
            adam_args_for_other_parameters={"lr": 1e-3, "weight_decay": 0.0},
        )
