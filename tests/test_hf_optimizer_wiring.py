from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")

from hf_optimizer_utils import (
    HF_INTERNAL_GRAD_CLIP_DISABLE_VALUE,
    build_hf_optimizer_cls_and_kwargs,
)
from hf_adapter_utils import instrument_hf_trainer_with_optimizer_metrics
from psilora_training_args import is_sgd_optimizer, resolve_adapter_config
from psilora.optimizers import (
    AdamWWithPreconditionedLora,
    AdamWWithLoRAPro,
    F3PSILoraOptimizer,
    PSILoraAsyncOptimizer,
    PSILoraOptimizer,
    SGDWithPreconditionedLora,
    ScaledPSILoraAsyncOptimizer,
    ScaledPSILoraOptimizer,
)


def _make_training_args(**overrides):
    defaults = dict(
        optim="sgd",
        learning_rate=1e-3,
        momentum=0.9,
        weight_decay=0.0,
        max_grad_norm=1.0,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        adapter_method="full",
        adapter_optimizer="default",
        target_modules="q_proj",
        galore_rank=2,
        galore_update_proj_gap=10,
        galore_scale=0.25,
        galore_proj_type="std",
        psilora_prox_reg=1e-5,
        psilora_update_prox_reg=None,
        psilora_momentum_prox_reg=None,
        psilora_metric_prox_reg=None,
        psilora_min_metric_prox_reg=1e-8,
        psilora_min_momentum_prox_reg=0.0,
        psilora_min_update_prox_reg=1e-5,
        psilora_lookahead_iters=1,
        psilora_damping=1e-5,
        psilora_beta1=0.9,
        psilora_beta2=0.999,
        psilora_kfac_metric=False,
        psilora_metric_type="diagonal",
        psilora_lowrank_diag_scale=1.0,
        psilora_lowrank_power_mode="additive",
        psilora_metric_power=0.5,
        psilora_compile_projection=False,
        psilora_clip_norm_mode="fp32",
        psilora_rank_multiplier=1.0,
        psilora_momentum_rank_multiplier=None,
        psilora_metric_rank_multiplier=None,
        psilora_scale_prox_reg_with_lr=True,
        psilora_async_no_lora_autograd_grads=True,
        psilora_no_lora_autograd_grads=False,
        scaled_psilora_momentum_mode="normal",
        lora_pro_eps=1e-8,
        learning_rate_for_non_lora=5e-5,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_is_sgd_optimizer_helper_handles_plain_and_suffixed_names() -> None:
    assert is_sgd_optimizer("sgd")
    assert is_sgd_optimizer("sgd_custom")
    assert not is_sgd_optimizer("adamw_torch")


@pytest.mark.parametrize(
    ("overrides", "expected_method", "expected_optimizer_mode"),
    [
        ({"adapter_method": "lora"}, "lora", "default"),
        ({"adapter_method": "dora"}, "dora", "default"),
        ({"adapter_method": "lora", "adapter_optimizer": "lora_pro"}, "lora", "lora_pro"),
        ({"adapter_method": "lora", "adapter_optimizer": "precond_lora"}, "lora", "precond_lora"),
        ({"adapter_method": "lora", "adapter_optimizer": "scaled_psilora"}, "lora", "psilora"),
        ({"adapter_method": "lora", "adapter_optimizer": "psilora_async"}, "lora", "psilora"),
        ({"adapter_method": "lora", "adapter_optimizer": "scaled_psilora_async"}, "lora", "psilora"),
        ({"adapter_method": "lora", "adapter_optimizer": "f3_psilora"}, "lora", "psilora"),
    ],
)
def test_resolve_adapter_config_exposes_method_and_optimizer_mode(
    overrides: dict, expected_method: str, expected_optimizer_mode: str
) -> None:
    args = _make_training_args(**overrides)

    adapter_config = resolve_adapter_config(args)

    assert adapter_config.method == expected_method
    assert adapter_config.optimizer_mode == expected_optimizer_mode


def test_default_sgd_path_keeps_standard_kwargs() -> None:
    args = _make_training_args()
    model = torch.nn.Linear(4, 3)

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_cls is torch.optim.SGD
    assert "params" not in optimizer_kwargs
    assert "model_context" not in optimizer_kwargs
    assert "model" not in optimizer_kwargs


def test_default_non_sgd_path_uses_transformers_default_optimizer() -> None:
    args = _make_training_args(optim="adamw_torch")
    model = torch.nn.Linear(4, 3)

    optimizer_cls_and_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_cls_and_kwargs is None


def test_galore_path_groups_target_weights_and_uses_low_rank_state() -> None:
    from galore_torch import GaLoreAdamW

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Linear(6, 8)
            self.output = torch.nn.Linear(8, 3)

        def forward(self, inputs):
            return self.output(self.q_proj(inputs))

    args = _make_training_args(
        adapter_method="full",
        adapter_optimizer="galore",
        optim="adamw_torch",
    )
    model = TinyModel()

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_cls is GaLoreAdamW
    projected_group = next(group for group in optimizer_kwargs["params"] if "rank" in group)
    assert projected_group["params"] == [model.q_proj.weight]
    assert projected_group["rank"] == 2
    regular_group = next(group for group in optimizer_kwargs["params"] if "rank" not in group)
    assert {id(parameter) for parameter in regular_group["params"]} == {
        id(model.q_proj.bias),
        id(model.output.weight),
        id(model.output.bias),
    }

    params = optimizer_kwargs.pop("params")
    optimizer = optimizer_cls(params, **optimizer_kwargs)
    model(torch.randn(4, 6)).square().mean().backward()
    optimizer.step()

    assert tuple(optimizer.state[model.q_proj.weight]["exp_avg"].shape) == (8, 2)


def test_psilora_kwargs_use_params_and_model_context() -> None:
    args = _make_training_args(adapter_method="lora", adapter_optimizer="psilora", optim="sgd")
    model = torch.nn.Linear(4, 3)

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_cls is PSILoraOptimizer
    assert "params" in optimizer_kwargs
    assert "model_context" in optimizer_kwargs
    assert "model" not in optimizer_kwargs
    assert tuple(optimizer_kwargs["params"]) == tuple(model.parameters())
    assert optimizer_kwargs["model_context"] is model
    assert args.max_grad_norm == pytest.approx(HF_INTERNAL_GRAD_CLIP_DISABLE_VALUE)
    assert optimizer_kwargs["prox_reg"] == pytest.approx(args.psilora_prox_reg)
    assert optimizer_kwargs["prox_reg_momentum"] == pytest.approx(args.psilora_prox_reg)
    assert optimizer_kwargs["min_momentum_prox_reg"] == pytest.approx(0.0)
    assert optimizer_kwargs["momentum_rank_multiplier"] == pytest.approx(args.psilora_rank_multiplier)
    assert "metric_rank_multiplier" not in optimizer_kwargs
    assert "rank_multiplier" not in optimizer_kwargs
    assert optimizer_kwargs["scale_prox_reg_with_lr"] is True


def test_scaled_psilora_kwargs_use_params_and_model_context() -> None:
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer="scaled_psilora",
        optim="sgd",
    )
    model = torch.nn.Linear(4, 3)

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_cls is ScaledPSILoraOptimizer
    assert "params" in optimizer_kwargs
    assert "model_context" in optimizer_kwargs
    assert "model" not in optimizer_kwargs
    assert tuple(optimizer_kwargs["params"]) == tuple(model.parameters())
    assert optimizer_kwargs["model_context"] is model
    assert args.max_grad_norm == pytest.approx(HF_INTERNAL_GRAD_CLIP_DISABLE_VALUE)
    assert optimizer_kwargs["prox_reg"] == pytest.approx(args.psilora_prox_reg)
    assert optimizer_kwargs["update_prox_reg"] == pytest.approx(args.psilora_prox_reg)
    assert optimizer_kwargs["momentum_prox_reg"] == pytest.approx(args.psilora_prox_reg)
    assert optimizer_kwargs["metric_prox_reg"] == pytest.approx(args.psilora_prox_reg)
    assert optimizer_kwargs["min_momentum_prox_reg"] == pytest.approx(0.0)
    assert optimizer_kwargs["momentum_rank_multiplier"] == pytest.approx(args.psilora_rank_multiplier)
    assert optimizer_kwargs["metric_rank_multiplier"] == pytest.approx(args.psilora_rank_multiplier)
    assert optimizer_kwargs["metric_type"] == "diagonal"
    assert optimizer_kwargs["lowrank_diag_scale"] == pytest.approx(1.0)
    assert optimizer_kwargs["lowrank_power_mode"] == "additive"
    assert "rank_multiplier" not in optimizer_kwargs
    assert optimizer_kwargs["scale_prox_reg_with_lr"] is True
    assert optimizer_kwargs["scaled_momentum_mode"] == "normal"
    assert optimizer_kwargs["compile_projection"] is False
    assert optimizer_kwargs["clip_norm_mode"] == "fp32"


def test_scaled_psilora_bf16_output_clip_norm_mode_is_wired() -> None:
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer="scaled_psilora",
        optim="sgd",
        psilora_clip_norm_mode="bf16_output",
    )

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(
        args,
        torch.nn.Linear(4, 3),
    )

    assert optimizer_cls is ScaledPSILoraOptimizer
    assert optimizer_kwargs["clip_norm_mode"] == "bf16_output"
    assert optimizer_kwargs["max_grad_norm"] == pytest.approx(1.0)
    assert args.max_grad_norm == pytest.approx(0.0)


def test_scaled_psilora_sync_no_grad_mode_is_wired() -> None:
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer="scaled_psilora",
        optim="sgd",
        psilora_no_lora_autograd_grads=True,
    )

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(
        args,
        torch.nn.Linear(4, 3),
    )

    assert optimizer_cls is ScaledPSILoraOptimizer
    assert optimizer_kwargs["no_lora_autograd_grads"] is True


def test_async_psilora_rejects_bf16_output_clip_norm_mode() -> None:
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer="scaled_psilora_async",
        optim="sgd",
        psilora_clip_norm_mode="bf16_output",
    )

    with pytest.raises(ValueError, match="currently requires"):
        build_hf_optimizer_cls_and_kwargs(args, torch.nn.Linear(4, 3))


def test_scaled_psilora_compile_projection_option_is_wired() -> None:
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer="scaled_psilora",
        optim="sgd",
        psilora_compile_projection=True,
    )

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(
        args,
        torch.nn.Linear(4, 3),
    )

    assert optimizer_cls is ScaledPSILoraOptimizer
    assert optimizer_kwargs["compile_projection"] is True


def test_f3_psilora_kwargs_use_simple_fixed_interface() -> None:
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer="f3_psilora",
        optim="sgd",
        psilora_prox_reg=3e-5,
        psilora_update_prox_reg=4e-5,
        psilora_momentum_prox_reg=5e-5,
        psilora_min_momentum_prox_reg=6e-6,
        psilora_beta1=0.8,
        psilora_beta2=0.95,
        psilora_damping=1e-5,
        psilora_min_update_prox_reg=7e-6,
    )
    model = torch.nn.Linear(4, 3)

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_cls is F3PSILoraOptimizer
    assert tuple(optimizer_kwargs["params"]) == tuple(model.parameters())
    assert optimizer_kwargs["model_context"] is model
    assert args.max_grad_norm == pytest.approx(HF_INTERNAL_GRAD_CLIP_DISABLE_VALUE)
    assert optimizer_kwargs["prox_reg"] == pytest.approx(3e-5)
    assert optimizer_kwargs["update_prox_reg"] == pytest.approx(4e-5)
    assert optimizer_kwargs["momentum_prox_reg"] == pytest.approx(5e-5)
    assert optimizer_kwargs["min_momentum_prox_reg"] == pytest.approx(6e-6)
    assert optimizer_kwargs["min_update_prox_reg"] == pytest.approx(7e-6)
    assert optimizer_kwargs["betas"] == pytest.approx((0.8, 0.95))
    assert optimizer_kwargs["damping"] == pytest.approx(1e-5)
    assert optimizer_kwargs["no_lora_autograd_grads"] is True
    assert "lookahead_iters" not in optimizer_kwargs
    assert "metric_type" not in optimizer_kwargs
    assert "metric_power" not in optimizer_kwargs
    assert "kfac_metric" not in optimizer_kwargs
    assert "scaled_momentum_mode" not in optimizer_kwargs
    assert "momentum_rank_multiplier" not in optimizer_kwargs
    assert "metric_rank_multiplier" not in optimizer_kwargs


def test_f3_psilora_factory_rejects_conflicting_fixed_path_args() -> None:
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer="f3_psilora",
        optim="sgd",
        psilora_lookahead_iters=3,
    )
    model = torch.nn.Linear(4, 3)

    with pytest.raises(ValueError, match="psilora_iters=0"):
        build_hf_optimizer_cls_and_kwargs(args, model)

    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer="f3_psilora",
        optim="sgd",
        psilora_metric_power=1.0,
    )
    with pytest.raises(ValueError, match="square-root Fisher"):
        build_hf_optimizer_cls_and_kwargs(args, model)


def test_lora_pro_kwargs_use_params_and_model_context() -> None:
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer="lora_pro",
        optim="adamw_torch",
    )
    model = torch.nn.Linear(4, 3)

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_cls is AdamWWithLoRAPro
    assert "params" in optimizer_kwargs
    assert "model_context" in optimizer_kwargs
    assert "model" not in optimizer_kwargs
    assert tuple(optimizer_kwargs["params"]) == tuple(model.parameters())
    assert optimizer_kwargs["model_context"] is model
    assert args.max_grad_norm == pytest.approx(HF_INTERNAL_GRAD_CLIP_DISABLE_VALUE)
    assert optimizer_kwargs["lora_pro_eps"] == pytest.approx(args.lora_pro_eps)


def test_precond_lora_kwargs_use_params_and_model_context() -> None:
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer="precond_lora",
        optim="sgd",
    )
    model = torch.nn.Linear(4, 3)

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_cls is SGDWithPreconditionedLora
    assert "params" in optimizer_kwargs
    assert "model_context" in optimizer_kwargs
    assert "model" not in optimizer_kwargs
    assert tuple(optimizer_kwargs["params"]) == tuple(model.parameters())
    assert optimizer_kwargs["model_context"] is model
    assert args.max_grad_norm == pytest.approx(HF_INTERNAL_GRAD_CLIP_DISABLE_VALUE)
    assert optimizer_kwargs["prox_reg"] == pytest.approx(args.psilora_prox_reg)


def test_precond_lora_adamw_uses_official_optimizer_semantics() -> None:
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer="precond_lora",
        optim="adamw_torch",
        adam_epsilon=3e-7,
    )
    model = torch.nn.Linear(4, 3)

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_cls is AdamWWithPreconditionedLora
    assert optimizer_kwargs["eps"] == pytest.approx(3e-7)
    assert optimizer_kwargs["correct_bias"] is False
    assert optimizer_kwargs["max_grad_norm"] == pytest.approx(1.0)


def test_optimizer_preconditioner_metrics_are_injected_into_hf_logs() -> None:
    class FakeOptimizer:
        @staticmethod
        def get_preconditioner_metrics():
            return {
                "rplora_precondition_attempts": 8,
                "rplora_euclidean_fallbacks": 2,
                "rplora_euclidean_fallback_rate": 0.25,
            }

    class FakeTrainer:
        def __init__(self):
            self.optimizer = SimpleNamespace(optimizer=FakeOptimizer())
            self.logged = None

        def log(self, logs):
            self.logged = logs

    trainer = FakeTrainer()
    instrument_hf_trainer_with_optimizer_metrics(trainer)

    trainer.log({"loss": 1.5})

    assert trainer.logged == {
        "loss": 1.5,
        "rplora_precondition_attempts": 8,
        "rplora_euclidean_fallbacks": 2,
        "rplora_euclidean_fallback_rate": 0.25,
    }


def test_bf16_output_local_grad_norm_is_injected_into_hf_logs() -> None:
    class FakeOptimizer:
        defaults = {"clip_norm_mode": "bf16_output"}
        _last_clip_total_norm = 3.25

    class FakeTrainer:
        def __init__(self):
            self.optimizer = SimpleNamespace(optimizer=FakeOptimizer())
            self.logged = None

        def log(self, logs):
            self.logged = logs

    trainer = FakeTrainer()
    instrument_hf_trainer_with_optimizer_metrics(trainer)

    trainer.log({"loss": 1.5})

    assert trainer.logged == {
        "loss": 1.5,
        "grad_norm": 3.25,
        "local_grad_norm": 3.25,
    }


def test_psilora_runtime_knobs_flow_to_optimizer_kwargs() -> None:
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer="psilora",
        optim="sgd",
        psilora_prox_reg=3e-2,
        psilora_update_prox_reg=4e-2,
        psilora_momentum_prox_reg=5e-2,
        psilora_min_momentum_prox_reg=6e-3,
        psilora_rank_multiplier=2.0,
        psilora_scale_prox_reg_with_lr=False,
    )
    model = torch.nn.Linear(4, 3)

    _, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_kwargs["prox_reg"] == pytest.approx(4e-2)
    assert optimizer_kwargs["prox_reg_momentum"] == pytest.approx(5e-2)
    assert optimizer_kwargs["min_momentum_prox_reg"] == pytest.approx(6e-3)
    assert optimizer_kwargs["momentum_rank_multiplier"] == pytest.approx(2.0)
    assert optimizer_kwargs["scale_prox_reg_with_lr"] is False
    assert args.max_grad_norm == pytest.approx(HF_INTERNAL_GRAD_CLIP_DISABLE_VALUE)


def test_scaled_psilora_runtime_knobs_flow_to_optimizer_kwargs() -> None:
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer="scaled_psilora",
        optim="sgd",
        psilora_prox_reg=3e-2,
        psilora_update_prox_reg=4e-2,
        psilora_momentum_prox_reg=5e-2,
        psilora_metric_prox_reg=6e-2,
        psilora_min_momentum_prox_reg=7e-3,
        psilora_rank_multiplier=2.0,
        psilora_metric_type="lowrank",
        psilora_lowrank_diag_scale=0.25,
        psilora_lowrank_power_mode="additive",
        psilora_kfac_metric=True,
        psilora_scale_prox_reg_with_lr=False,
    )
    model = torch.nn.Linear(4, 3)

    _, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_kwargs["prox_reg"] == pytest.approx(3e-2)
    assert optimizer_kwargs["update_prox_reg"] == pytest.approx(4e-2)
    assert optimizer_kwargs["momentum_prox_reg"] == pytest.approx(5e-2)
    assert optimizer_kwargs["metric_prox_reg"] == pytest.approx(6e-2)
    assert optimizer_kwargs["min_momentum_prox_reg"] == pytest.approx(7e-3)
    assert optimizer_kwargs["momentum_rank_multiplier"] == pytest.approx(2.0)
    assert optimizer_kwargs["metric_rank_multiplier"] == pytest.approx(2.0)
    assert optimizer_kwargs["metric_type"] == "lowrank"
    assert optimizer_kwargs["lowrank_diag_scale"] == pytest.approx(0.25)
    assert optimizer_kwargs["lowrank_power_mode"] == "additive"
    assert optimizer_kwargs["scale_prox_reg_with_lr"] is False


def test_dedicated_rank_multipliers_override_shared_rank_multiplier() -> None:
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer="scaled_psilora",
        optim="sgd",
        psilora_rank_multiplier=2.0,
        psilora_momentum_rank_multiplier=4.0,
        psilora_metric_rank_multiplier=5.0,
    )
    model = torch.nn.Linear(4, 3)

    _, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_kwargs["momentum_rank_multiplier"] == pytest.approx(4.0)
    assert optimizer_kwargs["metric_rank_multiplier"] == pytest.approx(5.0)


@pytest.mark.parametrize(
    ("optimizer_name", "expected_cls", "extra_overrides"),
    [
        ("psilora_async", PSILoraAsyncOptimizer, {}),
        ("scaled_psilora_async", ScaledPSILoraAsyncOptimizer, {"psilora_kfac_metric": True}),
    ],
)
def test_hf_async_psilora_variants_build_supported_optimizer_kwargs(
    optimizer_name: str,
    expected_cls,
    extra_overrides: dict,
) -> None:
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer=optimizer_name,
        optim="sgd",
        **extra_overrides,
    )
    model = torch.nn.Linear(4, 3)

    optimizer_cls, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_cls is expected_cls
    assert tuple(optimizer_kwargs["params"]) == tuple(model.parameters())
    assert optimizer_kwargs["model_context"] is model
    assert args.max_grad_norm == pytest.approx(HF_INTERNAL_GRAD_CLIP_DISABLE_VALUE)
    if optimizer_name == "psilora_async":
        assert optimizer_kwargs["prox_reg"] == pytest.approx(args.psilora_prox_reg)
        assert optimizer_kwargs["prox_reg_momentum"] == pytest.approx(args.psilora_prox_reg)
        assert optimizer_kwargs["min_momentum_prox_reg"] == pytest.approx(0.0)
    else:
        assert optimizer_kwargs["prox_reg"] == pytest.approx(args.psilora_prox_reg)
        assert optimizer_kwargs["update_prox_reg"] == pytest.approx(args.psilora_prox_reg)
        assert optimizer_kwargs["momentum_prox_reg"] == pytest.approx(args.psilora_prox_reg)
        assert optimizer_kwargs["metric_prox_reg"] == pytest.approx(args.psilora_prox_reg)
        assert optimizer_kwargs["min_momentum_prox_reg"] == pytest.approx(0.0)
    assert optimizer_kwargs["scale_prox_reg_with_lr"] is True

    if optimizer_name == "psilora_async":
        assert optimizer_kwargs["no_lora_autograd_grads"] is True
        assert optimizer_kwargs["sgd_args_for_other_parameters"]["lr"] == pytest.approx(
            args.learning_rate_for_non_lora
        )
        assert optimizer_kwargs["sgd_args_for_other_parameters"]["momentum"] == pytest.approx(args.momentum)
        assert "metric_type" not in optimizer_kwargs
    else:
        assert optimizer_kwargs["no_lora_autograd_grads"] is True
        assert optimizer_kwargs["metric_type"] == "diagonal"
        assert optimizer_kwargs["lowrank_diag_scale"] == pytest.approx(1.0)
        assert optimizer_kwargs["lowrank_power_mode"] == "additive"
        assert optimizer_kwargs["kfac_metric"] is True
        assert optimizer_kwargs["scaled_momentum_mode"] == "normal"


@pytest.mark.parametrize("optimizer_name", ["psilora_async", "scaled_psilora_async", "f3_psilora"])
def test_hf_async_psilora_no_lora_autograd_grad_flag_is_configurable(optimizer_name: str) -> None:
    extra_overrides = {"psilora_kfac_metric": True} if optimizer_name == "scaled_psilora_async" else {}
    args = _make_training_args(
        adapter_method="lora",
        adapter_optimizer=optimizer_name,
        optim="sgd",
        psilora_async_no_lora_autograd_grads=False,
        **extra_overrides,
    )
    model = torch.nn.Linear(4, 3)

    _, optimizer_kwargs = build_hf_optimizer_cls_and_kwargs(args, model)

    assert optimizer_kwargs["no_lora_autograd_grads"] is False
