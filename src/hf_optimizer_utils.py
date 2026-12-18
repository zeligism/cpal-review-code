import logging

from psilora.optimizers import (
    AdamWWithLoRAPro,
    AdamWWithPreconditionedLora,
    F3PSILoraOptimizer,
    PSILoraAsyncOptimizer,
    PSILoraOptimizer,
    PSILoraOptimizerFISTA,
    PSILoraOptimizerProj,
    SGDWithLoRAPro,
    SGDWithPreconditionedLora,
    ScaledPSILoraAsyncOptimizer,
    ScaledPSILoraOptimizer,
)
from psilora_training_args import (
    is_sgd_optimizer,
    resolve_adapter_config,
    resolve_psilora_hyperparams,
)

# Lazy HACK: keep HF grad-norm logging on while effectively disabling HF clipping.
HF_INTERNAL_GRAD_CLIP_DISABLE_VALUE = 1e10


def build_hf_optimizer_cls_and_kwargs(training_args, model, log: logging.Logger | None = None):
    optimizer_cls_and_kwargs = _build_default_optimizer_cls_and_kwargs(training_args)
    adapter_config = resolve_adapter_config(training_args)
    psilora_hparams = resolve_psilora_hyperparams(training_args)

    if adapter_config.optimizer_mode == "galore":
        if log is not None:
            log.info("-----> Using GaLore")
        optimizer_cls_and_kwargs = _build_galore_optimizer(training_args, model)
    elif adapter_config.optimizer_mode == "lora_pro":
        if log is not None:
            log.info("-----> Using LoRA-Pro")
        optimizer_cls_and_kwargs = _build_lora_pro_optimizer(training_args, model, psilora_hparams)
        training_args.max_grad_norm = HF_INTERNAL_GRAD_CLIP_DISABLE_VALUE
    elif adapter_config.optimizer_mode == "precond_lora":
        optimizer_cls_and_kwargs = _build_precond_lora_optimizer(training_args, model, psilora_hparams)
        training_args.max_grad_norm = HF_INTERNAL_GRAD_CLIP_DISABLE_VALUE
    elif adapter_config.optimizer_mode == "psilora":
        optimizer_cls_and_kwargs = _build_psilora_optimizer(
            training_args,
            model,
            adapter_config.psilora_variant,
            psilora_hparams,
        )
        training_args.max_grad_norm = (
            0.0
            if psilora_hparams.clip_norm_mode in {"bf16_output", "factor_norm", "lora_norm"}
            else HF_INTERNAL_GRAD_CLIP_DISABLE_VALUE
        )

    return optimizer_cls_and_kwargs


def _build_galore_optimizer(training_args, model):
    from galore_torch import GaLoreAdamW
    from torch import nn

    target_module_names = {
        target_module.strip()
        for target_module in training_args.target_modules.split(",")
        if target_module.strip()
    }
    module_types = (nn.Linear,)
    try:
        from transformers.pytorch_utils import Conv1D

        module_types = (*module_types, Conv1D)
    except ImportError:
        pass

    galore_params = []
    seen_param_ids = set()
    for module_name, module in model.named_modules():
        if not isinstance(module, module_types):
            continue
        if not any(
            module_name == target_name or module_name.endswith(f".{target_name}")
            for target_name in target_module_names
        ):
            continue
        weight = getattr(module, "weight", None)
        if weight is None or not weight.requires_grad or weight.ndim != 2 or id(weight) in seen_param_ids:
            continue
        galore_params.append(weight)
        seen_param_ids.add(id(weight))

    if not galore_params:
        raise ValueError(
            "GaLore did not find any trainable 2D linear weights matching "
            f"--target_modules {training_args.target_modules!r}."
        )

    regular_params = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in seen_param_ids
    ]
    param_groups = []
    if regular_params:
        param_groups.append({"params": regular_params})
    param_groups.append(
        {
            "params": galore_params,
            "rank": training_args.galore_rank,
            "update_proj_gap": training_args.galore_update_proj_gap,
            "scale": training_args.galore_scale,
            "proj_type": training_args.galore_proj_type,
        }
    )
    return (
        GaLoreAdamW,
        {
            "params": param_groups,
            "lr": training_args.learning_rate,
            "betas": (training_args.adam_beta1, training_args.adam_beta2),
            "eps": training_args.adam_epsilon,
            "weight_decay": training_args.weight_decay,
            "no_deprecation_warning": True,
        },
    )


def _build_default_optimizer_cls_and_kwargs(training_args):
    if not is_sgd_optimizer(training_args.optim):
        return None

    from torch.optim import SGD

    return (
        SGD,
        {
            "lr": training_args.learning_rate,
            "momentum": training_args.momentum,
        },
    )


def _build_lora_pro_optimizer(training_args, model, psilora_hparams):
    if is_sgd_optimizer(training_args.optim):
        return (
            SGDWithLoRAPro,
            {
                "params": model.parameters(),
                "model_context": model,
                "lr": training_args.learning_rate,
                "momentum": training_args.momentum,
                "weight_decay": training_args.weight_decay,
                "max_grad_norm": training_args.max_grad_norm,
                "lora_pro_eps": psilora_hparams.lora_pro_eps,
            },
        )

    return (
        AdamWWithLoRAPro,
        {
            "params": model.parameters(),
            "model_context": model,
            "lr": training_args.learning_rate,
            "betas": (training_args.adam_beta1, training_args.adam_beta2),
            "eps": training_args.adam_epsilon,
            "weight_decay": training_args.weight_decay,
            "max_grad_norm": training_args.max_grad_norm,
            "lora_pro_eps": psilora_hparams.lora_pro_eps,
        },
    )


def _build_precond_lora_optimizer(training_args, model, psilora_hparams):
    if is_sgd_optimizer(training_args.optim):
        return (
            SGDWithPreconditionedLora,
            {
                "params": model.parameters(),
                "model_context": model,
                "lr": training_args.learning_rate,
                "prox_reg": psilora_hparams.update_prox_reg,
                "momentum": training_args.momentum,
                "max_grad_norm": training_args.max_grad_norm,
            },
        )

    return (
        AdamWWithPreconditionedLora,
        {
            "params": model.parameters(),
            "model_context": model,
            "lr": training_args.learning_rate,
            "prox_reg": psilora_hparams.update_prox_reg,
            "betas": (training_args.adam_beta1, training_args.adam_beta2),
            "eps": training_args.adam_epsilon,
            "weight_decay": training_args.weight_decay,
            "max_grad_norm": training_args.max_grad_norm,
            "correct_bias": False,
        },
    )


def _build_psilora_optimizer(training_args, model, psilora_variant: str | None, psilora_hparams):
    if psilora_variant is None:
        raise ValueError("PSI-LoRA optimizer path requires a resolved PSI-LoRA adapter optimizer variant.")
    if (
        psilora_hparams.clip_norm_mode != "fp32"
        and psilora_variant not in {"psilora", "scaled_psilora"}
    ):
        raise ValueError(
            f"`psilora_clip_norm_mode={psilora_hparams.clip_norm_mode!r}` currently requires "
            "`adapter_optimizer='psilora'` or `'scaled_psilora'`."
        )

    optimizer_cls = {
        "psilora": PSILoraOptimizer,
        "psilora_async": PSILoraAsyncOptimizer,
        "psilora_proj": PSILoraOptimizerProj,
        "psilora_fista": PSILoraOptimizerFISTA,
        "scaled_psilora": ScaledPSILoraOptimizer,
        "scaled_psilora_async": ScaledPSILoraAsyncOptimizer,
        "f3_psilora": F3PSILoraOptimizer,
    }[psilora_variant]

    if psilora_variant == "f3_psilora":
        _validate_f3_psilora_factory_args(training_args, psilora_hparams)
        return (
            optimizer_cls,
            {
                "params": model.parameters(),
                "model_context": model,
                "lr": training_args.learning_rate,
                "prox_reg": psilora_hparams.prox_reg,
                "update_prox_reg": psilora_hparams.update_prox_reg,
                "momentum_prox_reg": psilora_hparams.momentum_prox_reg,
                "min_momentum_prox_reg": psilora_hparams.min_momentum_prox_reg,
                "min_update_prox_reg": psilora_hparams.min_update_prox_reg,
                "betas": (psilora_hparams.beta1, psilora_hparams.beta2),
                "damping": psilora_hparams.damping,
                "max_grad_norm": training_args.max_grad_norm,
                "scale_prox_reg_with_lr": psilora_hparams.scale_prox_reg_with_lr,
                "loss_reduction": "mean",
                "adam_args_for_other_parameters": {
                    "lr": training_args.learning_rate_for_non_lora,
                    "weight_decay": training_args.weight_decay,
                },
                "no_lora_autograd_grads": bool(
                    getattr(training_args, "psilora_async_no_lora_autograd_grads", True)
                ),
            },
        )

    optimizer_kwargs = {
        "params": model.parameters(),
        "model_context": model,
        "lr": training_args.learning_rate,
        "lookahead_iters": psilora_hparams.lookahead_iters,
        "prox_reg": psilora_hparams.update_prox_reg,
        "prox_reg_momentum": psilora_hparams.momentum_prox_reg,
        "min_momentum_prox_reg": psilora_hparams.min_momentum_prox_reg,
        "momentum": training_args.momentum,
        "max_grad_norm": training_args.max_grad_norm,
        "momentum_rank_multiplier": psilora_hparams.momentum_rank_multiplier,
        "scale_prox_reg_with_lr": psilora_hparams.scale_prox_reg_with_lr,
    }

    if psilora_variant in {"psilora", "scaled_psilora"}:
        optimizer_kwargs["clip_norm_mode"] = psilora_hparams.clip_norm_mode

    if psilora_variant in {"psilora", "psilora_async"}:
        optimizer_kwargs["sgd_args_for_other_parameters"] = {
            "lr": training_args.learning_rate_for_non_lora,
            "momentum": training_args.momentum,
        }
    if psilora_variant in {"psilora_async", "scaled_psilora_async"}:
        optimizer_kwargs["no_lora_autograd_grads"] = bool(
            getattr(training_args, "psilora_async_no_lora_autograd_grads", True)
        )

    if psilora_variant in {"scaled_psilora", "scaled_psilora_async"}:
        optimizer_kwargs.pop("momentum")
        optimizer_kwargs.pop("prox_reg_momentum")
        optimizer_kwargs.update(
            {
                "damping": psilora_hparams.damping,
                "prox_reg": psilora_hparams.prox_reg,
                "update_prox_reg": psilora_hparams.update_prox_reg,
                "momentum_prox_reg": psilora_hparams.momentum_prox_reg,
                "metric_prox_reg": psilora_hparams.metric_prox_reg,
                "min_metric_prox_reg": psilora_hparams.min_metric_prox_reg,
                "min_momentum_prox_reg": psilora_hparams.min_momentum_prox_reg,
                "min_update_prox_reg": psilora_hparams.min_update_prox_reg,
                "betas": (psilora_hparams.beta1, psilora_hparams.beta2),
                "metric_type": psilora_hparams.metric_type,
                "lowrank_diag_scale": psilora_hparams.lowrank_diag_scale,
                "lowrank_power_mode": psilora_hparams.lowrank_power_mode,
                "kfac_metric": psilora_hparams.kfac_metric,
                "metric_power": psilora_hparams.metric_power,
                "metric_rank_multiplier": psilora_hparams.metric_rank_multiplier,
                "scaled_momentum_mode": psilora_hparams.scaled_momentum_mode,
                "precondition_frequency": psilora_hparams.precondition_frequency,
                "start_preconditioning_step": psilora_hparams.start_preconditioning_step,
                "metric_comm_mode": psilora_hparams.metric_comm_mode,
                "loss_reduction": "mean",
                "adam_args_for_other_parameters": {
                    "lr": training_args.learning_rate_for_non_lora,
                    "weight_decay": training_args.weight_decay,
                },
                "quartic_kernel": "none",
            }
        )
        if psilora_variant == "scaled_psilora":
            optimizer_kwargs["compile_projection"] = psilora_hparams.compile_projection
            optimizer_kwargs["no_lora_autograd_grads"] = bool(
                getattr(training_args, "psilora_no_lora_autograd_grads", False)
            )
    return optimizer_cls, optimizer_kwargs


def _validate_f3_psilora_factory_args(training_args, psilora_hparams) -> None:
    if psilora_hparams.lookahead_iters not in {0, 1}:
        raise ValueError(
            "`f3_psilora` hardcodes `psilora_iters=0`; remove `--psilora_lookahead_iters` or set it to 0."
        )
    if psilora_hparams.metric_type != "diagonal":
        raise ValueError("`f3_psilora` hardcodes a diagonal Fisher metric.")
    if psilora_hparams.scaled_momentum_mode != "normal":
        raise ValueError("`f3_psilora` hardcodes normal momentum.")
    if psilora_hparams.metric_power != 0.5:
        raise ValueError("`f3_psilora` hardcodes the square-root Fisher path.")
    if psilora_hparams.precondition_frequency != 1:
        raise ValueError("`f3_psilora` does not use preconditioner cadence arguments.")
    if psilora_hparams.start_preconditioning_step != -1:
        raise ValueError("`f3_psilora` does not use preconditioner cadence arguments.")
    if psilora_hparams.metric_comm_mode != "auto":
        raise ValueError("`f3_psilora` does not use metric communication mode arguments.")
    if float(getattr(training_args, "psilora_rank_multiplier", 1.0)) != 1.0:
        raise ValueError("`f3_psilora` does not use rank multiplier arguments.")
    if getattr(training_args, "psilora_momentum_rank_multiplier", None) is not None:
        raise ValueError("`f3_psilora` does not use rank multiplier arguments.")
    if getattr(training_args, "psilora_metric_rank_multiplier", None) is not None:
        raise ValueError("`f3_psilora` does not use rank multiplier arguments.")
