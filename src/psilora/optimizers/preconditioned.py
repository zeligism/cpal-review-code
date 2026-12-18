import torch
import torch.nn as nn

from ..utils import precond_lora_grad_
from .base import PSILoraOptimizerBase
from .common import PSILORA_MODULE_KEY, resolve_prox_reg


# ================================================================
# ================ Preconditioned LoRA Optimizers ================
# ================================================================


class _RPLoRAMetricsMixin:
    def _uses_lora_factor_hooks(self) -> bool:
        return False

    def _reset_preconditioner_metrics(self) -> None:
        self._precondition_attempt_count = 0
        self._precondition_fallback_count = 0

    def _precondition_lora_grad_(self, weight_in, weight_out, *, prox_reg: float) -> None:
        attempts, failures = precond_lora_grad_(weight_in, weight_out, prox_reg=prox_reg)
        self._precondition_attempt_count += attempts
        self._precondition_fallback_count += failures

    def get_preconditioner_metrics(self) -> dict[str, float | int]:
        attempts = self._precondition_attempt_count
        failures = self._precondition_fallback_count
        return {
            "rplora_precondition_attempts": attempts,
            "rplora_euclidean_fallbacks": failures,
            "rplora_euclidean_fallback_rate": failures / attempts if attempts else 0.0,
        }


class SGDWithPreconditionedLora(_RPLoRAMetricsMixin, PSILoraOptimizerBase):
    def __init__(
        self,
        params,
        *,
        model_context: nn.Module,
        lr: float = 0.001,
        prox_reg: float | None = None,
        momentum: float = 0.0,
        dampening: float = 0.0,
        weight_decay: float = 0.0,
        max_grad_norm: float = 0.0,
    ) -> None:
        resolved_prox_reg = resolve_prox_reg(
            prox_reg=prox_reg,
            default=1e-2,
            owner=self.__class__.__name__,
        )

        defaults = dict(
            lr=lr,
            prox_reg=resolved_prox_reg,
            momentum=momentum,
            dampening=dampening,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
        )
        super().__init__(params, defaults, model_context=model_context)
        self._reset_preconditioner_metrics()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        lr = group["lr"]
        momentum = group["momentum"]
        dampening = group["dampening"]
        weight_decay = group["weight_decay"]

        if group["max_grad_norm"] > 0.0:
            torch.nn.utils.clip_grad_norm_(
                (param for param_group in self.param_groups for param in param_group["params"]),
                group["max_grad_norm"],
            )

        # Riemannian-preconditioned LoRA step
        for name, module in self.lora_modules.items():
            # Clear gradients
            key = getattr(module, PSILORA_MODULE_KEY, name)
            self.inputs.pop(key, None)
            self.grad_outputs.pop(key, None)
            self.is_stale_grad_outputs[key] = True

            # Precondition then step
            weight_in, weight_out = self.get_lora_weights(module)
            self._precondition_lora_grad_(weight_in, weight_out, prox_reg=group["prox_reg"])
            self.sgd_step_(weight_in, lr, momentum=momentum, dampening=dampening, weight_decay=weight_decay)
            self.sgd_step_(weight_out, lr, momentum=momentum, dampening=dampening, weight_decay=weight_decay)

        # SGD + momentum step for other parameters
        for name, param in self.other_parameters.items():
            self.sgd_step_(param, lr, momentum=momentum, dampening=dampening, weight_decay=weight_decay)

        return loss


class AdamWWithPreconditionedLora(_RPLoRAMetricsMixin, PSILoraOptimizerBase):
    def __init__(
        self,
        params,
        *,
        model_context: nn.Module,
        lr: float = 0.001,
        prox_reg: float | None = None,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
        max_grad_norm: float = 0.0,
        correct_bias: bool = False,
    ) -> None:
        resolved_prox_reg = resolve_prox_reg(
            prox_reg=prox_reg,
            default=1e-2,
            owner=self.__class__.__name__,
        )

        defaults = dict(
            lr=lr,
            prox_reg=resolved_prox_reg,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
            correct_bias=correct_bias,
        )
        super().__init__(params, defaults, model_context=model_context)
        self._reset_preconditioner_metrics()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        lr = group["lr"]
        betas = group["betas"]
        eps = group["eps"]
        weight_decay = group["weight_decay"]

        if group["max_grad_norm"] > 0.0:
            torch.nn.utils.clip_grad_norm_(
                (param for param_group in self.param_groups for param in param_group["params"]),
                group["max_grad_norm"],
            )

        # Riemannian-preconditioned LoRA step
        for name, module in self.lora_modules.items():
            weight_in, weight_out = self.get_lora_weights(module)
            self._precondition_lora_grad_(weight_in, weight_out, prox_reg=group["prox_reg"])
            self.adam_step_(
                weight_in,
                lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                correct_bias=group["correct_bias"],
            )
            self.adam_step_(
                weight_out,
                lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                correct_bias=group["correct_bias"],
            )

        # AdamW step for other parameters
        for name, param in self.other_parameters.items():
            self.adam_step_(
                param,
                lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                correct_bias=group["correct_bias"],
            )

        return loss
