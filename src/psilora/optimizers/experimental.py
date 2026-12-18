import torch
import torch.nn as nn
import warnings

from ..utils import low_rank_sum
from .base import PSILoraOptimizerBase
from .common import (
    PSILORA_MODULE_KEY,
    logger,
    resolve_prox_reg,
)


# ============================================================================
# ====================== Experimental PSI-LoRA Optimizers ======================
# ============================================================================


class PSILoraOptimizerFISTA(PSILoraOptimizerBase):
    def __init__(
        self,
        params,
        *,
        model_context: nn.Module,
        lr: float = 0.001,
        lookahead_iters: int = 1,
        prox_reg: float | None = None,
        prox_reg_momentum: float | None = None,
        min_momentum_prox_reg: float = 0.0,
        momentum: float = 0.0,
        dampening: float = 0.0,
        use_momentum_residual: bool = False,
        momentum_rank_multiplier: float | None = None,
        rank_multiplier: float = 1.0,
        scale_prox_reg_with_lr: bool = True,
        start_turn: str = "in",
        max_grad_norm: float = 0.0,
        sgd_args_for_other_parameters: dict | None = None,
        quartic_kernel: str = "scalar",
    ) -> None:
        resolved_prox_reg = resolve_prox_reg(
            prox_reg=prox_reg,
            default=1e-2,
            owner=self.__class__.__name__,
        )
        assert lr > 0.0
        assert lookahead_iters >= 0
        assert resolved_prox_reg >= 0.0

        del prox_reg_momentum, min_momentum_prox_reg, use_momentum_residual, momentum_rank_multiplier, rank_multiplier
        defaults = dict(
            lr=lr,
            lookahead_iters=lookahead_iters,
            prox_reg=resolved_prox_reg,
            momentum=momentum,
            scale_prox_reg_with_lr=scale_prox_reg_with_lr,
            start_turn=start_turn,
            max_grad_norm=max_grad_norm,
            quartic_kernel=quartic_kernel,
        )
        super().__init__(params, defaults, model_context=model_context)
        if sgd_args_for_other_parameters is None:
            sgd_args_for_other_parameters = {}
        else:
            sgd_args_for_other_parameters = dict(sgd_args_for_other_parameters)
        sgd_args_for_other_parameters.setdefault("lr", lr)
        sgd_args_for_other_parameters.setdefault("momentum", momentum)
        sgd_args_for_other_parameters.setdefault("dampening", dampening)
        sgd_args_for_other_parameters.setdefault("weight_decay", 0.0)
        self.sgd_args_for_other_parameters = sgd_args_for_other_parameters

    def _init_buffers(self, weight_in, weight_out):
        pass

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        group = self.param_groups[0]
        lr = group["lr"]
        momentum = group["momentum"]
        max_grad_norm = group["max_grad_norm"]
        clip_coef = 1.0

        # Gradient clipping
        if max_grad_norm > 0.0:
            clip_coef = self.clip_grads_(max_grad_norm)

        # PSI-LoRA + momentum step
        for name, module in self.lora_modules.items():
            key = getattr(module, PSILORA_MODULE_KEY, name)
            input = self.inputs.pop(key, None)
            grad_output = self.grad_outputs.pop(key, None)
            self.is_stale_grad_outputs[key] = True

            weight_in, weight_out = self.get_lora_weights(module)

            if input is None or grad_output is None:
                self._record_fallback_step()
                logger.warning(f"Fallback SGD step on {name} since one of inputs or gradients are missing!")
                self.sgd_step_(weight_in, lr)
                self.sgd_step_(weight_out, lr)
                continue
            
            input = input.to(device=weight_in.device, dtype=weight_in.dtype)
            grad_output = grad_output.to(device=weight_in.device, dtype=weight_in.dtype)

            # Step
            self.subspace_iteration_step(
                weight_in, weight_out, input, grad_output, lr, momentum=momentum, grad_scale=clip_coef,
            )

        # SGD + momentum step for other parameters
        for name, param in self.other_parameters.items():
            self.sgd_step_(param, **self.sgd_args_for_other_parameters)

        return loss
    def subspace_iteration_step(self, weight_in, weight_out, input, grad_output, lr, momentum=0.0, grad_scale=1.0):
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]

        lorsum_args = {
            "num_iters": self.defaults["lookahead_iters"],
            "prox_reg": (
                lr * self.defaults["prox_reg"]
                if self.defaults["scale_prox_reg_with_lr"]
                else self.defaults["prox_reg"]
            ),
        }

        if "prev" not in pstate_in and "prev" not in pstate_out:
            pstate_in["prev"] = weight_in.clone().detach()
            pstate_out["prev"] = weight_out.clone().detach()

        weight_in_proj, weight_out_proj = low_rank_sum(
            factors=(
                (weight_in, weight_out),  # weight = weight_out @ weight_in
                (input, grad_output.T),  # grad_weight = grad_output^T @ input
            ),
            coefficients=(1.0, -lr * grad_scale),
            **lorsum_args
        )
        # copy_update_and_maybe_shrink_(
        #     weight_in, weight_out, weight_in_proj, weight_out_proj, self.defaults["quartic_kernel"]
        # )
        # weight_in_proj, weight_out_proj = weight_in, weight_out
        weight_in_heavyball, weight_out_heavyball = low_rank_sum(
            factors=(
                (weight_in_proj, weight_out_proj),
                (pstate_in["prev"], pstate_out["prev"]),
            ),
            coefficients=(1.0 + momentum, -momentum),
            **lorsum_args
        )

        pstate_in["prev"] = weight_in_proj.clone().detach()
        pstate_out["prev"] = weight_out_proj.clone().detach()
        weight_in.copy_(weight_in_heavyball)
        weight_out.copy_(weight_out_heavyball)


class PSILoraOptimizerVR(PSILoraOptimizerBase):
    def __init__(
        self,
        params,
        *,
        model_context: nn.Module,
        lr: float = 0.001,
        lookahead_iters: int = 1,
        prox_reg: float | None = None,
        prox_reg_momentum: float | None = None,
        momentum: float = 0.0,
        dampening: float = 0.0,
        use_momentum_residual: bool = False,
        momentum_rank_multiplier: float | None = None,
        rank_multiplier: float = 1.0,
        scale_prox_reg_with_lr: bool = True,
        start_turn: str = "in",
        max_grad_norm: float = 0.0,
        sgd_args_for_other_parameters: dict | None = None,
        which_vr: str = "mars",  # "storm" or "mars"
        correction_strength: float = 0.5,
    ) -> None:
        warnings.warn(
            "PSILoraOptimizerVR is experimental and deprecated. It may be removed in a future release.",
            category=DeprecationWarning,
            stacklevel=2,
        )
        resolved_prox_reg = resolve_prox_reg(
            prox_reg=prox_reg,
            default=1e-2,
            owner=self.__class__.__name__,
        )
        assert lr > 0.0
        assert lookahead_iters >= 0
        assert resolved_prox_reg >= 0.0
        resolved_momentum_rank_multiplier = (
            rank_multiplier
            if momentum_rank_multiplier is None
            else momentum_rank_multiplier
        )
        assert (
            resolved_momentum_rank_multiplier == 1.0
        ), "PSILoraOptimizerVR only supports momentum_rank_multiplier=1.0 for now."
        del use_momentum_residual

        defaults = dict(
            lr=lr,
            lookahead_iters=lookahead_iters,
            prox_reg=resolved_prox_reg,
            momentum=momentum,
            scale_prox_reg_with_lr=scale_prox_reg_with_lr,
            start_turn=start_turn,
            max_grad_norm=max_grad_norm,
            which_vr=which_vr,
            correction_strength=correction_strength,
        )
        super().__init__(params, defaults, model_context=model_context)
        if sgd_args_for_other_parameters is None:
            sgd_args_for_other_parameters = {}
        else:
            sgd_args_for_other_parameters = dict(sgd_args_for_other_parameters)
        sgd_args_for_other_parameters.setdefault("lr", lr)
        sgd_args_for_other_parameters.setdefault("momentum", momentum)
        sgd_args_for_other_parameters.setdefault("dampening", dampening)
        sgd_args_for_other_parameters.setdefault("weight_decay", 0.0)
        self.sgd_args_for_other_parameters = sgd_args_for_other_parameters

    def _init_buffers(self, weight_in, weight_out):
        pass

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, "PSILoraOptimizerVR requires a closure."
        closure = torch.enable_grad()(closure)

        group = self.param_groups[0]
        lr = group["lr"]
        momentum = group["momentum"]
        corr_strength = group["correction_strength"]
        max_grad_norm = group["max_grad_norm"]
        lorsum_args = {
            "num_iters": self.defaults["lookahead_iters"],
            "prox_reg": (
                lr * self.defaults["prox_reg"]
                if self.defaults["scale_prox_reg_with_lr"]
                else self.defaults["prox_reg"]
            ),
        }

        # Evaluate grad at current params
        loss = closure()
        clip_coef_current = 1.0
        if max_grad_norm > 0.0:
            clip_coef_current = self.clip_grads_(max_grad_norm)

        # Save grad and param, set to prev param
        for name, param in self.other_parameters.items():
            pstate = self.state[param]
            if param.grad is None:
                continue
            if "prev" not in pstate:
                pstate["prev"] = param.clone()
                pstate["momentum_buffer"] = torch.zeros_like(param).to(param)
            pstate["_cached_grad"] = param.grad.clone()
            prev_param = pstate["prev"].clone()
            pstate["prev"] = param.clone()
            param.copy_(prev_param)

        # For LoRA modules
        for name, module in self.lora_modules.items():
            key = getattr(module, PSILORA_MODULE_KEY, name)
            input = self.inputs.pop(key, None)
            grad_output = self.grad_outputs.pop(key, None)
            self.is_stale_grad_outputs[key] = True
            weight_in, weight_out = self.get_lora_weights(module)
            pstate_in, pstate_out = self.state[weight_in], self.state[weight_out]
            if input is None or grad_output is None:
                continue
            input = input.to(device=weight_in.device, dtype=weight_in.dtype)
            grad_output = grad_output.to(device=weight_in.device, dtype=weight_in.dtype)
            if "prev" not in pstate_in:
                pstate_in["prev"], pstate_out["prev"] = weight_in.clone(), weight_out.clone()
                pstate_in["momentum_buffer"] = torch.randn_like(weight_in)
                pstate_out["momentum_buffer"] = torch.zeros_like(weight_out)
            pstate_in["_cached_grad"] = (input, grad_output, clip_coef_current)
            prev_in, prev_out = pstate_in["prev"].clone(), pstate_out["prev"].clone()
            pstate_in["prev"], pstate_out["prev"] = weight_in.clone(), weight_out.clone()
            weight_in.copy_(prev_in), weight_out.copy_(prev_out)

        # Evaluate grad at previous params
        closure()
        clip_coef_prev = 1.0
        if max_grad_norm > 0.0:
            clip_coef_prev = self.clip_grads_(max_grad_norm)

        # VR update
        for name, param in self.other_parameters.items():
            pstate = self.state[param]
            prev_grad = pstate.pop("_cached_grad")
            buf: torch.Tensor = pstate["momentum_buffer"]

            if group["which_vr"] == "storm":
                damp = 1 - momentum
                buf.mul_(damp).add_(param.grad).sub_(prev_grad, alpha=damp)
                param.sub_(buf, alpha=lr)

            elif group["which_vr"] == "mars":
                buf.mul_(momentum).add_(
                    param.grad, alpha=1.0 - momentum + corr_strength * momentum
                ).sub_(
                    prev_grad, alpha=corr_strength * momentum
                )
                param.sub_(buf, alpha=lr)

            else:
                raise ValueError(f"Unknown variance reduction type: {group['which_vr']}")

        for name, module in self.lora_modules.items():
            key = getattr(module, PSILORA_MODULE_KEY, name)
            prev_input = self.inputs.pop(key, None)
            prev_grad_output = self.grad_outputs.pop(key, None)
            self.is_stale_grad_outputs[key] = True
            weight_in, weight_out = self.get_lora_weights(module)
            pstate_in, pstate_out = self.state[weight_in], self.state[weight_out]
            (input, grad_output, clip_coef_current) = pstate_in.pop("_cached_grad")
            if prev_input is None or prev_grad_output is None:
                logger.warning(f"Missing VR factors for {name}; skipping this module")
                continue
            prev_input = prev_input.to(device=weight_in.device, dtype=weight_in.dtype)
            prev_grad_output = prev_grad_output.to(device=weight_in.device, dtype=weight_in.dtype)
            if clip_coef_current != 1.0:
                input = input.mul(clip_coef_current)
            if clip_coef_prev != 1.0:
                prev_input = prev_input.mul(clip_coef_prev)

            if group["which_vr"] == "storm":
                damp = momentum
                weight_in_next, weight_out_next = low_rank_sum(
                    factors=(
                        (pstate_in["prev"], pstate_out["prev"]),
                        (input, grad_output.T),
                        (prev_input, prev_grad_output.T),
                        (pstate_in["momentum_buffer"], pstate_out["momentum_buffer"]),
                    ),
                    coefficients=(1.0, -lr, lr * damp, -lr * damp),
                    **lorsum_args
                )
                weight_in.copy_(weight_in_next)
                weight_out.copy_(weight_out_next)

                buf_in_next, buf_out_next = low_rank_sum(
                    factors=(
                        (pstate_in["momentum_buffer"], pstate_out["momentum_buffer"]),
                        (input, grad_output.T),
                        (prev_input, prev_grad_output.T),
                    ),
                    coefficients=(damp, 1.0, -damp),
                    **lorsum_args
                )
                pstate_in["momentum_buffer"].copy_(buf_in_next)
                pstate_out["momentum_buffer"].copy_(buf_out_next)

            elif group["which_vr"] == "mars":
                # see below for derivation
                a = momentum
                s = corr_strength
                weight_in_next, weight_out_next = low_rank_sum(
                    factors=(
                        (pstate_in["prev"], pstate_out["prev"]),
                        (pstate_in["momentum_buffer"], pstate_out["momentum_buffer"]),
                        (input, grad_output.T),
                        (prev_input, prev_grad_output.T),
                    ),
                    coefficients=(
                        1.0,
                        -lr * a,
                        -lr * (1.0 - a + s * a),
                        lr * s * a,
                    ),
                    **lorsum_args
                )
                weight_in.copy_(weight_in_next)
                weight_out.copy_(weight_out_next)

                # c <- g + s * a / (1 - a) * (g - g_prev)
                # m <- a * m + (1 - a) * c
                # m <- a * m + (1 - a + s * a) * g - s * a * g_prev
                buf_in_next, buf_out_next = low_rank_sum(
                    factors=(
                        (pstate_in["momentum_buffer"], pstate_out["momentum_buffer"]),
                        (input, grad_output.T),
                        (prev_input, prev_grad_output.T),
                    ),
                    coefficients=(
                        a,
                        1.0 - a + s * a,
                        -s * a
                    ),
                    **lorsum_args
                )
                pstate_in["momentum_buffer"].copy_(buf_in_next)
                pstate_out["momentum_buffer"].copy_(buf_out_next)

            else:
                raise ValueError(f"Unknown variance reduction type: {group['which_vr']}")

        return loss
