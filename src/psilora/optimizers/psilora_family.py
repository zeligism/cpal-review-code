import torch
import torch.nn as nn

from ..utils import _solve, low_rank_sum
from .base import CLIP_NORM_MODES, PSILoraOptimizerBase
from .common import (
    copy_update_and_maybe_shrink_,
    resolve_prox_reg,
    resolve_rank_budget,
)


# ================================================================
# ====================== PSI-LoRA Optimizers ======================
# ================================================================


class PSILoraOptimizer(PSILoraOptimizerBase):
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
        clip_norm_mode: str = "fp32",
        sgd_args_for_other_parameters: dict | None = None,
        quartic_kernel: str = "none",  # "none", "scalar_quartic", "gram_quartic"
    ) -> None:
        resolved_prox_reg = resolve_prox_reg(
            prox_reg=prox_reg,
            default=1e-2,
            owner=self.__class__.__name__,
        )
        resolved_prox_reg_momentum = (
            resolved_prox_reg
            if prox_reg_momentum is None
            else float(prox_reg_momentum)
        )
        assert lr > 0.0
        assert lookahead_iters >= 0
        assert resolved_prox_reg >= 0.0
        assert resolved_prox_reg_momentum >= 0.0
        assert min_momentum_prox_reg >= 0.0
        if clip_norm_mode not in CLIP_NORM_MODES:
            raise ValueError(f"`clip_norm_mode` must be one of {CLIP_NORM_MODES}.")

        resolved_momentum_rank_multiplier = (
            rank_multiplier
            if momentum_rank_multiplier is None
            else momentum_rank_multiplier
        )
        defaults = dict(
            lr=lr,
            base_lr=lr,
            lookahead_iters=lookahead_iters,
            prox_reg=resolved_prox_reg,
            prox_reg_momentum=resolved_prox_reg_momentum,
            min_momentum_prox_reg=float(min_momentum_prox_reg),
            momentum=momentum,
            dampening=dampening,
            use_momentum_residual=use_momentum_residual,
            rank_multiplier=rank_multiplier,
            momentum_rank_multiplier=resolved_momentum_rank_multiplier,
            scale_prox_reg_with_lr=scale_prox_reg_with_lr,
            start_turn=start_turn,
            max_grad_norm=max_grad_norm,
            clip_norm_mode=clip_norm_mode,
            quartic_kernel=quartic_kernel,
            factor_accumulation=True,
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
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]

        if "momentum_factor" in pstate_in and "momentum_factor" in pstate_out:
            return

        # Initialize low-rank buffer of full momentum (i.e., momentum of grad_weight)
        momentum_buffer_rank = resolve_rank_budget(
            base_rank=weight_in.shape[0],
            rank_multiplier=self.defaults["momentum_rank_multiplier"],
        )
        pstate_in["momentum_factor"] = torch.randn(momentum_buffer_rank, weight_in.shape[1]).to(weight_in)
        pstate_out["momentum_factor"] = torch.zeros(weight_out.shape[0], momentum_buffer_rank).to(weight_out)

        if self.defaults["use_momentum_residual"]:
            res_rank = weight_out.shape[0]
            pstate_in["momentum_residual_factor"] = torch.randn(res_rank, weight_in.shape[1]).to(weight_in)
            pstate_out["momentum_residual_factor"] = torch.zeros(weight_out.shape[0], res_rank).to(weight_out)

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
        max_grad_norm = group["max_grad_norm"]
        clip_coef = 1.0

        # Gradient clipping
        if max_grad_norm > 0.0:
            clip_coef = self.clip_grads_(max_grad_norm)

        # PSI-LoRA + momentum step
        for record in self._iter_layer_factor_records(lr_step=lr):
            weight_in = record["weight_in"]
            weight_out = record["weight_out"]
            input, grad_output = record["factors"].tensors(
                target_device=weight_in.device,
                target_dtype=weight_in.dtype,
            )
            if input is None or grad_output is None:
                continue
            self._init_buffers(weight_in, weight_out)

            # Combined subspace-iteration update is the only supported path.
            self.subspace_iteration_step(
                weight_in, weight_out, input, grad_output, lr, momentum=momentum, dampening=dampening, grad_scale=clip_coef
            )

            # Update momentum
            self.update_lowrank_momentum(
                weight_in, weight_out, input, grad_output, lr, momentum=momentum, dampening=dampening, grad_scale=clip_coef
            )

        # SGD + momentum step for other parameters
        for name, param in self.other_parameters.items():
            self.sgd_step_(param, **self.sgd_args_for_other_parameters)

        return loss

    def subspace_iteration_step(self, weight_in, weight_out, input, grad_output, lr, momentum=0.0, dampening=0.0, grad_scale=1.0):
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]
        buf_factor_in = pstate_in["momentum_factor"]
        buf_factor_out = pstate_out["momentum_factor"]
        prox_reg = (
            lr * self.defaults["prox_reg"]
            if self.defaults["scale_prox_reg_with_lr"]
            else self.defaults["prox_reg"]
        )

        weight_in_t, weight_out_t = low_rank_sum(
            factors=(
                (weight_in, weight_out),  # weight = weight_out @ weight_in
                (input, grad_output.T),  # grad_weight = grad_output^T @ input
                (buf_factor_in, buf_factor_out),  # buf = buf_factor_in @ buf_factor_out
            ),
            coefficients=(1.0, -lr * (1 - dampening) * grad_scale, -lr * momentum),
            num_iters=self.defaults["lookahead_iters"],
            prox_reg=prox_reg,
        )

        copy_update_and_maybe_shrink_(
            weight_in, weight_out, weight_in_t, weight_out_t, self.defaults["quartic_kernel"]
        )

    def update_lowrank_momentum(self, weight_in, weight_out, input, grad_output, lr, momentum, dampening=0.0, grad_scale=1.0):
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]
        buf_factor_in = pstate_in["momentum_factor"]
        buf_factor_out = pstate_out["momentum_factor"]

        if not self.defaults["use_momentum_residual"]:
            # low_rank_momentum <- alpha * low_rank_momentum + grad_weight
            prox_reg_momentum = (
                lr * self.defaults["prox_reg_momentum"]
                if self.defaults["scale_prox_reg_with_lr"]
                else self.defaults["prox_reg_momentum"]
            )
            prox_reg_momentum = max(
                prox_reg_momentum,
                self.defaults["min_momentum_prox_reg"],
            )
            buf_factor_in_next, buf_factor_out_next = low_rank_sum(
                factors=[
                    (buf_factor_in, buf_factor_out),
                    (input, grad_output.T),
                ],
                coefficients=[momentum, (1.0 - dampening) * grad_scale],
                num_iters=self.defaults["lookahead_iters"],
                prox_reg=prox_reg_momentum,
            )
            buf_factor_in.copy_(buf_factor_in_next)
            buf_factor_out.copy_(buf_factor_out_next)

        else:
            res_factor_in = pstate_in["momentum_residual_factor"]
            res_factor_out = pstate_out["momentum_residual_factor"]
            prox_reg_momentum = (
                lr * self.defaults["prox_reg_momentum"]
                if self.defaults["scale_prox_reg_with_lr"]
                else self.defaults["prox_reg_momentum"]
            )
            prox_reg_momentum = max(
                prox_reg_momentum,
                self.defaults["min_momentum_prox_reg"],
            )
            # low_rank_momentum <- alpha * low_rank_momentum + grad_weight + residual
            buf_factor_in_next, buf_factor_out_next = low_rank_sum(
                factors=[
                    (buf_factor_in, buf_factor_out),
                    (input, grad_output.T),
                    (res_factor_in, res_factor_out)
                ],
                coefficients=[momentum, (1.0 - dampening) * grad_scale, 1.0],
                num_iters=self.defaults["lookahead_iters"],
                prox_reg=prox_reg_momentum,
            )
            # residual <- residual + alpha * low_rank_momentum + grad_weight - low_rank_momentum_next
            res_factor_in_next, res_factor_out_next = low_rank_sum(
                factors=[
                    (res_factor_in, res_factor_out),
                    (buf_factor_in, buf_factor_out),
                    (input, grad_output.T),
                    (buf_factor_in_next, buf_factor_out_next),
                ],
                coefficients=(1.0, momentum, grad_scale, -1.0),
                num_iters=self.defaults["lookahead_iters"],
                prox_reg=prox_reg_momentum,
            )
            buf_factor_in.copy_(buf_factor_in_next)
            buf_factor_out.copy_(buf_factor_out_next)
            res_factor_in.copy_(res_factor_in_next)
            res_factor_out.copy_(res_factor_out_next)


class PSILoraOptimizerProj(PSILoraOptimizerBase):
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
        momentum_rank_multiplier: float | None = None,
        scale_prox_reg_with_lr: bool = True,
        start_turn: str = "in",
        max_grad_norm: float = 0.0,
        sgd_args_for_other_parameters: dict | None = None,
        rank_multiplier: float = 1.0,
    ) -> None:
        resolved_prox_reg = resolve_prox_reg(
            prox_reg=prox_reg,
            default=1e-2,
            owner=self.__class__.__name__,
        )
        resolved_prox_reg_momentum = (
            resolved_prox_reg
            if prox_reg_momentum is None
            else float(prox_reg_momentum)
        )
        assert lr > 0.0
        assert lookahead_iters >= 0
        assert resolved_prox_reg >= 0.0
        assert resolved_prox_reg_momentum >= 0.0
        assert min_momentum_prox_reg >= 0.0
        del momentum_rank_multiplier, rank_multiplier
        defaults = dict(
            lr=lr,
            lookahead_iters=lookahead_iters,
            prox_reg=resolved_prox_reg,
            prox_reg_momentum=resolved_prox_reg_momentum,
            min_momentum_prox_reg=float(min_momentum_prox_reg),
            momentum=momentum,
            dampening=dampening,
            scale_prox_reg_with_lr=scale_prox_reg_with_lr,
            start_turn=start_turn,
            max_grad_norm=max_grad_norm,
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
        return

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
        max_grad_norm = group["max_grad_norm"]
        clip_coef = 1.0

        # Gradient clipping
        if max_grad_norm > 0.0:
            clip_coef = self.clip_grads_(max_grad_norm)

        # PSI-LoRA + momentum step
        for record in self._iter_layer_records(lr_step=lr):
            weight_in = record["weight_in"]
            weight_out = record["weight_out"]
            input = record["input"].to(device=weight_in.device, dtype=weight_in.dtype)
            grad_output = record["grad_output"].to(device=weight_in.device, dtype=weight_in.dtype)

            # Preconditioned low-rank gradient descent
            weight_in_t, weight_out_t = low_rank_sum(
                factors=(
                    (weight_in, weight_out),  # weight = weight_out @ weight_in
                    (input, grad_output.T),  # grad_weight = grad_output^T @ input
                ),
                coefficients=(1.0, -lr * (1 - dampening) * clip_coef),
                num_iters=self.defaults["lookahead_iters"],
                prox_reg=(
                    lr * self.defaults["prox_reg"]
                    if self.defaults["scale_prox_reg_with_lr"]
                    else self.defaults["prox_reg"]
                ),
            )
            weight_in.copy_(weight_in_t)
            weight_out.copy_(weight_out_t)

            self.proj_momentum_and_apply(
                weight_in, weight_out, input, grad_output, lr, momentum, dampening=dampening, grad_scale=clip_coef
            )

        # SGD + momentum step for other parameters
        for name, param in self.other_parameters.items():
            self.sgd_step_(param, **self.sgd_args_for_other_parameters)

        return loss

    def proj_momentum_and_apply(self, weight_in, weight_out, input, grad_output, lr, momentum, dampening=0.0, grad_scale=1.0):
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]

        # Compute preconditioned gradients
        prox_reg = (
            lr * self.defaults["prox_reg"]
            if self.defaults["scale_prox_reg_with_lr"]
            else self.defaults["prox_reg"]
        )
        eye = torch.eye(weight_in.shape[0]).mul(prox_reg).to(weight_in)
        precond_in = _solve(weight_out.T @ weight_out + eye, weight_out.T)
        precond_out = _solve(weight_in @ weight_in.T + eye, weight_in).T
        grad_weight_in = (precond_in @ grad_output.T) @ input
        grad_weight_out = grad_output.T @ (input @ precond_out)
        if grad_scale != 1.0:
            grad_weight_in = grad_weight_in.mul(grad_scale)
            grad_weight_out = grad_weight_out.mul(grad_scale)

        if "prev" not in pstate_in and "prev" not in pstate_out:
            pstate_in["momentum_buffer"] = grad_weight_in.clone().detach()
            pstate_out["momentum_buffer"] = grad_weight_out.clone().detach()
            pstate_in["prev"] = weight_in.clone().detach()
            pstate_out["prev"] = weight_out.clone().detach()
            return

        # Project momentum
        buf_in, buf_out = pstate_in["momentum_buffer"], pstate_out["momentum_buffer"]
        prev_in, prev_out = pstate_in["prev"], pstate_out["prev"]
        proj_buf_in = (precond_in @ prev_out) @ buf_in
        proj_buf_out = buf_out @ (prev_in @ precond_out)
        buf_in.copy_(
            proj_buf_in.mul(momentum).add_(grad_weight_in, alpha=1.0 - dampening)
        )
        buf_out.copy_(
            proj_buf_out.mul(momentum).add_(grad_weight_out, alpha=1.0 - dampening)
        )
        pstate_in["prev"] = weight_in.clone().detach()
        pstate_out["prev"] = weight_out.clone().detach()

        # Apply
        weight_in.sub_(proj_buf_in, alpha=lr * momentum)
        weight_out.sub_(proj_buf_out, alpha=lr * momentum)
