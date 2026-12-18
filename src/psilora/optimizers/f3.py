from dataclasses import dataclass
import time

import torch
import torch.distributed as dist
import torch.nn as nn

from .async_family import _AsyncLoRABase
from .base import PSILoraOptimizerBase
from .common import PSILORA_MODULE_KEY, logger, resolve_prox_reg


F3_DEFAULT_PROX_REG = 1e-2
F3_DEFAULT_DAMPING = 1e-5


@dataclass
class _F3Accumulator:
    grad_in: torch.Tensor
    grad_out: torch.Tensor
    momentum_grad_in: torch.Tensor
    momentum_grad_out: torch.Tensor
    metric_input_stat: torch.Tensor
    metric_output_stat: torch.Tensor
    batch_size: int = 0


class F3PSILoraOptimizer(_AsyncLoRABase, PSILoraOptimizerBase):
    """Fast Fractional Fisher-based PSI-LoRA.

    This optimizer follows the scaled PSI-LoRA lite regime while keeping only
    LoRA-shaped projected sufficient statistics plus diagonal Fisher statistics.
    """

    def __init__(
        self,
        params,
        *,
        model_context: nn.Module,
        lr: float = 0.001,
        prox_reg: float | None = None,
        update_prox_reg: float | None = None,
        momentum_prox_reg: float | None = None,
        min_momentum_prox_reg: float = 0.0,
        min_update_prox_reg: float = 1e-5,
        betas: tuple[float, float] = (0.9, 0.999),
        damping: float = F3_DEFAULT_DAMPING,
        max_grad_norm: float = 0.0,
        init_metric_scale: float = 1.0,
        loss_reduction: str = "mean",
        scale_prox_reg_with_lr: bool = True,
        adam_args_for_other_parameters: dict | None = None,
        beta2_warmup: bool = False,
        no_lora_autograd_grads: bool = False,
    ) -> None:
        resolved_prox_reg = resolve_prox_reg(
            prox_reg=prox_reg,
            default=F3_DEFAULT_PROX_REG,
            owner=self.__class__.__name__,
        )
        resolved_update_prox_reg = (
            resolved_prox_reg
            if update_prox_reg is None
            else float(update_prox_reg)
        )
        resolved_momentum_prox_reg = (
            resolved_prox_reg
            if momentum_prox_reg is None
            else float(momentum_prox_reg)
        )
        if lr <= 0.0:
            raise ValueError("`lr` must be > 0.")
        if resolved_prox_reg < 0.0:
            raise ValueError("`prox_reg` must be >= 0.")
        if resolved_update_prox_reg < 0.0:
            raise ValueError("`update_prox_reg` must be >= 0.")
        if resolved_momentum_prox_reg < 0.0:
            raise ValueError("`momentum_prox_reg` must be >= 0.")
        if min_momentum_prox_reg < 0.0:
            raise ValueError("`min_momentum_prox_reg` must be >= 0.")
        if min_update_prox_reg < 0.0:
            raise ValueError("`min_update_prox_reg` must be >= 0.")
        if damping < 0.0:
            raise ValueError("`damping` must be >= 0.")
        if loss_reduction not in {"mean", "sum"}:
            raise ValueError("`loss_reduction` must be either 'mean' or 'sum'.")
        beta1, beta2 = betas
        if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0):
            raise ValueError("`betas` must satisfy 0 <= beta1, beta2 < 1.")
        if adam_args_for_other_parameters is None:
            adam_args_for_other_parameters = {}
        else:
            adam_args_for_other_parameters = dict(adam_args_for_other_parameters)

        defaults = dict(
            lr=lr,
            prox_reg=resolved_update_prox_reg,
            update_prox_reg=resolved_update_prox_reg,
            momentum_prox_reg=resolved_momentum_prox_reg,
            min_momentum_prox_reg=float(min_momentum_prox_reg),
            min_update_prox_reg=float(min_update_prox_reg),
            betas=(float(beta1), float(beta2)),
            damping=float(damping),
            max_grad_norm=float(max_grad_norm),
            init_metric_scale=float(init_metric_scale),
            loss_reduction=loss_reduction,
            scale_prox_reg_with_lr=bool(scale_prox_reg_with_lr),
            beta2_warmup=bool(beta2_warmup),
        )
        super().__init__(params, defaults, model_context=model_context)

        adam_args_for_other_parameters.setdefault("lr", 1e-3)
        adam_args_for_other_parameters.setdefault("betas", (0.9, 0.999))
        adam_args_for_other_parameters.setdefault("eps", 1e-8)
        adam_args_for_other_parameters.setdefault("weight_decay", 0.0)
        self.adam_args_for_other_parameters = adam_args_for_other_parameters
        self._f3_accumulators: dict[str, _F3Accumulator] = {}
        self._reset_runtime_stats()
        self._init_async_runtime(
            use_cuda_worker_stream=False,
            no_lora_autograd_grads=no_lora_autograd_grads,
            async_packet_queue_size=1,
        )

    @staticmethod
    def _resolve_group_prox_reg(group: dict, key: str) -> float:
        prox_reg = float(group[key])
        if group["scale_prox_reg_with_lr"]:
            prox_reg *= float(group["lr"])
        return prox_reg

    def _reset_runtime_stats(self) -> None:
        self._runtime_stats = {
            "projection_time_s": 0.0,
            "metric_stat_time_s": 0.0,
            "metric_transform_time_s": 0.0,
            "update_time_s": 0.0,
            "accumulated_modules": 0.0,
        }

    def get_runtime_metrics(self) -> dict[str, float]:
        metrics = dict(self._runtime_stats)
        self._reset_runtime_stats()
        return metrics

    def set_loss_reduction(self, loss_reduction: str) -> None:
        if loss_reduction not in {"mean", "sum"}:
            raise ValueError("`loss_reduction` must be either 'mean' or 'sum'.")
        self.loss_reduction = loss_reduction
        for group in self.param_groups:
            group["loss_reduction"] = loss_reduction

    def _init_buffers(self, weight_in, weight_out):
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]
        group = self.param_groups[0]

        metric_in = pstate_in.get("metric")
        if metric_in is None or tuple(metric_in.shape) != (weight_in.shape[1],) or metric_in.device != weight_in.device:
            pstate_in["metric"] = torch.full(
                (weight_in.shape[1],),
                float(group["init_metric_scale"]),
                device=weight_in.device,
                dtype=torch.float32,
            )
            pstate_in["metric_work"] = torch.empty_like(pstate_in["metric"])

        metric_out = pstate_out.get("metric")
        if metric_out is None or tuple(metric_out.shape) != (weight_out.shape[0],) or metric_out.device != weight_out.device:
            pstate_out["metric"] = torch.full(
                (weight_out.shape[0],),
                float(group["init_metric_scale"]),
                device=weight_out.device,
                dtype=torch.float32,
            )
            pstate_out["metric_work"] = torch.empty_like(pstate_out["metric"])

        pstate_in.pop("momentum_buffer", None)
        pstate_out.pop("momentum_buffer", None)

        momentum_in = pstate_in.get("momentum_factor")
        if (
            momentum_in is None
            or tuple(momentum_in.shape) != (1, weight_in.shape[1])
            or momentum_in.device != weight_in.device
        ):
            pstate_in["momentum_factor"] = torch.randn(
                1,
                weight_in.shape[1],
                device=weight_in.device,
                dtype=torch.float32,
            )

        momentum_out = pstate_out.get("momentum_factor")
        if (
            momentum_out is None
            or tuple(momentum_out.shape) != (weight_out.shape[0], 1)
            or momentum_out.device != weight_out.device
        ):
            pstate_out["momentum_factor"] = torch.zeros(
                weight_out.shape[0],
                1,
                device=weight_out.device,
                dtype=torch.float32,
            )

        if not pstate_in.get("metric_work_ready") or not pstate_out.get("metric_work_ready"):
            self._refresh_metric_work(weight_in, weight_out)

    def _refresh_metric_work(self, weight_in: torch.Tensor, weight_out: torch.Tensor) -> None:
        group = self.param_groups[0]
        damping = float(group["damping"])
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]
        metric_in = pstate_in["metric"]
        metric_out = pstate_out["metric"]
        metric_in_work = pstate_in["metric_work"]
        metric_out_work = pstate_out["metric_work"]

        metric_in_work.copy_(metric_in).add_(damping)
        metric_out_work.copy_(metric_out).add_(damping)
        metric_in_work.sqrt_()
        metric_out_work.sqrt_()
        pstate_in["metric_work_ready"] = True
        pstate_out["metric_work_ready"] = True

    @staticmethod
    def _metric_solve_right(metric: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        return rows * metric.clamp_min(1e-12).reciprocal().view(1, -1)

    @staticmethod
    def _metric_solve_left(metric: torch.Tensor, columns: torch.Tensor) -> torch.Tensor:
        return columns * metric.clamp_min(1e-12).reciprocal().view(-1, 1)

    @staticmethod
    def _solve(matrix: torch.Tensor, rhs: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        eye = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
        chol, info = torch.linalg.cholesky_ex(matrix + eye.mul(eps))
        if int(info) == 0:
            return torch.cholesky_solve(rhs, chol)
        return torch.linalg.solve(matrix, rhs)

    def _get_or_create_accumulator(
        self,
        *,
        key: str,
        weight_in: torch.Tensor,
        weight_out: torch.Tensor,
    ) -> _F3Accumulator:
        acc = self._f3_accumulators.get(key)
        if acc is None:
            acc = _F3Accumulator(
                grad_in=torch.zeros_like(weight_in, dtype=torch.float32),
                grad_out=torch.zeros_like(weight_out, dtype=torch.float32),
                momentum_grad_in=torch.zeros(
                    1,
                    weight_in.shape[1],
                    device=weight_in.device,
                    dtype=torch.float32,
                ),
                momentum_grad_out=torch.zeros(
                    weight_out.shape[0],
                    1,
                    device=weight_out.device,
                    dtype=torch.float32,
                ),
                metric_input_stat=torch.zeros(weight_in.shape[1], device=weight_in.device, dtype=torch.float32),
                metric_output_stat=torch.zeros(weight_out.shape[0], device=weight_out.device, dtype=torch.float32),
                batch_size=0,
            )
            self._f3_accumulators[key] = acc
            return acc

        if acc.grad_in.device != weight_in.device or tuple(acc.grad_in.shape) != tuple(weight_in.shape):
            acc.grad_in = torch.zeros_like(weight_in, dtype=torch.float32)
            acc.momentum_grad_in = torch.zeros(
                1,
                weight_in.shape[1],
                device=weight_in.device,
                dtype=torch.float32,
            )
            acc.metric_input_stat = torch.zeros(weight_in.shape[1], device=weight_in.device, dtype=torch.float32)
        if acc.grad_out.device != weight_out.device or tuple(acc.grad_out.shape) != tuple(weight_out.shape):
            acc.grad_out = torch.zeros_like(weight_out, dtype=torch.float32)
            acc.momentum_grad_out = torch.zeros(
                weight_out.shape[0],
                1,
                device=weight_out.device,
                dtype=torch.float32,
            )
            acc.metric_output_stat = torch.zeros(weight_out.shape[0], device=weight_out.device, dtype=torch.float32)
        return acc

    @torch.no_grad()
    def _save_grad_output(self, module, grad_input, grad_output):
        del grad_input
        key = self._get_module_key(module)
        if len(grad_output) > 1:
            logger.warning(f"Module {module} received multiple grad outputs, using the first one.")
        grad_output_tensor = grad_output[0].detach().reshape(-1, grad_output[0].shape[-1])
        if not grad_output_tensor.is_contiguous():
            grad_output_tensor = grad_output_tensor.contiguous()

        with self._hook_lock:
            input_tensor = self.inputs.pop(key, None)
            self.is_stale_grad_outputs[key] = True
        if input_tensor is None:
            return

        weight_in, weight_out = self._get_pinned_lora_weights(module=module, module_name=key)
        self._init_buffers(weight_in, weight_out)
        projection_start = time.perf_counter()

        input_work = input_tensor.to(device=weight_in.device, dtype=torch.float32)
        grad_output_work = grad_output_tensor.to(device=weight_in.device, dtype=torch.float32)
        weight_in_work = weight_in.detach().to(dtype=torch.float32)
        weight_out_work = weight_out.detach().to(dtype=torch.float32)
        momentum_in_work = self.state[weight_in]["momentum_factor"].detach().to(dtype=torch.float32)
        momentum_out_work = self.state[weight_out]["momentum_factor"].detach().to(dtype=torch.float32)

        grad_in = (grad_output_work @ weight_out_work).T @ input_work
        grad_out = grad_output_work.T @ (input_work @ weight_in_work.T)
        momentum_grad_in = (grad_output_work @ momentum_out_work).T @ input_work
        momentum_grad_out = grad_output_work.T @ (input_work @ momentum_in_work.T)
        input_stat = input_work.square().sum(dim=0)
        output_stat = grad_output_work.square().sum(dim=0)

        with self._hook_lock:
            acc = self._get_or_create_accumulator(
                key=key,
                weight_in=weight_in,
                weight_out=weight_out,
            )
            acc.grad_in.add_(grad_in)
            acc.grad_out.add_(grad_out)
            acc.momentum_grad_in.add_(momentum_grad_in)
            acc.momentum_grad_out.add_(momentum_grad_out)
            acc.metric_input_stat.add_(input_stat)
            acc.metric_output_stat.add_(output_stat)
            acc.batch_size += int(input_work.shape[0])
        self._runtime_stats["projection_time_s"] += float(time.perf_counter() - projection_start)

        weight_in.grad = None
        weight_out.grad = None

    def _pop_accumulators(self) -> dict[str, _F3Accumulator]:
        with self._hook_lock:
            accumulators = dict(self._f3_accumulators)
            self._f3_accumulators.clear()
            for name, module in self.lora_modules.items():
                key = getattr(module, PSILORA_MODULE_KEY, name)
                self.inputs.pop(key, None)
                self.grad_outputs.pop(key, None)
                self.is_stale_grad_outputs[key] = True
        return accumulators

    @staticmethod
    def _distributed_mean_(tensor: torch.Tensor) -> None:
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor.div_(float(dist.get_world_size()))

    def _sync_accumulators_(self, accumulators: dict[str, _F3Accumulator]) -> None:
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return
        for acc in accumulators.values():
            self._distributed_mean_(acc.grad_in)
            self._distributed_mean_(acc.grad_out)
            self._distributed_mean_(acc.momentum_grad_in)
            self._distributed_mean_(acc.momentum_grad_out)
            self._distributed_mean_(acc.metric_input_stat)
            self._distributed_mean_(acc.metric_output_stat)

    def _compute_clip_coef(self, *, max_grad_norm: float, accumulators: dict[str, _F3Accumulator]) -> float:
        total_norm_sq = 0.0
        for acc in accumulators.values():
            total_norm_sq += float(acc.grad_in.square().sum().item())
            total_norm_sq += float(acc.grad_out.square().sum().item())
        for _, param in self.other_parameters.items():
            if param.grad is not None:
                total_norm_sq += float(param.grad.square().sum().item())
        total_norm = total_norm_sq ** 0.5
        return min(max_grad_norm / (total_norm + 1e-6), 1.0)

    def _scale_other_parameter_grads(self, clip_coef: float) -> None:
        if clip_coef == 1.0:
            return
        for _, param in self.other_parameters.items():
            if param.grad is not None:
                param.grad.mul_(clip_coef)

    def _update_metric_from_accumulator(
        self,
        *,
        weight_in: torch.Tensor,
        weight_out: torch.Tensor,
        acc: _F3Accumulator,
        step_val: int,
        clip_coef: float,
    ) -> None:
        if acc.batch_size < 1:
            return
        group = self.param_groups[0]
        _, beta2 = group["betas"]
        if group["beta2_warmup"]:
            beta2 = min(beta2, 1 - 1 / (step_val + 1))

        metric_start = time.perf_counter()
        metric_in = self.state[weight_in]["metric"]
        metric_out = self.state[weight_out]["metric"]
        batch_size = float(acc.batch_size)
        output_avg_factor = 1.0 / batch_size if group["loss_reduction"] == "sum" else batch_size
        metric_in.mul_(beta2).add_(
            acc.metric_input_stat,
            alpha=(1.0 - beta2) * (1.0 / batch_size) * (clip_coef ** 2),
        )
        metric_out.mul_(beta2).add_(
            acc.metric_output_stat,
            alpha=(1.0 - beta2) * output_avg_factor,
        )
        self._runtime_stats["metric_stat_time_s"] += float(time.perf_counter() - metric_start)

        transform_start = time.perf_counter()
        self._refresh_metric_work(weight_in, weight_out)
        self._runtime_stats["metric_transform_time_s"] += float(time.perf_counter() - transform_start)

    @torch.no_grad()
    def _update_momentum_factors(
        self,
        *,
        weight_in: torch.Tensor,
        weight_out: torch.Tensor,
        acc: _F3Accumulator,
        beta1: float,
        prox_reg: float,
        clip_coef: float,
    ) -> None:
        momentum_in = self.state[weight_in]["momentum_factor"]
        momentum_out = self.state[weight_out]["momentum_factor"]
        momentum_in_work = momentum_in.detach().to(dtype=torch.float32)
        momentum_out_work = momentum_out.detach().to(dtype=torch.float32)

        grad_in = acc.momentum_grad_in
        grad_out = acc.momentum_grad_out
        if clip_coef != 1.0:
            grad_in = grad_in.mul(clip_coef)
            grad_out = grad_out.mul(clip_coef)

        eye = torch.eye(momentum_in_work.shape[0], device=momentum_in_work.device, dtype=torch.float32)
        gram_out = momentum_out_work.T @ momentum_out_work
        pivot_in = momentum_in_work.mul(float(prox_reg))
        pivot_in.add_(gram_out @ momentum_in_work, alpha=beta1)
        pivot_in.add_(grad_in, alpha=1.0 - beta1)
        next_in = self._solve(gram_out + eye * float(prox_reg), pivot_in)

        gram_in = momentum_in_work @ momentum_in_work.T
        pivot_out = momentum_out_work.mul(float(prox_reg))
        pivot_out.add_(momentum_out_work @ gram_in, alpha=beta1)
        pivot_out.add_(grad_out, alpha=1.0 - beta1)
        next_out = self._solve(gram_in + eye * float(prox_reg), pivot_out.T).T

        momentum_in.copy_(next_in.to(dtype=momentum_in.dtype))
        momentum_out.copy_(next_out.to(dtype=momentum_out.dtype))

    def _apply_scaled_lite_update(
        self,
        *,
        weight_in: torch.Tensor,
        weight_out: torch.Tensor,
        acc: _F3Accumulator,
        clip_coef: float,
        lr_step: float,
    ) -> None:
        group = self.param_groups[0]
        beta1, _ = group["betas"]
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]
        momentum_in = pstate_in["momentum_factor"].detach().to(dtype=torch.float32)
        momentum_out = pstate_out["momentum_factor"].detach().to(dtype=torch.float32)

        update_prox_reg = self._resolve_group_prox_reg(group, "update_prox_reg")
        momentum_prox_reg = self._resolve_group_prox_reg(group, "momentum_prox_reg")
        momentum_prox_reg = max(momentum_prox_reg, group["min_momentum_prox_reg"])
        prox_reg = max(float(update_prox_reg), group["min_update_prox_reg"])
        weight_in_work = weight_in.detach().to(dtype=torch.float32)
        weight_out_work = weight_out.detach().to(dtype=torch.float32)
        metric_in = pstate_in["metric_work"]
        metric_out = pstate_out["metric_work"]
        eye = torch.eye(weight_in_work.shape[0], device=weight_in.device, dtype=torch.float32)

        grad_in = acc.grad_in
        grad_out = acc.grad_out
        if clip_coef != 1.0:
            grad_in = grad_in.mul(clip_coef)
            grad_out = grad_out.mul(clip_coef)
        grad_in = self._metric_solve_right(metric_in, grad_in)
        grad_out = self._metric_solve_left(metric_out, grad_out)

        momentum_update_in = (weight_out_work.T @ momentum_out) @ momentum_in
        momentum_update_out = momentum_out @ (momentum_in @ weight_in_work.T)
        momentum_update_in = self._metric_solve_right(metric_in, momentum_update_in)
        momentum_update_out = self._metric_solve_left(metric_out, momentum_update_out)

        scaled_weight_out = metric_out.view(-1, 1) * weight_out_work
        gram_out = weight_out_work.T @ scaled_weight_out
        pivot_in = gram_out @ weight_in_work
        pivot_in.add_(weight_in_work, alpha=prox_reg)
        pivot_in.add_(grad_in, alpha=-lr_step * (1.0 - beta1))
        if beta1 > 0.0:
            pivot_in.add_(momentum_update_in, alpha=-lr_step * beta1)
        next_in = self._solve(gram_out + eye * prox_reg, pivot_in)

        scaled_weight_in = weight_in_work * metric_in.view(1, -1)
        gram_in = weight_in_work @ scaled_weight_in.T
        pivot_out = weight_out_work @ gram_in
        pivot_out.add_(weight_out_work, alpha=prox_reg)
        pivot_out.add_(grad_out, alpha=-lr_step * (1.0 - beta1))
        if beta1 > 0.0:
            pivot_out.add_(momentum_update_out, alpha=-lr_step * beta1)
        next_out = self._solve(gram_in + eye * prox_reg, pivot_out.T).T

        weight_in.copy_(next_in.to(dtype=weight_in.dtype))
        weight_out.copy_(next_out.to(dtype=weight_out.dtype))

        if beta1 > 0.0:
            self._update_momentum_factors(
                weight_in=weight_in,
                weight_out=weight_out,
                acc=acc,
                beta1=beta1,
                prox_reg=float(momentum_prox_reg),
                clip_coef=clip_coef,
            )

    def _apply_other_parameter_updates(self, *, group: dict) -> None:
        for _, param in self.other_parameters.items():
            adam_args_for_other_parameters = self.adam_args_for_other_parameters.copy()
            adam_lr = adam_args_for_other_parameters.pop("lr", 1e-3)
            sched = group["lr"] / self.defaults["lr"]
            self.adam_step_(param, lr=sched * adam_lr, **adam_args_for_other_parameters)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._clear_autograd_proxy_grads()

        group = self.param_groups[0]
        group["step"] = group.get("step", 0) + 1
        step_val = int(group["step"])
        lr = float(group["lr"])
        max_grad_norm = float(group["max_grad_norm"])

        accumulators = self._pop_accumulators()
        self._sync_accumulators_(accumulators)
        self._runtime_stats["accumulated_modules"] = float(len(accumulators))

        clip_coef = 1.0
        if max_grad_norm > 0.0:
            clip_coef = self._compute_clip_coef(
                max_grad_norm=max_grad_norm,
                accumulators=accumulators,
            )
            self._scale_other_parameter_grads(clip_coef)

        update_start = time.perf_counter()
        for name, module in self.lora_modules.items():
            key = getattr(module, PSILORA_MODULE_KEY, name)
            weight_in, weight_out = self._get_pinned_lora_weights(module=module, module_name=name)
            self._init_buffers(weight_in, weight_out)
            acc = accumulators.get(key)
            if acc is None:
                if weight_in.grad is not None and weight_out.grad is not None:
                    self._record_fallback_step()
                    logger.warning(f"Fallback SGD step on {name} since F3 projected accumulators are missing!")
                    self.sgd_step_(weight_in, lr)
                    self.sgd_step_(weight_out, lr)
                weight_in.grad = None
                weight_out.grad = None
                continue

            self._update_metric_from_accumulator(
                weight_in=weight_in,
                weight_out=weight_out,
                acc=acc,
                step_val=step_val,
                clip_coef=clip_coef,
            )
            self._apply_scaled_lite_update(
                weight_in=weight_in,
                weight_out=weight_out,
                acc=acc,
                clip_coef=clip_coef,
                lr_step=lr,
            )
            weight_in.grad = None
            weight_out.grad = None

        self._runtime_stats["update_time_s"] += float(time.perf_counter() - update_start)
        self._apply_other_parameter_updates(group=group)
        self._clear_autograd_proxy_grads()
        return loss
