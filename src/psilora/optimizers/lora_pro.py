from collections.abc import Mapping

import torch
import torch.nn as nn

from ..lora_access import resolve_adapter_name
from ..utils import safe_inv
from .base import PSILoraOptimizerBase
from .common import logger


# ================================================================
# ======================== LoRA-Pro Optimizers ====================
# ================================================================


class LoRAProOptimizerBase(PSILoraOptimizerBase):
    def _save_input(self, module, input):
        # LoRA-Pro does not use activation hooks.
        return

    def _save_grad_output(self, module, grad_input, grad_output):
        # LoRA-Pro does not use activation hooks.
        return

    def _init_buffers(self, weight_in, weight_out):
        pass

    @staticmethod
    def _get_lora_scaling(module) -> float:
        scaling = getattr(module, "scaling", 1.0)
        if isinstance(scaling, Mapping):
            adapter_name = resolve_adapter_name(module)
            if adapter_name is not None and adapter_name in scaling:
                scaling = scaling[adapter_name]
            elif "default" in scaling:
                scaling = scaling["default"]
            elif scaling:
                first_key = sorted(scaling.keys())[0]
                scaling = scaling[first_key]
            else:
                scaling = 1.0
        if torch.is_tensor(scaling):
            scaling = scaling.item()
        scaling = float(scaling)
        if scaling == 0.0:
            raise ValueError("LoRA-Pro requires a non-zero LoRA scaling factor.")
        return scaling

    @staticmethod
    def _regularized_inverse(matrix: torch.Tensor, eps: float) -> torch.Tensor:
        eye = torch.eye(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
        return safe_inv(matrix + eye.mul(eps))

    @staticmethod
    def _solve_sylvester(left: torch.Tensor, right: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        rows, cols = rhs.shape
        eye_rows = torch.eye(rows, dtype=left.dtype, device=left.device)
        eye_cols = torch.eye(cols, dtype=left.dtype, device=left.device)
        system = torch.kron(left.contiguous(), eye_cols) + torch.kron(
            eye_rows,
            right.transpose(-2, -1).contiguous(),
        )
        rhs_vec = rhs.reshape(-1, 1)
        try:
            solution = torch.linalg.solve(system, rhs_vec)
        except RuntimeError:
            solution = torch.linalg.lstsq(system, rhs_vec).solution
        return solution.reshape_as(rhs)

    @classmethod
    def _adjust_lora_grads(
        cls,
        weight_in: torch.Tensor,
        weight_out: torch.Tensor,
        grad_in_lora: torch.Tensor,
        grad_out_lora: torch.Tensor,
        scaling: float,
        *,
        solve_x: bool,
        lora_pro_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        weight_in_fp32 = weight_in.detach().to(torch.float32)
        weight_out_fp32 = weight_out.detach().to(torch.float32)
        grad_in_lora_fp32 = grad_in_lora.detach().to(torch.float32)
        grad_out_lora_fp32 = grad_out_lora.detach().to(torch.float32)

        scale_sq = float(scaling) ** 2
        gram_out = weight_out_fp32.T @ weight_out_fp32
        gram_in = weight_in_fp32 @ weight_in_fp32.T
        gram_out_inv = cls._regularized_inverse(gram_out, lora_pro_eps)
        gram_in_inv = cls._regularized_inverse(gram_in, lora_pro_eps)

        grad_in = gram_out_inv @ grad_in_lora_fp32
        grad_in.mul_(1.0 / scale_sq)

        grad_out_right = grad_out_lora_fp32 @ gram_in_inv
        grad_out = grad_out_right - weight_out_fp32 @ (gram_out_inv @ (weight_out_fp32.T @ grad_out_right))
        grad_out.mul_(1.0 / scale_sq)

        if solve_x:
            eye_r = torch.eye(gram_out.shape[0], dtype=gram_out.dtype, device=gram_out.device)
            rhs = -(gram_out_inv @ grad_in_lora_fp32 @ weight_in_fp32.T) / scale_sq
            matrix_x = cls._solve_sylvester(
                gram_out + eye_r.mul(lora_pro_eps),
                gram_in + eye_r.mul(lora_pro_eps),
                rhs,
            )
            grad_in.add_(matrix_x @ weight_in_fp32)
            grad_out.sub_(weight_out_fp32 @ matrix_x)

        equivalent_grad = scaling * (grad_out @ weight_in_fp32 + weight_out_fp32 @ grad_in)
        return grad_in, grad_out, equivalent_grad

    @classmethod
    def _adjust_from_full_grad(
        cls,
        weight_in: torch.Tensor,
        weight_out: torch.Tensor,
        full_grad: torch.Tensor,
        scaling: float,
        lora_pro_eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        weight_in_fp32 = weight_in.detach().to(torch.float32)
        weight_out_fp32 = weight_out.detach().to(torch.float32)
        full_grad_fp32 = full_grad.detach().to(torch.float32)
        grad_in_lora = scaling * (weight_out_fp32.T @ full_grad_fp32)
        grad_out_lora = scaling * (full_grad_fp32 @ weight_in_fp32.T)
        grad_in, grad_out, _ = cls._adjust_lora_grads(
            weight_in,
            weight_out,
            grad_in_lora,
            grad_out_lora,
            scaling,
            solve_x=True,
            lora_pro_eps=lora_pro_eps,
        )
        return grad_in, grad_out

    def _clip_lora_pro_grads_(self, max_grad_norm: float, *, lora_pro_eps: float) -> float:
        if max_grad_norm <= 0.0:
            return 1.0

        total_norm_square = 0.0

        for _, module in self.lora_modules.items():
            weight_in, weight_out = self.get_lora_weights(module)
            if weight_in.grad is None or weight_out.grad is None:
                continue
            scaling = self._get_lora_scaling(module)
            _, _, equivalent_grad = self._adjust_lora_grads(
                weight_in,
                weight_out,
                weight_in.grad,
                weight_out.grad,
                scaling,
                solve_x=False,
                lora_pro_eps=lora_pro_eps,
            )
            total_norm_square += equivalent_grad.square().sum().item()

        for _, param in self.other_parameters.items():
            if param.grad is not None:
                total_norm_square += param.grad.float().square().sum().item()

        total_norm = total_norm_square ** 0.5
        clip_coef = max_grad_norm / (total_norm + 1e-6)
        clip_coef = min(clip_coef, 1.0)

        if clip_coef >= 1.0:
            return clip_coef

        for _, module in self.lora_modules.items():
            weight_in, weight_out = self.get_lora_weights(module)
            if weight_in.grad is not None:
                weight_in.grad.mul_(clip_coef)
            if weight_out.grad is not None:
                weight_out.grad.mul_(clip_coef)

        for _, param in self.other_parameters.items():
            if param.grad is not None:
                param.grad.mul_(clip_coef)

        return clip_coef


class SGDWithLoRAPro(LoRAProOptimizerBase):
    def __init__(
        self,
        params,
        *,
        model_context: nn.Module,
        lr: float = 0.001,
        momentum: float = 0.0,
        dampening: float = 0.0,
        weight_decay: float = 0.0,
        max_grad_norm: float = 0.0,
        lora_pro_eps: float = 1e-8,
    ) -> None:

        defaults = dict(
            lr=lr,
            momentum=momentum,
            dampening=dampening,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
            lora_pro_eps=lora_pro_eps,
        )
        super().__init__(params, defaults, model_context=model_context)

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
        max_grad_norm = group["max_grad_norm"]
        lora_pro_eps = group["lora_pro_eps"]

        if weight_decay > 0.0:
            raise ValueError("LoRA-Pro currently requires `weight_decay == 0.0` on the HF adapter-only path.")

        if max_grad_norm > 0.0:
            self._clip_lora_pro_grads_(max_grad_norm, lora_pro_eps=lora_pro_eps)

        for name, module in self.lora_modules.items():
            weight_in, weight_out = self.get_lora_weights(module)
            if weight_in.grad is None or weight_out.grad is None:
                self._record_fallback_step()
                logger.warning(f"Fallback SGD step on {name} since one of LoRA gradients is missing!")
                self.sgd_step_(weight_in, lr, momentum=momentum, dampening=dampening, weight_decay=0.0)
                self.sgd_step_(weight_out, lr, momentum=momentum, dampening=dampening, weight_decay=0.0)
                continue

            scaling = self._get_lora_scaling(module)

            if momentum > 0.0:
                _, _, full_grad = self._adjust_lora_grads(
                    weight_in,
                    weight_out,
                    weight_in.grad,
                    weight_out.grad,
                    scaling,
                    solve_x=False,
                    lora_pro_eps=lora_pro_eps,
                )
                pstate = self.state[weight_in]
                if "lora_pro_full_momentum" not in pstate:
                    pstate["lora_pro_full_momentum"] = full_grad.clone()
                else:
                    pstate["lora_pro_full_momentum"].mul_(momentum).add_(full_grad, alpha=1.0 - dampening)
                grad_in, grad_out = self._adjust_from_full_grad(
                    weight_in,
                    weight_out,
                    pstate["lora_pro_full_momentum"],
                    scaling,
                    lora_pro_eps=lora_pro_eps,
                )
            else:
                grad_in, grad_out, _ = self._adjust_lora_grads(
                    weight_in,
                    weight_out,
                    weight_in.grad,
                    weight_out.grad,
                    scaling,
                    solve_x=True,
                    lora_pro_eps=lora_pro_eps,
                )

            grad_in = grad_in.to(device=weight_in.device, dtype=weight_in.dtype)
            grad_out = grad_out.to(device=weight_out.device, dtype=weight_out.dtype)
            weight_in.grad.copy_(grad_in)
            weight_out.grad.copy_(grad_out)
            weight_in.sub_(grad_in, alpha=lr)
            weight_out.sub_(grad_out, alpha=lr)

        for _, param in self.other_parameters.items():
            self.sgd_step_(param, lr, momentum=momentum, dampening=dampening, weight_decay=0.0)

        return loss


class AdamWWithLoRAPro(LoRAProOptimizerBase):
    def __init__(
        self,
        params,
        *,
        model_context: nn.Module,
        lr: float = 0.001,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        max_grad_norm: float = 0.0,
        lora_pro_eps: float = 1e-8,
    ) -> None:

        defaults = dict(
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            max_grad_norm=max_grad_norm,
            lora_pro_eps=lora_pro_eps,
        )
        super().__init__(params, defaults, model_context=model_context)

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
        max_grad_norm = group["max_grad_norm"]
        lora_pro_eps = group["lora_pro_eps"]

        if weight_decay > 0.0:
            raise ValueError("LoRA-Pro currently requires `weight_decay == 0.0` on the HF adapter-only path.")

        if max_grad_norm > 0.0:
            self._clip_lora_pro_grads_(max_grad_norm, lora_pro_eps=lora_pro_eps)

        for name, module in self.lora_modules.items():
            weight_in, weight_out = self.get_lora_weights(module)
            if weight_in.grad is None or weight_out.grad is None:
                self._record_fallback_step()
                logger.warning(f"Fallback AdamW step on {name} since one of LoRA gradients is missing!")
                self.adam_step_(weight_in, lr, betas=betas, eps=eps, weight_decay=0.0)
                self.adam_step_(weight_out, lr, betas=betas, eps=eps, weight_decay=0.0)
                continue

            scaling = self._get_lora_scaling(module)
            _, _, full_grad = self._adjust_lora_grads(
                weight_in,
                weight_out,
                weight_in.grad,
                weight_out.grad,
                scaling,
                solve_x=False,
                lora_pro_eps=lora_pro_eps,
            )

            pstate = self.state[weight_in]
            if "lora_pro_exp_avg" not in pstate:
                pstate["lora_pro_exp_avg"] = torch.zeros_like(full_grad)
            if "lora_pro_exp_avg_sq" not in pstate:
                pstate["lora_pro_exp_avg_sq"] = torch.zeros_like(full_grad)
            pstate["lora_pro_step"] = pstate.get("lora_pro_step", 0) + 1

            exp_avg = pstate["lora_pro_exp_avg"]
            exp_avg_sq = pstate["lora_pro_exp_avg_sq"]
            exp_avg.mul_(betas[0]).add_(full_grad, alpha=1 - betas[0])
            exp_avg_sq.mul_(betas[1]).addcmul_(full_grad, full_grad, value=1 - betas[1])

            bias_correction1 = 1 - betas[0] ** pstate["lora_pro_step"]
            bias_correction2 = 1 - betas[1] ** pstate["lora_pro_step"]
            exp_avg_hat = exp_avg / bias_correction1
            exp_avg_sq_hat = exp_avg_sq / bias_correction2
            full_adam_grad = exp_avg_hat / (exp_avg_sq_hat.sqrt().add_(eps))

            grad_in, grad_out = self._adjust_from_full_grad(
                weight_in,
                weight_out,
                full_adam_grad,
                scaling,
                lora_pro_eps=lora_pro_eps,
            )
            grad_in = grad_in.to(device=weight_in.device, dtype=weight_in.dtype)
            grad_out = grad_out.to(device=weight_out.device, dtype=weight_out.dtype)
            weight_in.grad.copy_(grad_in)
            weight_out.grad.copy_(grad_out)
            weight_in.sub_(grad_in, alpha=lr)
            weight_out.sub_(grad_out, alpha=lr)

        for _, param in self.other_parameters.items():
            self.adam_step_(param, lr, betas=betas, eps=eps, weight_decay=0.0)

        return loss
