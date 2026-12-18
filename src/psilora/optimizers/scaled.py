import time
import torch
import torch.distributed as dist
import torch.nn as nn

from ..utils import (
    DiagLowRankMetricPower,
    MetricLike,
    _metric_mul_left,
    _metric_mul_right,
    _metric_solve_left,
    _metric_solve_right,
    _prepare_metric,
    compiled_scaled_low_rank_sum_diagonal_two_factor,
    distributed_low_rank_metric_sum,
    distributed_mean_reduce_,
    distributed_mean_reduce_packed_,
    low_rank_sum,
    row_gram_low_rank_factorization,
    scaled_low_rank_sum,
    scaled_low_rank_sum_from_precontracted,
)
from .base import CLIP_NORM_MODES, PSILoraOptimizerBase
from .common import (
    logger,
    PreparedStepFactors,
    TensorWorkspace,
    _apply_matrix_metric_power,
    copy_update_and_maybe_shrink_,
    ensure_state_tensor,
    resolve_prox_reg,
    resolve_rank_budget,
)

# ================================================================
# =================== Scaled PSI-LoRA Optimizers ===================
# ================================================================


class ScaledPSILoraOptimizer(PSILoraOptimizerBase):
    METRIC_TYPES = ("dense", "diagonal", "lowrank")
    LOWRANK_POWER_MODES = ("whitened", "additive")

    def __init__(
        self,
        params,
        *,
        model_context: nn.Module,
        lr: float = 0.001,
        lookahead_iters: int = 1,
        prox_reg: float | None = None,
        update_prox_reg: float | None = None,
        momentum_prox_reg: float | None = None,
        metric_prox_reg: float | None = None,
        min_metric_prox_reg: float = 1e-8,
        min_momentum_prox_reg: float = 0.0,
        min_update_prox_reg: float = 1e-5,
        betas: float = (0.9, 0.999),
        damping: float = 0.1,
        max_grad_norm: float = 0.0,
        clip_norm_mode: str = "fp32",
        metric_type: str = "lowrank",
        lowrank_diag_scale: float = 1.0,
        lowrank_power_mode: str = "additive",
        init_metric_scale: float = 1.0,
        kfac_metric: bool = True,
        metric_power: float = 1.0,
        loss_reduction: str = "mean",
        momentum_rank_multiplier: float | None = None,
        metric_rank_multiplier: float | None = None,
        rank_multiplier: float = 1.0,
        scale_prox_reg_with_lr: bool = True,
        scaled_momentum_mode: str = "normal",
        adam_args_for_other_parameters: dict | None = None,
        quartic_kernel: str = "none",
        quartic_kernel_kwargs: dict | None = None,
        beta2_warmup: bool = False,
        precondition_frequency: int = 1,
        start_preconditioning_step: int = -1,
        metric_comm_mode: str = "auto",
        compile_projection: bool = False,
        num_tolerated_failed_metric_refreshes: int = 3,
        no_lora_autograd_grads: bool = False,
    ) -> None:
        """Initialize scaled PSI-LoRA with metric/precondition and momentum settings."""
        resolved_prox_reg = resolve_prox_reg(
            prox_reg=prox_reg,
            default=1e-2,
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
        resolved_metric_prox_reg = (
            resolved_prox_reg
            if metric_prox_reg is None
            else float(metric_prox_reg)
        )
        assert lr > 0.0
        assert lookahead_iters >= 0
        assert resolved_prox_reg >= 0.0
        assert resolved_update_prox_reg >= 0.0
        assert resolved_momentum_prox_reg >= 0.0
        assert resolved_metric_prox_reg >= 0.0
        assert min_metric_prox_reg >= 0.0
        assert min_momentum_prox_reg >= 0.0
        assert min_update_prox_reg >= 0.0
        assert metric_type in self.METRIC_TYPES
        assert lowrank_diag_scale >= 0.0
        assert lowrank_power_mode in self.LOWRANK_POWER_MODES
        assert 0.0 <= metric_power <= 1.0
        assert scaled_momentum_mode in {"normal", "fista", "naive"}
        assert precondition_frequency >= 1
        assert start_preconditioning_step >= -1
        assert metric_comm_mode in {"auto", "all_reduce", "reduce_scatter"}
        assert num_tolerated_failed_metric_refreshes >= 0
        if clip_norm_mode not in CLIP_NORM_MODES:
            raise ValueError(f"`clip_norm_mode` must be one of {CLIP_NORM_MODES}.")
        if compile_projection:
            if metric_type != "diagonal":
                raise ValueError("Compiled scaled PSI-LoRA projection requires `metric_type='diagonal'`.")
            if scaled_momentum_mode != "normal":
                raise ValueError("Compiled scaled PSI-LoRA projection requires `scaled_momentum_mode='normal'`.")
            if float(betas[0]) != 0.0:
                raise ValueError("Compiled scaled PSI-LoRA projection requires `beta1=0`.")
            if lookahead_iters not in {0, 1}:
                raise ValueError("Compiled scaled PSI-LoRA projection requires zero or one lookahead iteration.")
        if metric_type == "lowrank":
            if not kfac_metric:
                raise NotImplementedError("Scaled PSI-LoRA low-rank metrics require `kfac_metric=True`.")
            if damping <= 0.0 and metric_power > 0.0:
                raise ValueError(
                    "Scaled PSI-LoRA low-rank metrics require positive `damping` when `metric_power > 0`."
                )
        resolved_momentum_rank_multiplier = (
            rank_multiplier
            if momentum_rank_multiplier is None
            else momentum_rank_multiplier
        )
        resolved_metric_rank_multiplier = (
            rank_multiplier
            if metric_rank_multiplier is None
            else metric_rank_multiplier
        )
        assert resolved_momentum_rank_multiplier > 0.0
        assert resolved_metric_rank_multiplier > 0.0
        if adam_args_for_other_parameters is None:
            adam_args_for_other_parameters = {}
        else:
            adam_args_for_other_parameters = dict(adam_args_for_other_parameters)
        if quartic_kernel_kwargs is None:
            quartic_kernel_kwargs = {}
        else:
            quartic_kernel_kwargs = dict(quartic_kernel_kwargs)
        defaults = dict(
            lr=lr,
            lookahead_iters=lookahead_iters,
            prox_reg=resolved_update_prox_reg,
            update_prox_reg=resolved_update_prox_reg,
            momentum_prox_reg=resolved_momentum_prox_reg,
            metric_prox_reg=resolved_metric_prox_reg,
            min_metric_prox_reg=min_metric_prox_reg,
            min_momentum_prox_reg=float(min_momentum_prox_reg),
            min_update_prox_reg=min_update_prox_reg,
            betas=betas,
            damping=damping,
            max_grad_norm=max_grad_norm,
            clip_norm_mode=clip_norm_mode,
            metric_type=metric_type,
            lowrank_diag_scale=lowrank_diag_scale,
            lowrank_power_mode=lowrank_power_mode,
            init_metric_scale=init_metric_scale,
            kfac_metric=kfac_metric,
            metric_power=metric_power,
            loss_reduction=loss_reduction,
            rank_multiplier=rank_multiplier,
            momentum_rank_multiplier=resolved_momentum_rank_multiplier,
            metric_rank_multiplier=resolved_metric_rank_multiplier,
            scale_prox_reg_with_lr=scale_prox_reg_with_lr,
            scaled_momentum_mode=scaled_momentum_mode,
            quartic_kernel=quartic_kernel,
            quartic_kernel_kwargs=quartic_kernel_kwargs,
            beta2_warmup=beta2_warmup,
            precondition_frequency=precondition_frequency,
            start_preconditioning_step=start_preconditioning_step,
            metric_comm_mode=metric_comm_mode,
            compile_projection=bool(compile_projection),
            num_tolerated_failed_metric_refreshes=num_tolerated_failed_metric_refreshes,
            factor_accumulation=True,
        )
        super().__init__(params, defaults, model_context=model_context)
        # adam's scale is different, don't rely on the same lr for kfac scale
        adam_args_for_other_parameters.setdefault("lr", 1e-3)
        adam_args_for_other_parameters.setdefault("betas", (0.9, 0.999))
        adam_args_for_other_parameters.setdefault("eps", 1e-8)
        adam_args_for_other_parameters.setdefault("weight_decay", 0.0)
        self.adam_args_for_other_parameters = adam_args_for_other_parameters
        # Global reusable scratch buffers for step-time factor staging.
        self._scratch_buffers: dict[str, torch.Tensor] = {}
        self._compiled_projection_scalar_values: tuple[float, float] | None = None
        self._reset_runtime_stats()
        self._metric_refresh_failures = 0
        self._no_lora_autograd_grads = bool(no_lora_autograd_grads)
        if self._no_lora_autograd_grads:
            self._configure_no_lora_autograd_path()

    def _configure_no_lora_autograd_path(self) -> None:
        for name, module in self.lora_modules.items():
            enable_bridge = getattr(module, "enable_no_lora_autograd_bridge", None)
            clear_bridge_grad = getattr(module, "clear_no_lora_autograd_bridge_grad", None)
            if not callable(enable_bridge) or not callable(clear_bridge_grad):
                raise RuntimeError(
                    f"{self.__class__.__name__} with `no_lora_autograd_grads=True` requires "
                    f"custom no-grad LoRA modules. Module '{name}' ({module.__class__.__name__}) "
                    "is missing `enable_no_lora_autograd_bridge`/`clear_no_lora_autograd_bridge_grad`."
                )
            weight_in, weight_out = self.get_lora_weights(module)
            weight_in.requires_grad_(False)
            weight_out.requires_grad_(False)
            lora_B = getattr(module, "lora_B", None)
            if isinstance(lora_B, dict):
                lora_B_modules = list(lora_B.values())
            elif hasattr(lora_B, "values") and not torch.is_tensor(lora_B):
                lora_B_modules = list(lora_B.values())
            elif isinstance(lora_B, torch.nn.Module):
                lora_B_modules = [lora_B]
            else:
                lora_B_modules = []
            for lora_B_module in lora_B_modules:
                bias = getattr(lora_B_module, "bias", None)
                if bias is not None:
                    bias.requires_grad_(False)
            enable_bridge(True)

    def _clear_no_lora_autograd_bridge_grads(self) -> None:
        if not self._no_lora_autograd_grads:
            return
        for module in self.lora_modules.values():
            clear_bridge_grad = getattr(module, "clear_no_lora_autograd_bridge_grad", None)
            if callable(clear_bridge_grad):
                clear_bridge_grad()

    def _tensor_workspace(self) -> TensorWorkspace:
        """Build a lightweight workspace view over reusable scratch buffers."""
        return TensorWorkspace(self._scratch_buffers)

    @staticmethod
    def _uses_fp32_path(group: dict) -> bool:
        """Return whether this group should use the optimized fp32 diagonal-metric path."""
        return (
            group["metric_type"] == "diagonal"
            and group["scaled_momentum_mode"] == "normal"
        )

    @staticmethod
    def _resolve_start_preconditioning_step(group: dict) -> int:
        """Resolve the effective first step where preconditioning is enabled."""
        start_step = int(group.get("start_preconditioning_step", -1))
        if start_step < 0:
            return int(group.get("precondition_frequency", 1))
        return start_step

    @staticmethod
    def _should_perform_amortized(group: dict, step_val: int) -> bool:
        """Return whether expensive metric transforms should refresh on this step."""
        freq = int(group.get("precondition_frequency", 1))
        start_step = ScaledPSILoraOptimizer._resolve_start_preconditioning_step(group)
        if step_val == start_step:
            return True
        return step_val > start_step and step_val % freq == 0

    @staticmethod
    def _should_use_preconditioner(group: dict, step_val: int) -> bool:
        """Return whether this step should apply preconditioned updates."""
        start_step = ScaledPSILoraOptimizer._resolve_start_preconditioning_step(group)
        return step_val >= start_step

    @staticmethod
    def _resolve_group_prox_reg(group: dict, key: str) -> float:
        prox_reg = float(group[key])
        if group["scale_prox_reg_with_lr"]:
            prox_reg *= float(group["lr"])
        return prox_reg

    @staticmethod
    def _should_compile_projection(
        *,
        group: dict,
        weight_in: torch.Tensor,
        metric_in: MetricLike,
        metric_out: MetricLike,
        beta1: float,
    ) -> bool:
        return (
            group["compile_projection"]
            and weight_in.is_cuda
            and beta1 == 0.0
            and group["metric_type"] == "diagonal"
            and group["scaled_momentum_mode"] == "normal"
            and group["lookahead_iters"] in {0, 1}
            and isinstance(metric_in, torch.Tensor)
            and isinstance(metric_out, torch.Tensor)
            and metric_in.ndim == 1
            and metric_out.ndim == 1
            and not (dist.is_available() and dist.is_initialized())
        )

    def _compiled_projection_scalars(
        self,
        *,
        device: torch.device,
        gradient_coefficient: float,
        prox_reg: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gradient_tensor = self._scratch_buffers.get("_compiled_projection_gradient")
        prox_tensor = self._scratch_buffers.get("_compiled_projection_prox")
        tensors_ready = (
            gradient_tensor is not None
            and prox_tensor is not None
            and gradient_tensor.device == device
            and prox_tensor.device == device
        )
        if not tensors_ready:
            gradient_tensor = torch.empty((), device=device, dtype=torch.float32)
            prox_tensor = torch.empty((), device=device, dtype=torch.float32)
            self._scratch_buffers["_compiled_projection_gradient"] = gradient_tensor
            self._scratch_buffers["_compiled_projection_prox"] = prox_tensor
            self._compiled_projection_scalar_values = None

        scalar_values = (float(gradient_coefficient), float(prox_reg))
        if self._compiled_projection_scalar_values != scalar_values:
            gradient_tensor.fill_(scalar_values[0])
            prox_tensor.fill_(scalar_values[1])
            self._compiled_projection_scalar_values = scalar_values
        return gradient_tensor, prox_tensor

    def _reset_runtime_stats(self) -> None:
        """Reset per-step runtime counters consumed by the profiler."""
        self._runtime_stats = {
            "clip_time_s": 0.0,
            "clip_coef": 1.0,
            "clip_total_norm": 0.0,
            "clip_active": 0,
            "metric_refresh": 0,
            "metric_skipped": 0,
            "metric_time_s": 0.0,
            "metric_stat_time_s": 0.0,
            "metric_factor_time_s": 0.0,
            "metric_transform_time_s": 0.0,
            "projection_time_s": 0.0,
            "projection_solve_time_s": 0.0,
            "momentum_time_s": 0.0,
        }

    def get_runtime_metrics(self) -> dict[str, float]:
        """Return and clear runtime counters accumulated since the previous call."""
        metrics = dict(self._runtime_stats)
        self._reset_runtime_stats()
        return metrics

    @staticmethod
    def _ensure_state_tensor(
        pstate: dict,
        key: str,
        *,
        shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Ensure a state tensor exists with the requested metadata and return it."""
        return ensure_state_tensor(
            pstate,
            key,
            shape=shape,
            device=device,
            dtype=dtype,
        )

    def _prepare_step_factors(
        self,
        *,
        group: dict,
        weight_in: torch.Tensor,
        weight_out: torch.Tensor,
        input: torch.Tensor,
        grad_output: torch.Tensor,
        clip_coef: float,
    ) -> PreparedStepFactors:
        """Prepare step factors in fp32 on the LoRA device, applying clip scaling to input."""
        workspace = self._tensor_workspace()
        if self._uses_fp32_path(group):
            self._ensure_fp32_state(weight_in, weight_out)
            staged_input = workspace.stage_fp32(
                source=input,
                target_device=weight_in.device,
                key="_input_work_fp32",
                scale=clip_coef,
            )
            staged_grad_output = workspace.stage_fp32(
                source=grad_output,
                target_device=weight_in.device,
                key="_grad_output_work_fp32",
            )
            return PreparedStepFactors(input=staged_input, grad_output=staged_grad_output)

        staged_input = input.to(device=weight_in.device, dtype=torch.float32)
        staged_grad_output = grad_output.to(device=weight_in.device, dtype=torch.float32)
        if clip_coef != 1.0:
            staged_input = staged_input.mul(clip_coef)
        return PreparedStepFactors(input=staged_input, grad_output=staged_grad_output)

    @staticmethod
    def _get_identity_preconditioner_metrics(
        weight_in: torch.Tensor,
        weight_out: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return identity-like diagonal metrics used before preconditioning starts."""
        metric_in = torch.ones(weight_in.shape[1], device=weight_in.device, dtype=torch.float32)
        metric_out = torch.ones(weight_out.shape[0], device=weight_out.device, dtype=torch.float32)
        return metric_in, metric_out

    @staticmethod
    def _init_psd_metric_factor(
        *,
        rank: int,
        dimension: int,
        init_scale: float,
        device: torch.device,
    ) -> torch.Tensor:
        """Return a fixed-shape factor C such that C.T @ C approximates init_scale * I."""
        if init_scale < 0.0:
            raise ValueError("Low-rank metric `init_metric_scale` must be non-negative.")
        factor = torch.zeros(rank, dimension, device=device, dtype=torch.float32)
        diag_len = min(rank, dimension)
        if diag_len > 0 and init_scale > 0.0:
            idx = torch.arange(diag_len, device=device)
            factor[idx, idx] = init_scale ** 0.5
        return factor

    @staticmethod
    def _copy_lowrank_metric_factor_(pstate: dict, factor: torch.Tensor) -> None:
        """Copy a PSD metric factor into fixed-shape state and refresh the compatibility mirror."""
        metric_A = pstate["metric_A"]
        metric_B = pstate["metric_B"]
        metric_A.zero_()
        rows = min(metric_A.shape[0], factor.shape[0])
        if rows > 0:
            metric_A[:rows].copy_(factor[:rows].to(device=metric_A.device, dtype=metric_A.dtype))
        metric_B.copy_(metric_A.T)

    @staticmethod
    def _seed_lowrank_metric_factor(current: torch.Tensor, *, rank: int) -> torch.Tensor:
        """Return a fixed-rank PSD seed from the current scaled K-FAC factor."""
        out = torch.zeros(rank, current.shape[1], device=current.device, dtype=torch.float32)
        if rank == 0 or current.numel() == 0:
            return out
        if current.shape[0] <= rank:
            out[: current.shape[0]].copy_(current)
            return out
        _, _, compressed_rows = row_gram_low_rank_factorization(current)
        rows = min(rank, compressed_rows.shape[0])
        if rows > 0:
            out[:rows].copy_(compressed_rows[:rows])
        return out

    @staticmethod
    def _all_gather_padded_metric_rows(factor: torch.Tensor) -> torch.Tensor:
        """Gather variable-row metric factors from all ranks and concatenate valid rows."""
        if not (dist.is_available() and dist.is_initialized()):
            return factor
        world_size = dist.get_world_size()
        if world_size <= 1:
            return factor

        local_rows = torch.tensor([factor.shape[0]], device=factor.device, dtype=torch.long)
        row_counts = [torch.zeros_like(local_rows) for _ in range(world_size)]
        dist.all_gather(row_counts, local_rows)
        row_counts_int = [int(count.item()) for count in row_counts]
        max_rows = max(row_counts_int)
        if max_rows == 0:
            return factor[:0]

        padded = torch.zeros(max_rows, factor.shape[1], device=factor.device, dtype=factor.dtype)
        if factor.shape[0] > 0:
            padded[: factor.shape[0]].copy_(factor)
        gathered = [torch.empty_like(padded) for _ in range(world_size)]
        dist.all_gather(gathered, padded)
        return torch.cat(
            [rank_factor[:rows] for rank_factor, rows in zip(gathered, row_counts_int) if rows > 0],
            dim=0,
        )

    def _update_lowrank_metric_diag(
        self,
        *,
        pstate: dict,
        local_factor: torch.Tensor,
        beta2: float,
        stat_coefficient: float,
        reduce_distributed: bool = True,
    ) -> None:
        """Update the exact diagonal EMA backing the LoRSum low-rank metric floor."""
        metric_diag = pstate["metric_diag"]
        stat = local_factor.to(device=metric_diag.device, dtype=torch.float32).square().sum(dim=0)
        metric_diag.mul_(beta2).add_(stat, alpha=stat_coefficient)
        if reduce_distributed and dist.is_available() and dist.is_initialized():
            distributed_mean_reduce_(metric_diag)

    def _update_lowrank_metric_factor_lorsum(
        self,
        *,
        pstate: dict,
        local_factor: torch.Tensor,
        beta2: float,
        stat_coefficient: float,
        group: dict,
    ) -> None:
        """Update one low-rank K-FAC metric factor via LoRSum and re-symmetrize it."""
        metric_A = pstate["metric_A"]
        metric_B = pstate["metric_B"]

        current = local_factor.to(device=metric_A.device, dtype=torch.float32)
        if stat_coefficient > 0.0:
            current = current.mul(stat_coefficient ** 0.5)
        else:
            current = current[:0]
        distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        if distributed:
            current = current.mul(dist.get_world_size() ** -0.5)
            # Coordinate the branch even if a rank has no rows, or a restored
            # rank has a zero factor. No rank may skip a collective alone.
            seed_flag = torch.count_nonzero(metric_A).eq(0).to(dtype=torch.int32)
            dist.all_reduce(seed_flag, op=dist.ReduceOp.MAX)
            needs_seed = bool(seed_flag.item())
            if needs_seed:
                current = self._all_gather_padded_metric_rows(current)
        else:
            needs_seed = current.numel() > 0 and not bool(torch.count_nonzero(metric_A))

        if current.numel() > 0 and needs_seed:
            seed = self._seed_lowrank_metric_factor(current, rank=metric_A.shape[0])
            self._copy_lowrank_metric_factor_(pstate, seed)
            return

        metric_prox_reg = self._resolve_group_prox_reg(group, "metric_prox_reg")
        metric_prox_reg = max(metric_prox_reg, group["min_metric_prox_reg"])
        if distributed and not needs_seed:
            next_A, next_B = distributed_low_rank_metric_sum(
                metric_A,
                metric_B,
                current,
                beta2=beta2,
                num_iters=max(1, int(group["lookahead_iters"])),
                prox_reg=metric_prox_reg,
            )
        else:
            # Preserve single-device execution and empty/zero-state fallback.
            next_A, next_B = low_rank_sum(
                factors=[
                    (metric_A, metric_B),
                    (current, current.T),
                ],
                coefficients=[beta2, 1.0],
                num_iters=max(1, int(group["lookahead_iters"])),
                prox_reg=metric_prox_reg,
                output_dtype=torch.float32,
            )
        psd_factor = 0.5 * (next_A + next_B.T)
        self._copy_lowrank_metric_factor_(pstate, psd_factor)

    @staticmethod
    def _lowrank_metric_diag_floor(
        pstate: dict,
        *,
        damping: float,
        diag_scale: float,
    ) -> torch.Tensor:
        """Return the positive diagonal baseline for the LoRSum low-rank metric.

        Keep the exact diagonal EMA intact. Subtracting ``diag(C.T @ C)`` from
        dense LoRSum factors made the nullspace fallback much smaller than the
        stable diagonal metric on GLUE.
        """
        return pstate["metric_diag"].mul(float(diag_scale)).add(float(damping))

    def _ensure_fp32_state(self, weight_in, weight_out) -> None:
        """Normalize metric/momentum state buffers to fp32 on local device."""
        workspace = self._tensor_workspace()
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]

        metric_in = workspace.ensure_pstate_dtype_device(
            pstate_in,
            "metric",
            device=weight_in.device,
            dtype=torch.float32,
        )
        metric_out = workspace.ensure_pstate_dtype_device(
            pstate_out,
            "metric",
            device=weight_out.device,
            dtype=torch.float32,
        )
        assert metric_in is not None
        assert metric_out is not None

        workspace.ensure_state(
            pstate_in,
            "metric_work",
            shape=tuple(metric_in.shape),
            device=metric_in.device,
            dtype=metric_in.dtype,
        )
        workspace.ensure_state(
            pstate_out,
            "metric_work",
            shape=tuple(metric_out.shape),
            device=metric_out.device,
            dtype=metric_out.dtype,
        )

        workspace.ensure_pstate_dtype_device(
            pstate_in,
            "momentum_factor",
            device=weight_in.device,
            dtype=torch.float32,
        )
        workspace.ensure_pstate_dtype_device(
            pstate_out,
            "momentum_factor",
            device=weight_out.device,
            dtype=torch.float32,
        )

    def _ensure_production_fp32_state(self, weight_in, weight_out) -> None:
        """Backward-compatible alias used by async paths/tests."""
        self._ensure_fp32_state(weight_in, weight_out)

    def _init_buffers(self, weight_in, weight_out):
        """Initialize metric and low-rank momentum state for one LoRA factor pair."""
        pstate_in = self.state[weight_in]
        pstate_out = self.state[weight_out]
        group = self.param_groups[0]

        if group["metric_type"] == "lowrank":
            if (
                "metric_A" in pstate_in
                and "metric_A" in pstate_out
                and "metric_diag" in pstate_in
                and "metric_diag" in pstate_out
            ):
                return
        elif "metric" in pstate_in and "metric" in pstate_out:
            return

        init_scale = group["init_metric_scale"]
        if group["metric_type"] == "dense":
            pstate_in["metric"] = torch.eye(weight_in.shape[1]).to(weight_in).mul(init_scale)
            pstate_out["metric"] = torch.eye(weight_out.shape[0]).to(weight_out).mul(init_scale)
        elif group["metric_type"] == "diagonal":
            metric_in = torch.ones(weight_in.shape[1], device=weight_in.device, dtype=torch.float32).mul_(init_scale)
            metric_out = torch.ones(weight_out.shape[0], device=weight_out.device, dtype=torch.float32).mul_(init_scale)
            pstate_in["metric"] = metric_in
            pstate_out["metric"] = metric_out
            # Reusable transformed-metric buffers: avoid per-step temporary allocations.
            pstate_in["metric_work"] = torch.empty_like(metric_in)
            pstate_out["metric_work"] = torch.empty_like(metric_out)
        elif group["metric_type"] == "lowrank":
            metric_rank = resolve_rank_budget(
                base_rank=weight_in.shape[0],
                rank_multiplier=group["metric_rank_multiplier"],
            )
            pstate_in["metric_diag"] = torch.ones(
                weight_in.shape[1],
                device=weight_in.device,
                dtype=torch.float32,
            ).mul_(init_scale)
            pstate_out["metric_diag"] = torch.ones(
                weight_out.shape[0],
                device=weight_out.device,
                dtype=torch.float32,
            ).mul_(init_scale)
            pstate_in["metric_A"] = self._init_psd_metric_factor(
                rank=metric_rank,
                dimension=weight_in.shape[1],
                init_scale=0.0,
                device=weight_in.device,
            )
            pstate_in["metric_B"] = pstate_in["metric_A"].T.clone()
            pstate_out["metric_A"] = self._init_psd_metric_factor(
                rank=metric_rank,
                dimension=weight_out.shape[0],
                init_scale=0.0,
                device=weight_out.device,
            )
            pstate_out["metric_B"] = pstate_out["metric_A"].T.clone()
        else:
            raise ValueError(f"Unknown metric type: {group['metric_type']}")

        momentum_buffer_rank = resolve_rank_budget(
            base_rank=weight_in.shape[0],
            rank_multiplier=group["momentum_rank_multiplier"],
        )
        momentum_dtype = (
            torch.float32
            if self._uses_fp32_path(group)
            else weight_in.dtype
        )
        pstate_in["momentum_factor"] = torch.randn(
            momentum_buffer_rank,
            weight_in.shape[1],
            device=weight_in.device,
            dtype=momentum_dtype,
        )
        pstate_out["momentum_factor"] = torch.zeros(
            weight_out.shape[0],
            momentum_buffer_rank,
            device=weight_out.device,
            dtype=momentum_dtype,
        )

    @staticmethod
    def _should_pack_ddp_collectives(group: dict) -> bool:
        """Return whether step collectives can be packed into 2 flat FP32 all-reduces."""
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return False
        if group.get("metric_comm_mode", "auto") != "auto":
            return False
        if group["scaled_momentum_mode"] != "normal":
            return False
        if float(group["betas"][0]) != 0.0:
            return False
        if int(group["lookahead_iters"]) != 0:
            return False
        if group["metric_type"] not in {"diagonal", "lowrank"}:
            return False
        if group["metric_type"] == "lowrank" and not group["kfac_metric"]:
            return False
        return True

    def _step_lora_modules_packed_ddp(
        self,
        *,
        lr_step: float,
        clip_coef: float,
        step_val: int,
        perform_amortized: bool,
        use_preconditioner: bool,
    ) -> None:
        """Execute all modules with 2 packed DDP all-reduces instead of 4 * num_modules."""
        group = self.param_groups[0]
        metric_key = "metric" if group["metric_type"] == "diagonal" else "metric_diag"
        module_entries: list[tuple[torch.Tensor, torch.Tensor]] = []
        metric_tensors: list[torch.Tensor] = []
        proj_tensors: list[torch.Tensor] = []

        for record in self._iter_layer_factor_records(
            lr_step=lr_step,
            fallback_requires_grads=True,
        ):
            input, grad_output = record["factors"].tensors()
            if input is None or grad_output is None:
                continue
            weight_in = record["weight_in"]
            weight_out = record["weight_out"]
            staged = self._prepare_step_factors(
                group=group,
                weight_in=weight_in,
                weight_out=weight_out,
                input=input,
                grad_output=grad_output,
                clip_coef=clip_coef,
            )

            metric_start = time.perf_counter()
            self._accumulate_raw_metric_stats(
                weight_in,
                weight_out,
                staged.input,
                staged.grad_output,
                step_val=step_val,
                refresh_lowrank_factor=perform_amortized,
                reduce_distributed=False,
            )
            self._runtime_stats["metric_time_s"] += float(time.perf_counter() - metric_start)
            metric_tensors.append(self.state[weight_in][metric_key])
            metric_tensors.append(self.state[weight_out][metric_key])

            proj_start = time.perf_counter()
            w_in_f = weight_in.detach().to(dtype=torch.float32)
            w_out_f = weight_out.detach().to(dtype=torch.float32)
            raw_proj_in = (w_out_f.T @ staged.grad_output.T) @ staged.input
            raw_proj_out = staged.grad_output.T @ (staged.input @ w_in_f.T)
            proj_tensors.append(raw_proj_in)
            proj_tensors.append(raw_proj_out)
            proj_dt = float(time.perf_counter() - proj_start)
            self._runtime_stats["projection_solve_time_s"] += proj_dt
            self._runtime_stats["projection_time_s"] += proj_dt
            module_entries.append((weight_in, weight_out))

        if not module_entries:
            return

        # Collective 1: pack all modules' (v_x, v_s) diagonal statistics into 1 flat FP32 all-reduce
        # backed by self._scratch_buffers (never registered in optimizer.state).
        metric_sync_start = time.perf_counter()
        metric_flat = distributed_mean_reduce_packed_(
            metric_tensors,
            flat_buffer=self._scratch_buffers.get("_ddp_metric_flat"),
        )
        if metric_flat is not None:
            self._scratch_buffers["_ddp_metric_flat"] = metric_flat
        metric_sync_dt = float(time.perf_counter() - metric_sync_start)
        self._runtime_stats["metric_stat_time_s"] += metric_sync_dt
        self._runtime_stats["metric_time_s"] += metric_sync_dt

        # Collective 2: pack all modules' K=1 thin products (U_t^T G_t, G_t V_t) into 1 flat FP32 all-reduce
        # backed by self._scratch_buffers (never registered in optimizer.state).
        proj_sync_start = time.perf_counter()
        proj_flat = distributed_mean_reduce_packed_(
            proj_tensors,
            flat_buffer=self._scratch_buffers.get("_ddp_proj_flat"),
        )
        if proj_flat is not None:
            self._scratch_buffers["_ddp_proj_flat"] = proj_flat
        proj_sync_dt = float(time.perf_counter() - proj_sync_start)
        self._runtime_stats["projection_solve_time_s"] += proj_sync_dt
        self._runtime_stats["projection_time_s"] += proj_sync_dt

        for index, (weight_in, weight_out) in enumerate(module_entries):
            metric_start = time.perf_counter()
            if not use_preconditioner:
                metric_in, metric_out = self._get_identity_preconditioner_metrics(
                    weight_in,
                    weight_out,
                )
            else:
                metric_in, metric_out = self._get_preconditioner_metrics(
                    weight_in,
                    weight_out,
                    perform_amortized=perform_amortized,
                )
            self._runtime_stats["metric_time_s"] += float(time.perf_counter() - metric_start)

            projection_start = time.perf_counter()
            self._apply_scaled_update(
                weight_in=weight_in,
                weight_out=weight_out,
                input=None,
                grad_output=None,
                metric_in=metric_in,
                metric_out=metric_out,
                beta1=0.0,
                lr_step=lr_step,
                precontracted_grads=(proj_tensors[2 * index], proj_tensors[2 * index + 1]),
            )
            self._runtime_stats["projection_time_s"] += float(time.perf_counter() - projection_start)

    def _step_lora_modules(
        self,
        *,
        lr_step: float,
        clip_coef: float,
        step_val: int,
        perform_amortized: bool,
        use_preconditioner: bool,
    ) -> None:
        """Apply one step across all LoRA modules using cached hook factors."""
        group = self.param_groups[0]
        if self._should_pack_ddp_collectives(group):
            devices = {
                weight.device
                for module in self.lora_modules.values()
                for weight in self.get_lora_weights(module)
            }
            if len(devices) <= 1:
                self._step_lora_modules_packed_ddp(
                    lr_step=lr_step,
                    clip_coef=clip_coef,
                    step_val=step_val,
                    perform_amortized=perform_amortized,
                    use_preconditioner=use_preconditioner,
                )
                return

        for record in self._iter_layer_factor_records(
            lr_step=lr_step,
            fallback_requires_grads=True,
        ):
            input, grad_output = record["factors"].tensors()
            if input is None or grad_output is None:
                continue
            self._step_lora_module_from_factors(
                name=record["name"],
                weight_in=record["weight_in"],
                weight_out=record["weight_out"],
                input=input,
                grad_output=grad_output,
                clip_coef=clip_coef,
                step_val=step_val,
                perform_amortized=perform_amortized,
                use_preconditioner=use_preconditioner,
            )

    def _update_lowrank_exp_avg_from_factor_list(
        self,
        *,
        weight_in: torch.Tensor,
        weight_out: torch.Tensor,
        grad_factors: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        group = self.param_groups[0]
        beta1, _ = group["betas"]
        buf_factor_in = self.state[weight_in]["momentum_factor"]
        buf_factor_out = self.state[weight_out]["momentum_factor"]
        prox_reg = self._resolve_group_prox_reg(group, "momentum_prox_reg")
        prox_reg = max(prox_reg, group["min_momentum_prox_reg"])

        momentum_start = time.perf_counter()
        factors = [(buf_factor_in, buf_factor_out), *grad_factors]
        coefficients = [beta1]
        coefficients.extend([1.0 - beta1] * len(grad_factors))
        buf_factor_in_next, buf_factor_out_next = low_rank_sum(
            factors=factors,
            coefficients=coefficients,
            num_iters=group["lookahead_iters"],
            prox_reg=prox_reg,
            output_dtype=torch.float32 if self._uses_fp32_path(group) else None,
        )
        buf_factor_in.copy_(buf_factor_in_next)
        buf_factor_out.copy_(buf_factor_out_next)
        self._runtime_stats["momentum_time_s"] += float(time.perf_counter() - momentum_start)

    def _apply_scaled_update_from_factor_list(
        self,
        *,
        weight_in: torch.Tensor,
        weight_out: torch.Tensor,
        grad_factors: list[tuple[torch.Tensor, torch.Tensor]],
        metric_in: MetricLike,
        metric_out: MetricLike,
        beta1: float,
        lr_step: float,
    ) -> None:
        group = self.param_groups[0]
        prox_reg = self._resolve_group_prox_reg(group, "update_prox_reg")
        prox_reg = max(prox_reg, self.defaults["min_update_prox_reg"])

        buf_factor_in = self.state[weight_in]["momentum_factor"]
        buf_factor_out = self.state[weight_out]["momentum_factor"]
        factors = [(weight_in, weight_out), *grad_factors]
        coefficients = [1.0]
        coefficients.extend([-lr_step * (1.0 - beta1)] * len(grad_factors))
        if beta1 > 0.0:
            factors.append((buf_factor_in, buf_factor_out))
            coefficients.append(-lr_step * beta1)

        projection_solve_start = time.perf_counter()
        weight_in_t, weight_out_t = scaled_low_rank_sum(
            factors=factors,
            coefficients=coefficients,
            metrics=(metric_in, metric_out),
            num_iters=self.defaults["lookahead_iters"],
            prox_reg=prox_reg,
        )
        self._runtime_stats["projection_solve_time_s"] += float(time.perf_counter() - projection_solve_start)

        copy_update_and_maybe_shrink_(
            weight_in,
            weight_out,
            weight_in_t,
            weight_out_t,
            metric_in=metric_in,
            metric_out=metric_out,
            shrinkage_type=self.defaults["quartic_kernel"],
            shrinkage_kwargs=self.defaults.get("quartic_kernel_kwargs", {}),
        )
        if beta1 > 0.0:
            self._update_lowrank_exp_avg_from_factor_list(
                weight_in=weight_in,
                weight_out=weight_out,
                grad_factors=grad_factors,
            )

    def _apply_other_parameter_updates(self, *, group: dict) -> None:
        """Apply Adam updates to non-LoRA parameters using scaled auxiliary LR."""
        for _, param in self.other_parameters.items():
            adam_args_for_other_parameters = self.adam_args_for_other_parameters.copy()
            adam_lr = adam_args_for_other_parameters.pop("lr", 1e-3)
            sched = group["lr"] / self.defaults["lr"]
            self.adam_step_(param, lr=sched * adam_lr, **adam_args_for_other_parameters)

    @torch.no_grad()
    def step(self, closure=None):
        """Run one optimizer step: clip, update LoRA modules, then update non-LoRA params."""
        try:
            loss = None
            if closure is not None:
                with torch.enable_grad():
                    loss = closure()

            group = self.param_groups[0]
            lr = group["lr"]
            group["step"] = group.get("step", 0) + 1
            step_val = int(group["step"])
            max_grad_norm = group["max_grad_norm"]
            clip_coef = 1.0
            self._reset_runtime_stats()

            # Gradient clipping
            if max_grad_norm > 0.0:
                clip_start = time.perf_counter()
                clip_coef = self.clip_grads_(max_grad_norm, use_metric=False, use_lora_norm=False)
                self._runtime_stats["clip_time_s"] = float(time.perf_counter() - clip_start)
                self._runtime_stats["clip_coef"] = float(clip_coef)
                self._runtime_stats["clip_total_norm"] = float(self._last_clip_total_norm)
                self._runtime_stats["clip_active"] = int(clip_coef < 1.0)
            perform_amortized = self._should_perform_amortized(group, step_val)
            use_preconditioner = self._should_use_preconditioner(group, step_val)

            self._step_lora_modules(
                lr_step=lr,
                clip_coef=clip_coef,
                step_val=step_val,
                perform_amortized=perform_amortized,
                use_preconditioner=use_preconditioner,
            )

            self._apply_other_parameter_updates(group=group)

            return loss
        finally:
            self._clear_no_lora_autograd_bridge_grads()

    def _accumulate_raw_metric_stats(
        self,
        weight_in: torch.Tensor,
        weight_out: torch.Tensor,
        input: torch.Tensor,
        grad_output: torch.Tensor,
        *,
        step_val: int,
        refresh_lowrank_factor: bool = True,
        reduce_distributed: bool = True,
    ) -> None:
        """Accumulate EMA raw metric statistics for dense/diagonal/low-rank variants."""
        group = self.param_groups[0]
        _, beta2 = group["betas"]
        if group["beta2_warmup"]:
            beta2 = min(beta2, 1 - 1 / (step_val + 1))
        batch_size = input.shape[0]
        avg_factor = 1.0 / batch_size if group["loss_reduction"] == "sum" else batch_size

        if group["metric_type"] == "dense":
            stat_start = time.perf_counter()
            metric_in = self.state[weight_in]["metric"]
            metric_out = self.state[weight_out]["metric"]

            if group["kfac_metric"]:
                input_avg_factor = 1.0 / batch_size
                GtG = input.T @ input
                GGt = grad_output.T @ grad_output
            else:
                input_avg_factor = avg_factor
                GtG = input.T @ (grad_output @ grad_output.T) @ input
                GGt = grad_output.T @ (input @ input.T) @ grad_output
            metric_in.mul_(beta2).add_(GtG, alpha=(1.0 - beta2) * input_avg_factor)
            metric_out.mul_(beta2).add_(GGt, alpha=(1.0 - beta2) * avg_factor)
            if reduce_distributed and dist.is_initialized():
                distributed_mean_reduce_(metric_in)
                distributed_mean_reduce_(metric_out)
            self._runtime_stats["metric_stat_time_s"] += float(time.perf_counter() - stat_start)

        elif group["metric_type"] == "diagonal":
            stat_start = time.perf_counter()
            pstate_in = self.state[weight_in]
            pstate_out = self.state[weight_out]
            metric_in = pstate_in["metric"]
            metric_out = pstate_out["metric"]

            if group["kfac_metric"]:
                input_avg_factor = 1.0 / batch_size
                GtG = input.square().sum(0)
                GGt = grad_output.square().sum(0)
            else:
                input_avg_factor = avg_factor
                GtG = (input * ((grad_output @ grad_output.T) @ input)).sum(dim=0)
                GGt = (grad_output * ((input @ input.T) @ grad_output)).sum(dim=0)
            metric_in.mul_(beta2).add_(GtG, alpha=(1.0 - beta2) * input_avg_factor)
            metric_out.mul_(beta2).add_(GGt, alpha=(1.0 - beta2) * avg_factor)
            if reduce_distributed and dist.is_initialized():
                distributed_mean_reduce_(metric_in)
                distributed_mean_reduce_(metric_out)
            self._runtime_stats["metric_stat_time_s"] += float(time.perf_counter() - stat_start)

        elif group["metric_type"] == "lowrank":
            if not group["kfac_metric"]:
                raise NotImplementedError("Low-rank metric only supports K-FAC metric.")
            pstate_in = self.state[weight_in]
            pstate_out = self.state[weight_out]
            input_stat_coefficient = (1.0 - beta2) / batch_size
            output_stat_coefficient = (1.0 - beta2) * avg_factor

            stat_start = time.perf_counter()
            self._update_lowrank_metric_diag(
                pstate=pstate_in,
                local_factor=input,
                beta2=beta2,
                stat_coefficient=input_stat_coefficient,
                reduce_distributed=reduce_distributed,
            )
            self._update_lowrank_metric_diag(
                pstate=pstate_out,
                local_factor=grad_output,
                beta2=beta2,
                stat_coefficient=output_stat_coefficient,
                reduce_distributed=reduce_distributed,
            )
            self._runtime_stats["metric_stat_time_s"] += float(time.perf_counter() - stat_start)
            if not refresh_lowrank_factor:
                return

            factor_start = time.perf_counter()
            self._update_lowrank_metric_factor_lorsum(
                pstate=pstate_in,
                local_factor=input,
                beta2=beta2,
                stat_coefficient=input_stat_coefficient,
                group=group,
            )
            self._update_lowrank_metric_factor_lorsum(
                pstate=pstate_out,
                local_factor=grad_output,
                beta2=beta2,
                stat_coefficient=output_stat_coefficient,
                group=group,
            )
            self._runtime_stats["metric_factor_time_s"] += float(time.perf_counter() - factor_start)

        else:
            raise ValueError(f"Unknown metric type: {group['metric_type']}")

    def _get_preconditioner_metrics(
        self,
        weight_in: torch.Tensor,
        weight_out: torch.Tensor,
        *,
        perform_amortized: bool,
    ) -> tuple[MetricLike, MetricLike]:
        """Return transformed preconditioner metrics, reusing cache when cadence allows."""
        group = self.param_groups[0]
        if group["metric_type"] == "dense":
            transform_start = time.perf_counter()
            pstate_in = self.state[weight_in]
            pstate_out = self.state[weight_out]
            cache_in = pstate_in.get("metric_transformed")
            cache_out = pstate_out.get("metric_transformed")
            if not perform_amortized and cache_in is not None and cache_out is not None:
                self._runtime_stats["metric_skipped"] += 1
                return cache_in, cache_out
            metric_in = pstate_in["metric"]
            metric_out = pstate_out["metric"]
            try:
                eye_in = torch.eye(metric_in.shape[0]).to(metric_in)
                eye_out = torch.eye(metric_out.shape[0]).to(metric_out)
                metric_in_t = metric_in.add(eye_in, alpha=group["damping"])
                metric_out_t = metric_out.add(eye_out, alpha=group["damping"])
                metric_power = group["metric_power"]
                metric_in_t = _apply_matrix_metric_power(metric_in_t, metric_power)
                metric_out_t = _apply_matrix_metric_power(metric_out_t, metric_power)
            except Exception:
                self._metric_refresh_failures += 1
                if cache_in is not None and cache_out is not None:
                    if self._metric_refresh_failures <= group["num_tolerated_failed_metric_refreshes"]:
                        self._runtime_stats["metric_skipped"] += 1
                        return cache_in, cache_out
                raise
            pstate_in["metric_transformed"] = metric_in_t
            pstate_out["metric_transformed"] = metric_out_t
            self._metric_refresh_failures = 0
            self._runtime_stats["metric_refresh"] += 1
            self._runtime_stats["metric_transform_time_s"] += float(time.perf_counter() - transform_start)
            return metric_in_t, metric_out_t

        if group["metric_type"] == "diagonal":
            transform_start = time.perf_counter()
            pstate_in = self.state[weight_in]
            pstate_out = self.state[weight_out]
            metric_in = pstate_in["metric"]
            metric_out = pstate_out["metric"]
            metric_in_work = self._ensure_state_tensor(
                pstate_in,
                "metric_work",
                shape=tuple(metric_in.shape),
                device=metric_in.device,
                dtype=metric_in.dtype,
            )
            metric_out_work = self._ensure_state_tensor(
                pstate_out,
                "metric_work",
                shape=tuple(metric_out.shape),
                device=metric_out.device,
                dtype=metric_out.dtype,
            )
            if not perform_amortized and pstate_in.get("metric_work_ready") and pstate_out.get("metric_work_ready"):
                self._runtime_stats["metric_skipped"] += 1
                return metric_in_work, metric_out_work
            metric_power = group["metric_power"]
            metric_in_work.copy_(metric_in).add_(group["damping"])
            metric_out_work.copy_(metric_out).add_(group["damping"])
            if metric_power == 0.5:
                metric_in_work.sqrt_()
                metric_out_work.sqrt_()
            elif metric_power != 1.0:
                metric_in_work.pow_(metric_power)
                metric_out_work.pow_(metric_power)
            pstate_in["metric_work_ready"] = True
            pstate_out["metric_work_ready"] = True
            self._runtime_stats["metric_refresh"] += 1
            self._runtime_stats["metric_transform_time_s"] += float(time.perf_counter() - transform_start)
            return metric_in_work, metric_out_work

        if group["metric_type"] == "lowrank":
            transform_start = time.perf_counter()
            pstate_in = self.state[weight_in]
            pstate_out = self.state[weight_out]
            cache_in = pstate_in.get("metric_transformed")
            cache_out = pstate_out.get("metric_transformed")
            if not perform_amortized and cache_in is not None and cache_out is not None:
                self._runtime_stats["metric_skipped"] += 1
                return cache_in, cache_out

            try:
                metric_in_t = DiagLowRankMetricPower(
                    pstate_in["metric_A"],
                    diag=self._lowrank_metric_diag_floor(
                        pstate_in,
                        damping=group["damping"],
                        diag_scale=group["lowrank_diag_scale"],
                    ),
                    power=group["metric_power"],
                    power_mode=group["lowrank_power_mode"],
                )
                metric_out_t = DiagLowRankMetricPower(
                    pstate_out["metric_A"],
                    diag=self._lowrank_metric_diag_floor(
                        pstate_out,
                        damping=group["damping"],
                        diag_scale=group["lowrank_diag_scale"],
                    ),
                    power=group["metric_power"],
                    power_mode=group["lowrank_power_mode"],
                )
            except Exception:
                self._metric_refresh_failures += 1
                if cache_in is not None and cache_out is not None:
                    if self._metric_refresh_failures <= group["num_tolerated_failed_metric_refreshes"]:
                        self._runtime_stats["metric_skipped"] += 1
                        return cache_in, cache_out
                raise
            pstate_in["metric_transformed"] = metric_in_t
            pstate_out["metric_transformed"] = metric_out_t
            self._metric_refresh_failures = 0
            self._runtime_stats["metric_refresh"] += 1
            self._runtime_stats["metric_transform_time_s"] += float(time.perf_counter() - transform_start)
            return metric_in_t, metric_out_t

        raise ValueError(f"Unknown metric type: {group['metric_type']}")

    def update_stats_and_get_preconditioner_metrics(
        self,
        weight_in: torch.Tensor,
        weight_out: torch.Tensor,
        input: torch.Tensor,
        grad_output: torch.Tensor,
    ) -> tuple[MetricLike, MetricLike]:
        """Legacy helper retained for tests/manual reference paths."""
        group = self.param_groups[0]
        step_val = int(group.get("step", 0))
        perform_amortized = self._should_perform_amortized(group, step_val)
        self._accumulate_raw_metric_stats(
            weight_in,
            weight_out,
            input,
            grad_output,
            step_val=step_val,
            refresh_lowrank_factor=True,
        )
        return self._get_preconditioner_metrics(
            weight_in,
            weight_out,
            perform_amortized=perform_amortized,
        )

    def update_lowrank_exp_avg(
            self,
            weight_in,
            weight_out,
            input,
            grad_output
        ):
        """Refresh low-rank momentum factors used by the normal scaled momentum mode."""

        buf_factor_in = self.state[weight_in]["momentum_factor"]
        buf_factor_out = self.state[weight_out]["momentum_factor"]
        group = self.param_groups[0]
        beta1, _ = group["betas"]

        momentum_start = time.perf_counter()
        buf_factor_in_next, buf_factor_out_next = low_rank_sum(
            factors=[
                (buf_factor_in, buf_factor_out),
                (input, grad_output.T),
            ],
            coefficients=[beta1, 1 - beta1],
            num_iters=group["lookahead_iters"],
            prox_reg=max(
                self._resolve_group_prox_reg(group, "momentum_prox_reg"),
                group["min_momentum_prox_reg"],
            ),
            output_dtype=torch.float32 if self._uses_fp32_path(group) else None,
        )
        buf_factor_in.copy_(buf_factor_in_next)
        buf_factor_out.copy_(buf_factor_out_next)
        self._runtime_stats["momentum_time_s"] += float(time.perf_counter() - momentum_start)

    def _step_lora_module_from_factors(
        self,
        *,
        name: str,
        weight_in: torch.Tensor,
        weight_out: torch.Tensor,
        input: torch.Tensor,
        grad_output: torch.Tensor,
        clip_coef: float,
        step_val: int,
        perform_amortized: bool,
        use_preconditioner: bool,
    ) -> None:
        """Execute one module update: stage factors, update/refresh metrics, then apply."""
        group = self.param_groups[0]
        staged_factors = self._prepare_step_factors(
            group=group,
            weight_in=weight_in,
            weight_out=weight_out,
            input=input,
            grad_output=grad_output,
            clip_coef=clip_coef,
        )
        input = staged_factors.input
        grad_output = staged_factors.grad_output

        metric_start = time.perf_counter()
        self._accumulate_raw_metric_stats(
            weight_in,
            weight_out,
            input,
            grad_output,
            step_val=step_val,
            refresh_lowrank_factor=perform_amortized,
        )

        if not use_preconditioner:
            metric_in, metric_out = self._get_identity_preconditioner_metrics(
                weight_in,
                weight_out
            )
        else:
            metric_in, metric_out = self._get_preconditioner_metrics(
                weight_in,
                weight_out,
                perform_amortized=perform_amortized,
            )
        self._runtime_stats["metric_time_s"] += float(time.perf_counter() - metric_start)

        projection_start = time.perf_counter()
        self._apply_scaled_update(
            weight_in=weight_in,
            weight_out=weight_out,
            input=input,
            grad_output=grad_output,
            metric_in=metric_in,
            metric_out=metric_out,
            beta1=group["betas"][0],
            lr_step=group["lr"],
        )
        self._runtime_stats["projection_time_s"] += float(time.perf_counter() - projection_start)

    def _apply_scaled_update(
        self,
        *,
        weight_in: torch.Tensor,
        weight_out: torch.Tensor,
        input: torch.Tensor | None,
        grad_output: torch.Tensor | None,
        metric_in: MetricLike,
        metric_out: MetricLike,
        beta1: float,
        lr_step: float,
        precontracted_grads: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        """Apply scaled PSI-LoRA parameter update for the configured momentum mode."""
        group = self.param_groups[0]
        prox_reg = self._resolve_group_prox_reg(group, "update_prox_reg")
        prox_reg = max(prox_reg, self.defaults["min_update_prox_reg"])

        if precontracted_grads is not None:
            raw_proj_in, raw_proj_out = precontracted_grads
            projection_solve_start = time.perf_counter()
            weight_in_t, weight_out_t = scaled_low_rank_sum_from_precontracted(
                weight_in=weight_in,
                weight_out=weight_out,
                raw_proj_in=raw_proj_in,
                raw_proj_out=raw_proj_out,
                metric_in=metric_in,
                metric_out=metric_out,
                gradient_coefficient=-lr_step * (1.0 - beta1),
                prox_reg=prox_reg,
            )
            self._runtime_stats["projection_solve_time_s"] += float(time.perf_counter() - projection_solve_start)
            copy_update_and_maybe_shrink_(
                weight_in,
                weight_out,
                weight_in_t,
                weight_out_t,
                metric_in=metric_in,
                metric_out=metric_out,
                shrinkage_type=self.defaults["quartic_kernel"],
                shrinkage_kwargs=self.defaults.get("quartic_kernel_kwargs", {}),
            )
            return

        assert input is not None and grad_output is not None

        # XXX: broken implementation retained for reference
        if group["scaled_momentum_mode"] == "fista":
            pstate_in = self.state[weight_in]
            pstate_out = self.state[weight_out]
            prev_initialized = bool(pstate_in.get("prev_initialized", False))
            prev_in = self._ensure_state_tensor(
                pstate_in,
                "prev",
                shape=tuple(weight_in.shape),
                device=weight_in.device,
                dtype=weight_in.dtype,
            )
            prev_out = self._ensure_state_tensor(
                pstate_out,
                "prev",
                shape=tuple(weight_out.shape),
                device=weight_out.device,
                dtype=weight_out.dtype,
            )
            if not prev_initialized:
                prev_in.copy_(weight_in)
                prev_out.copy_(weight_out)
                pstate_in["prev_initialized"] = True

            weight_in_proj, weight_out_proj = scaled_low_rank_sum(
                factors=[
                    (weight_in, weight_out),
                    (input, grad_output.T),
                ],
                coefficients=[1.0, -lr_step],
                metrics=(metric_in, metric_out),
                num_iters=self.defaults["lookahead_iters"],
                prox_reg=prox_reg,
            )

            weight_in_heavyball, weight_out_heavyball = low_rank_sum(
                factors=(
                    (weight_in_proj, weight_out_proj),
                    (prev_in, prev_out),
                ),
                coefficients=(1.0 + beta1, -beta1),
                num_iters=self.defaults["lookahead_iters"],
                prox_reg=prox_reg,
            )

            prev_in.copy_(weight_in_proj)
            prev_out.copy_(weight_out_proj)
            weight_in.copy_(weight_in_heavyball)
            weight_out.copy_(weight_out_heavyball)
            return

        if group["scaled_momentum_mode"] == "naive":
            pstate_in = self.state[weight_in]
            pstate_out = self.state[weight_out]
            buf_in = pstate_in.get("momentum_buffer")
            if (
                buf_in is None
                or tuple(buf_in.shape) != tuple(weight_in.shape)
                or buf_in.device != weight_in.device
                or buf_in.dtype != torch.float32
            ):
                buf_in = torch.zeros_like(weight_in, dtype=torch.float32)
                pstate_in["momentum_buffer"] = buf_in
            buf_out = pstate_out.get("momentum_buffer")
            if (
                buf_out is None
                or tuple(buf_out.shape) != tuple(weight_out.shape)
                or buf_out.device != weight_out.device
                or buf_out.dtype != torch.float32
            ):
                buf_out = torch.zeros_like(weight_out, dtype=torch.float32)
                pstate_out["momentum_buffer"] = buf_out

            weight_in_work = weight_in.detach().to(dtype=torch.float32)
            weight_out_work = weight_out.detach().to(dtype=torch.float32)
            grad_in = (grad_output @ weight_out_work).T @ input
            grad_out = grad_output.T @ (input @ weight_in_work.T)
            distributed_mean_reduce_(grad_in)
            distributed_mean_reduce_(grad_out)

            metric_in = _prepare_metric(metric_in)
            metric_out = _prepare_metric(metric_out)
            grad_in = _metric_solve_right(metric_in, grad_in)
            grad_out = _metric_solve_left(metric_out, grad_out)

            momentum_start = time.perf_counter()
            buf_in.mul_(beta1).add_(grad_in, alpha=1.0 - beta1)
            buf_out.mul_(beta1).add_(grad_out, alpha=1.0 - beta1)
            self._runtime_stats["momentum_time_s"] += float(time.perf_counter() - momentum_start)

            # Take momentum in preconditioned gradient space,
            # then apply the dense proximal solve on the LoRA factors.
            projection_solve_start = time.perf_counter()
            eye = torch.eye(weight_in_work.shape[0], device=weight_in.device, dtype=torch.float32)

            scaled_weight_out = _metric_mul_left(metric_out, weight_out_work)
            gram_out = weight_out_work.T @ scaled_weight_out
            pivot_in = gram_out @ weight_in_work
            pivot_in.add_(weight_in_work, alpha=prox_reg)
            pivot_in.add_(buf_in, alpha=-lr_step)
            next_in = torch.linalg.solve(gram_out + eye.mul(prox_reg), pivot_in)

            scaled_weight_in = _metric_mul_right(metric_in, weight_in_work)
            gram_in = weight_in_work @ scaled_weight_in.T
            pivot_out = weight_out_work @ gram_in
            pivot_out.add_(weight_out_work, alpha=prox_reg)
            pivot_out.add_(buf_out, alpha=-lr_step)
            next_out = torch.linalg.solve(gram_in + eye.mul(prox_reg), pivot_out.T).T

            self._runtime_stats["projection_solve_time_s"] += float(time.perf_counter() - projection_solve_start)
            weight_in.copy_(next_in.to(dtype=weight_in.dtype))
            weight_out.copy_(next_out.to(dtype=weight_out.dtype))
            return

        factors = [
            (weight_in, weight_out),
            (input, grad_output.T),
        ]
        coefficients = [1.0, -lr_step * (1.0 - beta1)]
        if beta1 > 0.0:
            factors.append(
                (
                    self.state[weight_in]["momentum_factor"],
                    self.state[weight_out]["momentum_factor"],
                )
            )
            coefficients.append(-lr_step * beta1)
        projection_solve_start = time.perf_counter()
        if self._should_compile_projection(
            group=group,
            weight_in=weight_in,
            metric_in=metric_in,
            metric_out=metric_out,
            beta1=beta1,
        ):
            gradient_coefficient, prox_reg_tensor = self._compiled_projection_scalars(
                device=weight_in.device,
                gradient_coefficient=coefficients[1],
                prox_reg=prox_reg,
            )
            weight_in_t, weight_out_t = compiled_scaled_low_rank_sum_diagonal_two_factor(
                weight_in,
                weight_out,
                input,
                grad_output,
                metric_in,
                metric_out,
                gradient_coefficient,
                prox_reg_tensor,
                self.defaults["lookahead_iters"] > 0,
            )
        else:
            weight_in_t, weight_out_t = scaled_low_rank_sum(
                factors=factors,
                coefficients=coefficients,
                metrics=(metric_in, metric_out),
                num_iters=self.defaults["lookahead_iters"],
                prox_reg=prox_reg,
            )
        self._runtime_stats["projection_solve_time_s"] += float(time.perf_counter() - projection_solve_start)

        copy_update_and_maybe_shrink_(
            weight_in, weight_out, weight_in_t, weight_out_t,
            metric_in=metric_in, metric_out=metric_out,
            shrinkage_type=self.defaults["quartic_kernel"],
            shrinkage_kwargs=self.defaults.get("quartic_kernel_kwargs", {}),
        )

        if beta1 > 0.0:
            self.update_lowrank_exp_avg(weight_in, weight_out, input, grad_output)
