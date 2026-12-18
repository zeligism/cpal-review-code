import logging
from dataclasses import dataclass

import torch

from ..utils import (
    gram_quartic_shrinkage_,
    scalar_quartic_shrinkage_,
    sqrtm_newton_schulz,
)


logger = logging.getLogger(__name__)
logger.level = logging.DEBUG

PSILORA_MODULE_KEY = "_psilora_key"


@dataclass(frozen=True)
class PreparedStepFactors:
    """Staged factors consumed by scaled optimizer update kernels."""

    input: torch.Tensor
    grad_output: torch.Tensor


class TensorWorkspace:
    """Reusable tensor staging/ensure helper for optimizer runtime buffers."""

    def __init__(self, scratch_buffers: dict[str, torch.Tensor]) -> None:
        self._scratch_buffers = scratch_buffers

    def stage_fp32(
        self,
        *,
        key: str,
        source: torch.Tensor,
        target_device: torch.device,
        scale: float = 1.0,
    ) -> torch.Tensor:
        if source.device != target_device:
            source = source.to(device=target_device)
        work_flat = ensure_flat_buffer(
            self._scratch_buffers,
            key,
            device=target_device,
            dtype=torch.float32,
            min_numel=source.numel(),
        )
        work = work_flat[: source.numel()].view_as(source)
        work.copy_(source)
        if scale != 1.0:
            work.mul_(scale)
        return work

    @staticmethod
    def ensure_state(
        pstate: dict,
        key: str,
        *,
        shape: tuple[int, ...],
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        return ensure_state_tensor(
            pstate,
            key,
            shape=shape,
            device=device,
            dtype=dtype,
        )

    @staticmethod
    def ensure_pstate_dtype_device(
        pstate: dict,
        key: str,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        tensor = pstate.get(key)
        if tensor is None:
            return None
        if tensor_needs_refresh(
            tensor,
            device=device,
            dtype=dtype,
        ):
            tensor = tensor.to(device=device, dtype=dtype)
            pstate[key] = tensor
        return tensor


def tensor_needs_refresh(
    tensor: torch.Tensor | None,
    *,
    shape: tuple[int, ...] | None = None,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
    min_numel: int | None = None,
) -> bool:
    if tensor is None:
        return True
    if shape is not None and tuple(tensor.shape) != tuple(shape):
        return True
    if device is not None and tensor.device != device:
        return True
    if dtype is not None and tensor.dtype != dtype:
        return True
    if min_numel is not None and tensor.numel() < min_numel:
        return True
    return False


def ensure_state_tensor(
    pstate: dict,
    key: str,
    *,
    shape: tuple[int, ...],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    tensor = pstate.get(key)
    if tensor_needs_refresh(
        tensor,
        shape=shape,
        device=device,
        dtype=dtype,
    ):
        tensor = torch.empty(shape, device=device, dtype=dtype)
        pstate[key] = tensor
    return tensor


def ensure_flat_buffer(
    container: dict,
    key: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
    min_numel: int,
) -> torch.Tensor:
    tensor = container.get(key)
    if tensor_needs_refresh(
        tensor,
        device=device,
        dtype=dtype,
        min_numel=min_numel,
    ):
        tensor = torch.empty(min_numel, device=device, dtype=dtype)
        container[key] = tensor
    return tensor


def ensure_attr_flat_buffer(
    owner: object,
    attr_name: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
    min_numel: int,
) -> torch.Tensor:
    tensor = getattr(owner, attr_name, None)
    if tensor_needs_refresh(
        tensor,
        device=device,
        dtype=dtype,
        min_numel=min_numel,
    ):
        tensor = torch.empty(min_numel, device=device, dtype=dtype)
        setattr(owner, attr_name, tensor)
    return tensor


def resolve_rank_budget(
    *,
    base_rank: int,
    rank_multiplier: float,
    min_rank: int = 1,
) -> int:
    if rank_multiplier <= 0:
        raise ValueError(f"rank_multiplier must be > 0, got {rank_multiplier}.")

    resolved = int(round(base_rank * rank_multiplier))
    if resolved < min_rank:
        return min_rank
    return resolved


def _apply_matrix_metric_power(metric: torch.Tensor, power: float) -> torch.Tensor:
    if power == 1.0:
        return metric
    if power == 0.5:
        return sqrtm_newton_schulz(metric)
    metric_sym = 0.5 * (metric + metric.T)
    eigenvalues, eigenvectors = torch.linalg.eigh(metric_sym)
    eigenvalues = eigenvalues.clamp_min(1e-12).pow(power)
    return (eigenvectors * eigenvalues.unsqueeze(0)) @ eigenvectors.T


def copy_update_and_maybe_shrink_(
    weight_in,
    weight_out,
    weight_in_t,
    weight_out_t,
    metric_in=None,
    metric_out=None,
    shrinkage_type="none",
    shrinkage_kwargs=None,
):
    # TODO: this function's design is ugly, need to pretty it up
    if shrinkage_kwargs is None:
        shrinkage_kwargs = {}
    metrics = None
    if metric_in is not None and metric_out is not None:
        metrics = (metric_in, metric_out)
    if shrinkage_type == "none":
        weight_in.copy_(weight_in_t)
        weight_out.copy_(weight_out_t)
        return 1
    if metrics is not None:
        metrics = tuple(
            metric.to_dense() if hasattr(metric, "to_dense") else metric
            for metric in metrics
        )
    if shrinkage_type == "scalar":
        return scalar_quartic_shrinkage_(
            (weight_in, weight_out),
            (weight_in_t, weight_out_t),
            metrics=metrics,
            **shrinkage_kwargs,
        )
    elif shrinkage_type == "gram":
        return gram_quartic_shrinkage_(
            (weight_in, weight_out),
            (weight_in_t, weight_out_t),
            metrics=metrics,
            **shrinkage_kwargs,
        )
    else:
        raise ValueError(f"Unknown update type: {shrinkage_type}")


def resolve_prox_reg(
    *,
    prox_reg: float | None,
    default: float,
    owner: str | None = None,
) -> float:
    del owner
    if prox_reg is None:
        return float(default)
    return float(prox_reg)
