
from dataclasses import dataclass
import logging

import torch


SVD_PROJECTION_BACKEND_CHOICES = ("full", "randomized", "lanczos")


@dataclass(frozen=True)
class SVDProjectionConfig:
    backend: str = "full"
    singular_value_power: float = 0.5
    randomized_oversample: int = 8
    randomized_niter: int = 2
    lanczos_maxiter: int = 20
    lanczos_tol: float = 1e-5
    fallback_to_full: bool = True

    def __post_init__(self) -> None:
        if self.backend not in SVD_PROJECTION_BACKEND_CHOICES:
            raise ValueError(
                f"Unsupported SVD projection backend '{self.backend}'. "
                f"Expected one of: {', '.join(SVD_PROJECTION_BACKEND_CHOICES)}."
            )
        if not (0.0 <= self.singular_value_power <= 1.0):
            raise ValueError("`singular_value_power` must be in [0, 1].")
        if self.randomized_oversample < 0:
            raise ValueError("`randomized_oversample` must be >= 0.")
        if self.randomized_niter < 0:
            raise ValueError("`randomized_niter` must be >= 0.")
        if self.lanczos_maxiter <= 0:
            raise ValueError("`lanczos_maxiter` must be > 0.")
        if self.lanczos_tol <= 0.0:
            raise ValueError("`lanczos_tol` must be > 0.")


@dataclass(frozen=True)
class SVDProjectionResult:
    lora_A: torch.Tensor
    lora_B: torch.Tensor
    projected_weight: torch.Tensor
    effective_rank: int
    backend_used: str
    fallback_used: bool


def _sort_spectral_factors(
    U: torch.Tensor,
    S: torch.Tensor,
    Vh: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if S.numel() <= 1:
        return U, S, Vh
    order = torch.argsort(S, descending=True)
    return U[:, order], S[order], Vh[order, :]


def _full_svd(weight: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del rank
    U, S, Vh = torch.linalg.svd(weight, full_matrices=False)
    return U, S, Vh


def _randomized_svd(weight: torch.Tensor, rank: int, *, oversample: int, niter: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_rank = min(weight.shape)
    q = min(max_rank, max(rank + oversample, rank))
    U, S, V = torch.svd_lowrank(weight, q=q, niter=niter)
    Vh = V.transpose(0, 1)
    return _sort_spectral_factors(U, S, Vh)


def _lanczos_svd(weight: torch.Tensor, rank: int, *, maxiter: int, tol: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not hasattr(torch, "lobpcg"):
        raise RuntimeError("`torch.lobpcg` is unavailable in this PyTorch build.")

    m, n = weight.shape
    k = min(rank, m, n)
    if k <= 0:
        raise ValueError(f"`rank` must be positive. Received: {rank}")

    if min(m, n) < 3 * k:
        raise ValueError(
            f"Lanczos SVD is not applicable for shape {tuple(weight.shape)} and rank {k}: "
            f"min(dim) must be >= 3 * rank."
        )

    eps = torch.finfo(weight.dtype).eps
    if m <= n:
        gram = weight @ weight.transpose(0, 1)
        evals, U = torch.lobpcg(gram, k=k, largest=True, niter=maxiter, tol=tol)
        evals = evals.clamp_min(0.0)
        S = torch.sqrt(evals)
        inv_s = torch.where(S > eps, S.reciprocal(), torch.zeros_like(S))
        Vh = (U.transpose(0, 1) @ weight) * inv_s.unsqueeze(1)
        return _sort_spectral_factors(U, S, Vh)
    else:
        gram = weight.transpose(0, 1) @ weight
        evals, V = torch.lobpcg(gram, k=k, largest=True, niter=maxiter, tol=tol)
        evals = evals.clamp_min(0.0)
        S = torch.sqrt(evals)
        inv_s = torch.where(S > eps, S.reciprocal(), torch.zeros_like(S))
        U = (weight @ V) * inv_s.unsqueeze(0)
        Vh = V.transpose(0, 1)
        return _sort_spectral_factors(U, S, Vh)


def _compute_backend_svd(weight: torch.Tensor, rank: int, *, config: SVDProjectionConfig) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    backend = config.backend
    if backend == "full":
        return _full_svd(weight, rank)
    if backend == "randomized":
        return _randomized_svd(
            weight,
            rank,
            oversample=config.randomized_oversample,
            niter=config.randomized_niter,
        )
    if backend == "lanczos":
        return _lanczos_svd(
            weight,
            rank,
            maxiter=config.lanczos_maxiter,
            tol=config.lanczos_tol,
        )
    raise ValueError(f"Unsupported backend '{backend}'.")


def factorize_low_rank_weight(
    weight: torch.Tensor,
    rank: int,
    *,
    config: SVDProjectionConfig,
    threshold: float | None = None,
    logger: logging.Logger | None = None,
) -> SVDProjectionResult:
    if weight.ndim != 2:
        raise ValueError(f"`weight` must be rank-2. Received shape: {tuple(weight.shape)}")
    if rank <= 0:
        raise ValueError(f"`rank` must be positive. Received: {rank}")

    compute_dtype = torch.float32 if weight.dtype in {torch.float16, torch.bfloat16} else weight.dtype
    weight_compute = weight.to(dtype=compute_dtype)
    requested_rank = min(rank, min(weight_compute.shape))

    backend_used = config.backend
    fallback_used = False
    try:
        U, S, Vh = _compute_backend_svd(weight_compute, requested_rank, config=config)
    except Exception as err:
        if config.backend == "full" or not config.fallback_to_full:
            raise
        if logger is not None:
            logger.warning(
                "SVD projection backend '%s' failed (%s); falling back to exact full SVD.",
                config.backend,
                err,
            )
        U, S, Vh = _full_svd(weight_compute, requested_rank)
        backend_used = "full"
        fallback_used = True

    if threshold is not None:
        singular_values = S.sub(float(threshold)).clamp_min(0.0)
        effective_rank = max(1, int((singular_values > 0).sum().item()))
    else:
        singular_values = S
        effective_rank = requested_rank

    effective_rank = min(effective_rank, singular_values.shape[0])

    U_r = U[:, :effective_rank]
    S_r = singular_values[:effective_rank]
    Vh_r = Vh[:effective_rank, :]

    sv_power = float(config.singular_value_power)
    left_scale = S_r.pow(sv_power)
    right_scale = S_r.pow(1.0 - sv_power)

    lora_B = U_r * left_scale.unsqueeze(0)
    lora_A = right_scale.unsqueeze(1) * Vh_r
    projected_weight = lora_B @ lora_A

    return SVDProjectionResult(
        lora_A=lora_A,
        lora_B=lora_B,
        projected_weight=projected_weight,
        effective_rank=effective_rank,
        backend_used=backend_used,
        fallback_used=fallback_used,
    )
