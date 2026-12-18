import torch
import torch.distributed as dist

_PRINTED_MSGS = set()

LORSUM_DTYPE = torch.float32


def _to_dtype(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == LORSUM_DTYPE:
        return t
    return t.to(dtype=LORSUM_DTYPE)


def distributed_mean_reduce_(tensor: torch.Tensor) -> torch.Tensor:
    """In-place distributed mean that works across backends (e.g. Gloo, NCCL)."""
    if not (dist.is_available() and dist.is_initialized()):
        return tensor
    world_size = dist.get_world_size()
    if world_size <= 1:
        return tensor
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor.div_(float(world_size))
    return tensor


def distributed_mean_reduce_packed_(
    tensors: list[torch.Tensor],
    *,
    flat_buffer: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Pack 1D/ND FP32 tensors into one contiguous buffer, mean-all-reduce once, and unpack."""
    if not tensors:
        return flat_buffer
    if not (dist.is_available() and dist.is_initialized()):
        return flat_buffer
    world_size = dist.get_world_size()
    if world_size <= 1:
        return flat_buffer

    total_numel = sum(int(t.numel()) for t in tensors)
    if total_numel == 0:
        return flat_buffer

    ref = tensors[0]
    if (
        flat_buffer is None
        or flat_buffer.ndim != 1
        or int(flat_buffer.numel()) < total_numel
        or flat_buffer.device != ref.device
        or flat_buffer.dtype != LORSUM_DTYPE
    ):
        flat_buffer = torch.empty(total_numel, device=ref.device, dtype=LORSUM_DTYPE)

    active_flat = flat_buffer[:total_numel]
    offset = 0
    for tensor in tensors:
        next_offset = offset + int(tensor.numel())
        active_flat[offset:next_offset].copy_(tensor.reshape(-1))
        offset = next_offset

    distributed_mean_reduce_(active_flat)

    offset = 0
    for tensor in tensors:
        next_offset = offset + int(tensor.numel())
        tensor.copy_(active_flat[offset:next_offset].view_as(tensor))
        offset = next_offset

    return flat_buffer


def safe_inv(matrix, eps=1e-8):
    try:
        matrix_inv = torch.linalg.inv(matrix)
    except torch._C._LinAlgError:
        global _PRINTED_MSGS
        from logging import warning
        warning_msg = "Error inverting matrix!!!"
        if warning_msg not in _PRINTED_MSGS:
            warning(warning_msg)
            _PRINTED_MSGS.add(warning_msg)
        # resort to identity when inverse fails
        matrix_inv = torch.eye(matrix.shape[0], dtype=LORSUM_DTYPE, device=matrix.device).to(matrix)

    return matrix_inv


def _solve(A: torch.Tensor, B: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    n = A.shape[-1]
    I = torch.eye(n).to(A)
    L, info = torch.linalg.cholesky_ex(A + I.mul(eps))
    if int(info) == 0:
        return torch.cholesky_solve(B, L)
    # Fallback
    return torch.linalg.solve(A, B)


def _solve_spd(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    ridge: float = 0.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Regularize and solve a fresh PSD system without synchronizing on CUDA status."""
    A.diagonal().add_(ridge + eps)
    cholesky, _ = torch.linalg.cholesky_ex(
        A,
        check_errors=False,
    )
    return torch.cholesky_solve(B, cholesky)


def _solve_sqrt(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return _solve(sqrtm_newton_schulz(A), B)


def row_gram_low_rank_factorization(
    factor: torch.Tensor,
    *,
    eps: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return eigenvalues, right singular vectors, and compressed rows via a small Gram.

    For a row factor ``F`` with shape ``(rows, dim)``, this computes the
    nonzero spectral components of ``F.T @ F`` without running an SVD on
    ``F``. It uses the smaller of the row and column Grams so token-heavy
    factors do not build a huge ``rows x rows`` matrix. The returned
    compressed rows equal ``diag(S) @ Vh`` from the SVD of ``F`` and can be
    truncated directly.
    """
    if factor.ndim != 2:
        raise ValueError(f"`factor` must be 2D, got shape {tuple(factor.shape)}.")
    if factor.numel() == 0:
        empty_values = torch.empty(0, device=factor.device, dtype=factor.dtype)
        empty_vh = torch.empty(0, factor.shape[1], device=factor.device, dtype=factor.dtype)
        return empty_values, empty_vh, empty_vh

    factor = _to_dtype(factor)
    rows, dim = factor.shape
    if rows <= dim:
        row_gram = factor @ factor.T
        row_gram = 0.5 * (row_gram + row_gram.T)
        eigenvalues, row_basis = torch.linalg.eigh(row_gram)
        order = torch.argsort(eigenvalues, descending=True)
        eigenvalues = eigenvalues[order].clamp_min(0.0)
        row_basis = row_basis[:, order]
        keep = eigenvalues > eps
        if not bool(keep.any()):
            empty_values = torch.empty(0, device=factor.device, dtype=factor.dtype)
            empty_vh = torch.empty(0, dim, device=factor.device, dtype=factor.dtype)
            return empty_values, empty_vh, empty_vh

        eigenvalues = eigenvalues[keep]
        row_basis = row_basis[:, keep]
        compressed_rows = row_basis.T @ factor
        singular_values = eigenvalues.sqrt().clamp_min(eps ** 0.5)
        vh = compressed_rows / singular_values.view(-1, 1)
        return eigenvalues, vh, compressed_rows
    else:
        column_gram = factor.T @ factor
        column_gram = 0.5 * (column_gram + column_gram.T)
        eigenvalues, column_basis = torch.linalg.eigh(column_gram)
        order = torch.argsort(eigenvalues, descending=True)
        eigenvalues = eigenvalues[order].clamp_min(0.0)
        column_basis = column_basis[:, order]
        keep = eigenvalues > eps
        if not bool(keep.any()):
            empty_values = torch.empty(0, device=factor.device, dtype=factor.dtype)
            empty_vh = torch.empty(0, dim, device=factor.device, dtype=factor.dtype)
            return empty_values, empty_vh, empty_vh

        eigenvalues = eigenvalues[keep]
        column_basis = column_basis[:, keep]
        singular_values = eigenvalues.sqrt().clamp_min(eps ** 0.5)
        vh = column_basis.T
        compressed_rows = singular_values.view(-1, 1) * vh
        return eigenvalues, vh, compressed_rows


class DiagLowRankMetricPower:
    """Diagonal-floor plus low-rank metric power without dense materialization.

    ``power_mode="whitened"`` represents the approximate
    transformed metric ``D ** (p/2) @ (I + Z.T @ Z) ** p @ D ** (p/2)``,
    where ``Z = C @ D ** (-1/2)`` and the raw metric is ``D + C.T @ C``.
    The default ``power_mode="additive"`` uses the non-whitened approximation
    ``D ** p + (C.T @ C) ** p`` with a Woodbury inverse.
    """

    POWER_MODES = ("whitened", "additive")

    def __init__(
        self,
        factor: torch.Tensor,
        *,
        diag: torch.Tensor,
        power: float,
        power_mode: str = "additive",
        eps: float = 1e-12,
    ) -> None:
        if factor.ndim != 2:
            raise ValueError(f"`factor` must be 2D, got shape {tuple(factor.shape)}.")
        if diag.ndim != 1:
            raise ValueError(f"`diag` must be 1D, got shape {tuple(diag.shape)}.")
        if factor.shape[1] != diag.shape[0]:
            raise ValueError(
                f"Metric dimension mismatch: factor dim {factor.shape[1]} vs diag dim {diag.shape[0]}."
            )
        if not (0.0 <= float(power) <= 1.0):
            raise ValueError(f"`power` must be between 0 and 1, got {power}.")
        if power_mode not in self.POWER_MODES:
            raise ValueError(f"`power_mode` must be one of {self.POWER_MODES}, got {power_mode!r}.")

        self.factor = _to_dtype(factor.detach()).clone().contiguous()
        self.diag = _to_dtype(diag.detach()).clone().contiguous()
        self.power = float(power)
        self.power_mode = str(power_mode)
        self.eps = float(eps)
        self.dimension = int(self.diag.shape[0])

        if self.power > 0.0 and bool((self.diag <= 0.0).any()):
            raise ValueError("Diagonal-floor low-rank metric powers require positive diagonal entries.")

        if self.power == 0.0:
            diag_ones = torch.ones_like(self.diag)
            self._diag_half = diag_ones
            self._diag_inv_half = diag_ones
            self._diag_power = diag_ones
            self._diag_inv_power = diag_ones
        else:
            half_power = 0.5 * self.power
            self._diag_half = self.diag.pow(half_power)
            self._diag_inv_half = self.diag.pow(-half_power)
            self._diag_power = self.diag.pow(self.power)
            self._diag_inv_power = self.diag.pow(-self.power)

        if self.power == 0.0 or self.factor.numel() == 0:
            self._eigenvalues = torch.empty(0, device=self.diag.device, dtype=self.diag.dtype)
            self._vh = torch.empty(0, self.dimension, device=self.diag.device, dtype=self.diag.dtype)
        else:
            if self.power_mode == "whitened":
                spectral_factor = self.factor * self.diag.rsqrt().view(1, -1)
            else:
                spectral_factor = self.factor
            self._eigenvalues, self._vh, _ = row_gram_low_rank_factorization(
                spectral_factor,
                eps=self.eps,
            )

        self._correction = self._correction_terms(inverse=False)
        self._inv_correction = self._correction_terms(inverse=True)
        self._woodbury_matrix = self._build_woodbury_matrix()
        self._woodbury_cholesky = self._factor_woodbury_matrix()

    @property
    def shape(self) -> tuple[int, int]:
        return (self.dimension, self.dimension)

    @property
    def ndim(self) -> int:
        return 2

    @property
    def device(self) -> torch.device:
        return self.diag.device

    @property
    def dtype(self) -> torch.dtype:
        return self.diag.dtype

    def _correction_terms(self, *, inverse: bool) -> torch.Tensor:
        if self.power == 0.0 or self._eigenvalues.numel() == 0:
            return torch.empty(0, device=self.diag.device, dtype=self.diag.dtype)
        if self.power_mode == "whitened":
            exponent = -self.power if inverse else self.power
            return self._eigenvalues.add(1.0).pow(exponent).sub(1.0)
        if inverse:
            return torch.empty(0, device=self.diag.device, dtype=self.diag.dtype)
        return self._eigenvalues.pow(self.power)

    def _build_woodbury_matrix(self) -> torch.Tensor:
        if self.power_mode != "additive" or self.power == 0.0 or self._eigenvalues.numel() == 0:
            return torch.empty(0, 0, device=self.diag.device, dtype=self.diag.dtype)
        lowrank_power_inv = self._eigenvalues.pow(-self.power)
        middle = torch.diag(lowrank_power_inv)
        middle = middle.add((self._vh * self._diag_inv_power.view(1, -1)) @ self._vh.T)
        return middle

    def _factor_woodbury_matrix(self, eps: float = 1e-6) -> torch.Tensor:
        if self._woodbury_matrix.numel() == 0:
            return torch.empty(0, 0, device=self.diag.device, dtype=self.diag.dtype)
        I = torch.eye(
            self._woodbury_matrix.shape[0],
            device=self.diag.device,
            dtype=self.diag.dtype,
        )
        chol, info = torch.linalg.cholesky_ex(self._woodbury_matrix + I.mul(eps))
        if int(info) == 0:
            return chol
        return torch.empty(0, 0, device=self.diag.device, dtype=self.diag.dtype)

    def _solve_woodbury(self, rhs: torch.Tensor) -> torch.Tensor:
        if self._woodbury_cholesky.numel() > 0:
            return torch.cholesky_solve(rhs, self._woodbury_cholesky)
        return _solve(self._woodbury_matrix, rhs)

    def _apply_whitened_rows(self, rows: torch.Tensor, correction: torch.Tensor) -> torch.Tensor:
        if correction.numel() == 0:
            return rows
        projected = rows @ self._vh.T
        return rows.add((projected * correction.view(1, -1)) @ self._vh)

    def _apply_to_rows(self, rows: torch.Tensor, *, inverse: bool) -> torch.Tensor:
        if rows.shape[-1] != self.dimension:
            raise ValueError(
                f"Metric dimension mismatch: expected trailing dim {self.dimension}, got {rows.shape[-1]}."
            )
        if self.power == 0.0:
            return rows

        if self.power_mode == "additive":
            return self._apply_additive_to_rows(rows, inverse=inverse)

        scale = self._diag_inv_half if inverse else self._diag_half
        correction = self._inv_correction if inverse else self._correction
        out = rows * scale.view(1, -1)
        out = self._apply_whitened_rows(out, correction)
        return out * scale.view(1, -1)

    def _apply_additive_to_rows(self, rows: torch.Tensor, *, inverse: bool) -> torch.Tensor:
        if not inverse:
            out = rows * self._diag_power.view(1, -1)
            if self._correction.numel() == 0:
                return out
            projected = rows @ self._vh.T
            return out.add((projected * self._correction.view(1, -1)) @ self._vh)

        out = rows * self._diag_inv_power.view(1, -1)
        if self._woodbury_matrix.numel() == 0:
            return out
        projected = out @ self._vh.T
        middle_solve = self._solve_woodbury(projected.T).T
        correction = (middle_solve @ self._vh) * self._diag_inv_power.view(1, -1)
        return out.sub(correction)

    def mul_right(self, rows: torch.Tensor) -> torch.Tensor:
        """Return ``rows @ metric``."""
        return self._apply_to_rows(rows, inverse=False)

    def solve_right(self, rows: torch.Tensor) -> torch.Tensor:
        """Return ``rows @ metric^{-1}``."""
        return self._apply_to_rows(rows, inverse=True)

    def mul_left(self, columns: torch.Tensor) -> torch.Tensor:
        """Return ``metric @ columns``."""
        return self.mul_right(columns.T).T

    def solve_left(self, columns: torch.Tensor) -> torch.Tensor:
        """Return ``metric^{-1} @ columns``."""
        return self.solve_right(columns.T).T

    def to_dense(self) -> torch.Tensor:
        """Materialize the transformed metric for tests/debug paths."""
        eye = torch.eye(self.dimension, device=self.diag.device, dtype=self.diag.dtype)
        if self.power == 0.0:
            return eye
        if self.power_mode == "additive":
            dense = torch.diag(self._diag_power)
            if self._correction.numel() == 0:
                return dense
            return dense.add((self._vh.T * self._correction.view(1, -1)) @ self._vh)
        core = eye
        if self._correction.numel() > 0:
            core = core.add((self._vh.T * self._correction.view(1, -1)) @ self._vh)
        return (self._diag_half.view(-1, 1) * core) * self._diag_half.view(1, -1)


MetricLike = torch.Tensor | DiagLowRankMetricPower


# @torch.jit.script
def sqrtm_newton_schulz(A: torch.Tensor, num_iters: int = 6, eps: float = 1e-6) -> torch.Tensor:
    # return naive_sqrtm(A)  # for debugging
    """
    Fast matrix square-root via Newton-Schulz iteration. (By GPT-5)
    Args
    ----
    A : (..., n, n)  Symmetric positive-definite (SPD) or at least
                     with eigenvalues in the open right-half plane.
    num_iters : int  Number of NS iterations (5-8 is usually enough).
    eps : float      Jitter added to the diagonal when A is close to
                     singular to keep things stable.

    Returns
    -------
    (..., n, n)  Matrix square-root of A.
    """

    # Add a tiny ridge if the input might be poorly conditioned
    if eps > 0:
        eye = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)
        A = A + eps * eye

    # Frobenius-norm scaling (Higham 1986) – improves convergence
    normA = A.flatten(-2).norm(p=2, dim=-1)  # (...,)
    Y = A / normA[..., None, None].add(eps)      # (..., n, n)
    I = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)
    I = I.expand_as(Y)
    Z = I.clone()

    for _ in range(num_iters):
        # Newton–Schulz transform
        T = 0.5 * (3.0 * I - Z @ Y)   # (..., n, n)
        Y = Y @ T                     # (..., n, n)
        Z = T @ Z                     # (..., n, n)

    return Y * torch.sqrt(normA)[..., None, None]   # rescale


@torch.no_grad()
def precond_lora_grad_(
    weight_in: torch.Tensor,
    weight_out: torch.Tensor,
    prox_reg: float = 0.0,
    prox_reg_in: float = 0.0,
    prox_reg_out: float = 0.0,
) -> tuple[int, int]:

    # Handle choice of weight decay param
    prox_reg_in = max(prox_reg_in, prox_reg)
    prox_reg_out = max(prox_reg_out, prox_reg)

    eye_r = torch.eye(weight_in.shape[0]).to(weight_in)
    attempts = 0
    failures = 0

    if weight_in.grad is not None:
        attempts += 1
        system_in = weight_out.T @ weight_out + eye_r.mul(prox_reg_in)
        try:
            weight_in.grad = torch.linalg.solve(system_in, weight_in.grad)
        except torch._C._LinAlgError:
            failures += 1
    if weight_out.grad is not None:
        attempts += 1
        system_out = weight_in @ weight_in.T + eye_r.mul(prox_reg_out)
        try:
            weight_out.grad = torch.linalg.solve(system_out, weight_out.grad.T).T
        except torch._C._LinAlgError:
            failures += 1

    return attempts, failures


# @torch.jit.script
def low_rank_sum(
    factors: list[tuple[torch.Tensor, torch.Tensor]],
    coefficients: list[float],
    start_turn: str = "in",
    num_iters: int = 1,
    prox_reg: float = 0.0,
    prox_reg_in: float = 0.0,
    prox_reg_out: float = 0.0,
    tol: float = 0.0,
    is_prox: bool = True,
    normalize_coefficients: bool = False,
    output_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:

    # Handle choice of weight decay param
    prox_reg_in = max(prox_reg_in, prox_reg)
    prox_reg_out = max(prox_reg_out, prox_reg)

    assert len(factors) >= 2, "factors must be a list of at least two tuples"
    assert len(factors) == len(coefficients), "coefficients must match the number of factors"

    # ---- Force fp32 for all computations, then cast outputs back ---- #
    weight_in_orig, weight_out_orig = factors[0]
    weight_in_dtype = weight_in_orig.dtype
    weight_out_dtype = weight_out_orig.dtype
    weight_in_device = weight_in_orig.device

    factors = [(_to_dtype(f_in), _to_dtype(f_out)) for f_in, f_out in factors]

    if num_iters == 0:
        num_iters = 1
        alternating = False
    else:
        alternating = True

    if normalize_coefficients:
        coeff_sum = sum(abs(c) for c in coefficients)
        coefficients = [c / coeff_sum for c in coefficients]
    else:
        coeff_sum = 1.0

    # Pay extra attention to the _t suffix, these are the lookahead weights
    weight_in, weight_out = factors[0]
    weight_in_t, weight_out_t = weight_in, weight_out
    weight_in_out, weight_out_out = weight_in_t, weight_out_t
    eye_r = torch.eye(weight_in_t.shape[0], device=weight_in_device, dtype=weight_in_dtype)

    for t in range(int(2 * num_iters)):
        if tol > 0 and alternating:
            prev_in = weight_in_t.clone()
            prev_out = weight_out_t.clone()

        if start_turn == "in" and t % 2 == 0 or start_turn == "out" and t % 2 == 1:
            # ---------- Weight in ---------- #
            sum_in = weight_in.mul(prox_reg_in if is_prox else 0.0)
            for coeff, (factor_in, factor_out) in zip(coefficients, factors):
                sum_in.add_((weight_out_t.T @ factor_out) @ factor_in, alpha=coeff)
            weight_in_out = _solve(weight_out_t.T @ weight_out_t + eye_r.mul(prox_reg_in), sum_in)
            if alternating:
                weight_in_t = weight_in_out

        else:
            # ---------- Weight out ---------- #
            sum_out = weight_out.mul(prox_reg_out if is_prox else 0.0)
            for coeff, (factor_in, factor_out) in zip(coefficients, factors):
                sum_out.add_(factor_out @ (factor_in @ weight_in_t.T), alpha=coeff)
            weight_out_out = _solve(weight_in_t @ weight_in_t.T + eye_r.mul(prox_reg_out), sum_out.T).T
            if alternating:
                weight_out_t = weight_out_out

        # ---- Early stop ----
        if tol > 0 and alternating:
            rel_change = max(
                (weight_in_t - prev_in).norm()  / (prev_in.norm() + 1e-12),
                (weight_out_t - prev_out).norm() / (prev_out.norm() + 1e-12),
            )
            if rel_change < tol:
                break

    if normalize_coefficients:
        weight_in_out = weight_in_out * coeff_sum ** 0.5
        weight_out_out = weight_out_out * coeff_sum ** 0.5

    if output_dtype is None:
        return weight_in_out.to(dtype=weight_in_dtype), weight_out_out.to(dtype=weight_out_dtype)
    return weight_in_out.to(dtype=output_dtype), weight_out_out.to(dtype=output_dtype)


def distributed_low_rank_metric_sum(
    weight_in: torch.Tensor,
    weight_out: torch.Tensor,
    local_factor: torch.Tensor,
    *,
    beta2: float,
    num_iters: int = 1,
    prox_reg: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Recompress a replicated metric using local data contractions.

    ``local_factor`` must already include the statistic coefficient and
    ``world_size ** -0.5``, exactly as in the gathered-factor reference.
    Only its data contractions are SUM-reduced: old metric and proximal terms
    are replicated and must not be reduced. This is algebraically equivalent
    to ``low_rank_sum([(A, B), (F, F.T)], [beta2, 1])`` for the rank-ordered
    concatenation F, but floating-point reduction grouping can differ.

    All ranks must provide the same old factors, iteration count and ridge.
    Empty local factors still participate with zero contractions. Initialization
    from zero factors is handled by the caller's original gathered seed path.
    """
    weight_dtype = weight_in.dtype
    weight_in = _to_dtype(weight_in)
    weight_out = _to_dtype(weight_out)
    local_factor = _to_dtype(local_factor)
    eye = torch.eye(weight_in.shape[0], device=weight_in.device, dtype=weight_dtype)
    distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    next_in, next_out = weight_in, weight_out

    for _ in range(max(1, int(num_iters))):
        data_in = (next_out.T @ local_factor.T) @ local_factor
        if distributed:
            dist.all_reduce(data_in, op=dist.ReduceOp.SUM)
        rhs_in = weight_in.mul(prox_reg)
        rhs_in.add_((next_out.T @ weight_out) @ weight_in, alpha=beta2)
        rhs_in.add_(data_in)
        next_in = _solve(next_out.T @ next_out + eye.mul(prox_reg), rhs_in)

        data_out = local_factor.T @ (local_factor @ next_in.T)
        if distributed:
            dist.all_reduce(data_out, op=dist.ReduceOp.SUM)
        rhs_out = weight_out.mul(prox_reg)
        rhs_out.add_(weight_out @ (weight_in @ next_in.T), alpha=beta2)
        rhs_out.add_(data_out)
        next_out = _solve(next_in @ next_in.T + eye.mul(prox_reg), rhs_out.T).T

    return next_in, next_out


def _prepare_metric(metric: MetricLike) -> MetricLike:
    if isinstance(metric, DiagLowRankMetricPower):
        return metric
    return _to_dtype(metric)


def _metric_solve_right(metric: MetricLike, rows: torch.Tensor) -> torch.Tensor:
    if isinstance(metric, DiagLowRankMetricPower):
        return metric.solve_right(rows)
    if metric.ndim == 1:
        return rows * metric.reciprocal().view(1, -1)
    return _solve(metric, rows.T).T


def _metric_solve_left(metric: MetricLike, columns: torch.Tensor) -> torch.Tensor:
    if isinstance(metric, DiagLowRankMetricPower):
        return metric.solve_left(columns)
    if metric.ndim == 1:
        return metric.reciprocal().view(-1, 1) * columns
    return _solve(metric, columns)


def _metric_mul_right(metric: MetricLike, rows: torch.Tensor) -> torch.Tensor:
    if isinstance(metric, DiagLowRankMetricPower):
        return metric.mul_right(rows)
    if metric.ndim == 1:
        return rows * metric.view(1, -1)
    return rows @ metric


def _metric_mul_left(metric: MetricLike, columns: torch.Tensor) -> torch.Tensor:
    if isinstance(metric, DiagLowRankMetricPower):
        return metric.mul_left(columns)
    if metric.ndim == 1:
        return metric.view(-1, 1) * columns
    return metric @ columns


# @torch.jit.script
def scaled_low_rank_sum(
    factors: list[tuple[torch.Tensor, torch.Tensor]],
    coefficients: list[float],
    metrics: tuple[MetricLike, MetricLike],
    start_turn: str = "in",
    num_iters: int = 1,
    prox_reg: float = 0.0,
    output_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    factor_in: (r, n)
    factor_out: (m, r)
    metric_in: (n, n) or (n,)
    metric_out: (m, m) or (m,)
    """
    prox_reg_in = prox_reg_out = prox_reg
    assert len(factors) >= 2, "factors must be a list of at least two tuples"
    assert len(factors) == len(coefficients), "coefficients must match the number of factors"
    # assert abs(coefficients[0] - 1.0) < 1e-6, "first coefficient must be 1.0"

    # ---- Force fp32 for all computations, then cast outputs back ---- #
    weight_in, _ = factors[0]
    dtype = weight_in.dtype
    device = weight_in.device

    factors = [(_to_dtype(f_in), _to_dtype(f_out)) for f_in, f_out in factors]
    metrics = (_prepare_metric(metrics[0]), _prepare_metric(metrics[1]))

    if num_iters == 0:
        num_iters = 1
        alternating = False
    else:
        alternating = True

    # Pay extra attention to the _t suffix, these are the lookahead weights
    weight_in, weight_out = factors[0]
    # input, grad_output_T = factors[1]
    # _, lr = coefficients
    weight_in_t, weight_out_t = weight_in, weight_out
    metric_in, metric_out = metrics

    # --- Main loop --- #
    weight_in_out, weight_out_out =  weight_in_t, weight_out_t
    for t in range(int(2 * num_iters)):
        if start_turn == "in" and t % 2 == 0 or start_turn == "out" and t % 2 == 1:
            # ---------- Weight in ---------- #
            # Compute scaled weight_out_t
            sweight_out_t = _metric_mul_left(metric_out, weight_out_t)
            gram_out = sweight_out_t.T @ weight_out_t
            # Compute update
            solve_rhs = weight_in.mul(prox_reg_in)
            cross_gram_out = gram_out if weight_out_t is weight_out else sweight_out_t.T @ weight_out
            solve_rhs.add_(cross_gram_out @ weight_in, alpha=coefficients[0])
            for j in range(1, len(coefficients)):
                factor_in, factor_out = factors[j]
                # Contract the sample/rank dimension before applying metric solves.
                raw_proj_factor = (weight_out_t.T @ factor_out) @ factor_in
                distributed_mean_reduce_(raw_proj_factor)
                proj_factor = _metric_solve_right(metric_in, raw_proj_factor)
                solve_rhs.add_(proj_factor, alpha=coefficients[j])
            # Precondition
            weight_in_out = _solve_spd(
                gram_out,
                solve_rhs,
                ridge=prox_reg_in,
            )
            if alternating:
                weight_in_t = weight_in_out

        else:
            # ---------- Weight out ---------- #
            # Compute scaled weight_in_t
            sweight_in_t = _metric_mul_right(metric_in, weight_in_t)
            gram_in = weight_in_t @ sweight_in_t.T
            # Compute update
            solve_rhs = weight_out.mul(prox_reg_out)
            cross_gram_in = gram_in if weight_in_t is weight_in else weight_in @ sweight_in_t.T
            solve_rhs.add_(weight_out @ cross_gram_in, alpha=coefficients[0])
            for j in range(1, len(coefficients)):
                factor_in, factor_out = factors[j]
                # Contract the sample/rank dimension before applying metric solves.
                raw_proj_factor = factor_out @ (factor_in @ weight_in_t.T)
                distributed_mean_reduce_(raw_proj_factor)
                proj_factor = _metric_solve_left(metric_out, raw_proj_factor)
                solve_rhs.add_(proj_factor, alpha=coefficients[j])
            # Precondition
            weight_out_out = _solve_spd(
                gram_in,
                solve_rhs.T,
                ridge=prox_reg_out,
            ).T
            weight_out_t = weight_out_out

    if output_dtype is None:
        output_dtype = dtype
    return weight_in_out.to(dtype=output_dtype), weight_out_out.to(dtype=output_dtype)


def scaled_low_rank_sum_from_precontracted(
    *,
    weight_in: torch.Tensor,
    weight_out: torch.Tensor,
    raw_proj_in: torch.Tensor,
    raw_proj_out: torch.Tensor,
    metric_in: MetricLike,
    metric_out: MetricLike,
    gradient_coefficient: float,
    prox_reg: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Local K=1 non-alternating scaled projection using pre-reduced thin products."""
    weight_in_dtype = weight_in.dtype
    weight_out_dtype = weight_out.dtype
    w_in = _to_dtype(weight_in)
    w_out = _to_dtype(weight_out)
    metric_in_p = _prepare_metric(metric_in)
    metric_out_p = _prepare_metric(metric_out)

    sweight_out = _metric_mul_left(metric_out_p, w_out)
    gram_out = sweight_out.T @ w_out
    solve_rhs_in = w_in.mul(prox_reg)
    solve_rhs_in.add_(gram_out @ w_in)
    solve_rhs_in.add_(_metric_solve_right(metric_in_p, _to_dtype(raw_proj_in)), alpha=gradient_coefficient)
    weight_in_out = _solve_spd(gram_out, solve_rhs_in, ridge=prox_reg)

    sweight_in = _metric_mul_right(metric_in_p, w_in)
    gram_in = w_in @ sweight_in.T
    solve_rhs_out = w_out.mul(prox_reg)
    solve_rhs_out.add_(w_out @ gram_in)
    solve_rhs_out.add_(_metric_solve_left(metric_out_p, _to_dtype(raw_proj_out)), alpha=gradient_coefficient)
    weight_out_out = _solve_spd(gram_in, solve_rhs_out.T, ridge=prox_reg).T

    return (
        weight_in_out.to(dtype=weight_in_dtype),
        weight_out_out.to(dtype=weight_out_dtype),
    )


def _scaled_low_rank_sum_diagonal_two_factor(
    weight_in: torch.Tensor,
    weight_out: torch.Tensor,
    input: torch.Tensor,
    grad_output: torch.Tensor,
    metric_in: torch.Tensor,
    metric_out: torch.Tensor,
    gradient_coefficient: torch.Tensor,
    prox_reg: torch.Tensor,
    alternating: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one diagonal-metric projection sweep with dynamic tensor scalars."""
    weight_in_dtype = weight_in.dtype
    weight_out_dtype = weight_out.dtype
    weight_in = _to_dtype(weight_in)
    weight_out = _to_dtype(weight_out)

    scaled_weight_out = metric_out.view(-1, 1) * weight_out
    gram_out = scaled_weight_out.T @ weight_out
    solve_rhs_in = prox_reg * weight_in + gram_out @ weight_in
    raw_update_in = (weight_out.T @ grad_output.T) @ input
    preconditioned_update_in = raw_update_in * metric_in.reciprocal().view(1, -1)
    solve_rhs_in = solve_rhs_in + gradient_coefficient * preconditioned_update_in
    gram_out.diagonal().add_(prox_reg + 1e-6)
    cholesky_out, _ = torch.linalg.cholesky_ex(gram_out, check_errors=False)
    weight_in_next = torch.cholesky_solve(solve_rhs_in, cholesky_out)

    weight_in_lookahead = weight_in_next if alternating else weight_in
    scaled_weight_in = weight_in_lookahead * metric_in.view(1, -1)
    gram_in = weight_in_lookahead @ scaled_weight_in.T
    cross_gram_in = weight_in @ scaled_weight_in.T if alternating else gram_in
    solve_rhs_out = prox_reg * weight_out + weight_out @ cross_gram_in
    raw_update_out = grad_output.T @ (input @ weight_in_lookahead.T)
    preconditioned_update_out = metric_out.reciprocal().view(-1, 1) * raw_update_out
    solve_rhs_out = solve_rhs_out + gradient_coefficient * preconditioned_update_out
    gram_in.diagonal().add_(prox_reg + 1e-6)
    cholesky_in, _ = torch.linalg.cholesky_ex(gram_in, check_errors=False)
    weight_out_next = torch.cholesky_solve(solve_rhs_out.T, cholesky_in).T

    return (
        weight_in_next.to(dtype=weight_in_dtype),
        weight_out_next.to(dtype=weight_out_dtype),
    )


_compiled_scaled_low_rank_sum_diagonal_two_factor = None


def compiled_scaled_low_rank_sum_diagonal_two_factor(
    weight_in: torch.Tensor,
    weight_out: torch.Tensor,
    input: torch.Tensor,
    grad_output: torch.Tensor,
    metric_in: torch.Tensor,
    metric_out: torch.Tensor,
    gradient_coefficient: torch.Tensor,
    prox_reg: torch.Tensor,
    alternating: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the compiled diagonal two-factor projection, compiling lazily."""
    global _compiled_scaled_low_rank_sum_diagonal_two_factor
    if _compiled_scaled_low_rank_sum_diagonal_two_factor is None:
        _compiled_scaled_low_rank_sum_diagonal_two_factor = torch.compile(
            _scaled_low_rank_sum_diagonal_two_factor,
            mode="reduce-overhead",
            fullgraph=True,
            dynamic=True,
        )
    return _compiled_scaled_low_rank_sum_diagonal_two_factor(
        weight_in,
        weight_out,
        input,
        grad_output,
        metric_in,
        metric_out,
        gradient_coefficient,
        prox_reg,
        alternating,
    )


# @torch.jit.script
def _scaled_low_rank_sum_debug(
    factors: list[tuple[torch.Tensor, torch.Tensor]],
    coefficients: list[float],
    metrics: tuple[torch.Tensor, torch.Tensor],
    precomputed_metric_inverses: tuple[torch.Tensor, torch.Tensor] | None = None,
    start_turn: str = "in",
    num_iters: int = 1,
    prox_reg: float = 0.0,
    min_prox_reg: float = 1e-3,
    sqrt: bool = False,
    return_grads: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:

    prox_reg = max(prox_reg, min_prox_reg)
    prox_reg_in = prox_reg_out = prox_reg
    assert len(factors) >= 2, "factors must be a list of at least two tuples"
    assert len(factors) == len(coefficients), "coefficients must match the number of factors"

    if num_iters == 0:
        num_iters = 1
        alternating = False
    else:
        alternating = True

    # Pay extra attention to the _t suffix, these are the lookahead weights
    weight_in, weight_out = factors[0]
    # input, grad_output_T = factors[1]
    # _, lr = coefficients
    weight_in_t, weight_out_t = weight_in.clone(), weight_out.clone()
    eye_r = torch.eye(weight_in_t.shape[0]).to(weight_in_t)
    metric_in, metric_out = metrics

    # factor_in: (r, n)
    # factor_out: (m, r)
    # metric_in: (n, n) or (n,)
    # metric_out: (m, m) or (m,)

    # Precompute preconditioned and scaled factors
    if precomputed_metric_inverses is None:
        if metric_in.ndim == 1:
            pfactors = [
                (
                    factor_in * metric_in.view(1, -1).pow(-1),
                    metric_out.view(-1, 1).pow(-1) * factor_out,
                )
                for factor_in, factor_out in factors[1:]
            ]
        else:
            pfactors = [
                (
                    _solve(metric_in, factor_in.T).T,
                    _solve(metric_out, factor_out),
                )
                for factor_in, factor_out in factors[1:]
            ]
    else:
        inv_metric_in, inv_metric_out = precomputed_metric_inverses
        pfactors = [
          (
            (inv_metric_in @ factor_in.T).T,
            inv_metric_out @ factor_out,
            )
            for factor_in, factor_out in factors[1:]
        ]
    pfactors = [None] + pfactors  # add dummy for the first factor to match length
    
    if metric_in.ndim == 1:
        sfactors = [
            (
                factor_in * metric_in.view(1, -1),
                metric_out.view(-1, 1) * factor_out,
            )
            for factor_in, factor_out in factors
        ]
    else:
        sfactors = [
            (
                factor_in @ metric_in,
                metric_out @ factor_out,
            )
            for factor_in, factor_out in factors
        ]

    # --- Main loop --- #
    weight_in_out, weight_out_out =  weight_in_t, weight_out_t
    for i in range(int(2 * num_iters)):
        if start_turn == "in" and i % 2 == 0 or start_turn == "out" and i % 2 == 1:
            # ---------- Weight in ---------- #
            # Compute scaled weight_out_t
            if metric_out.ndim == 1:
                sweight_out_t = metric_out.view(-1, 1) * weight_out_t
            else:
                sweight_out_t = metric_out @ weight_out_t
            # Compute update
            solve_rhs = weight_in.mul(prox_reg_in) + (sweight_out_t.T @ weight_out) @ weight_in
            grad_in = solve_rhs.clone().mul(0)
            for i in range(1, len(coefficients)):
                pfactor_in, _ = pfactors[i]
                _, sfactor_out = sfactors[i]
                solve_rhs.add_(
                    (weight_out_t.T @ sfactor_out) @ pfactor_in,
                    alpha=coefficients[i]
                )
                grad_in.add_(
                    (weight_out_t.T @ sfactor_out) @ pfactor_in,
                )
            # Precondition
            weight_in_out = _solve(
                sweight_out_t.T @ weight_out_t + eye_r.mul(prox_reg_in),
                solve_rhs,
            )
            grad_in = _solve(
                sweight_out_t.T @ weight_out_t + eye_r.mul(prox_reg_in),
                grad_in,
            )
            weight_in_proj = weight_in_out - grad_in
            if alternating:
                weight_in_t = weight_in_out

        else:
            # ---------- Weight out ---------- #
            # Compute scaled weight_in_t
            if metric_in.ndim == 1:
                sweight_in_t = weight_in_t * metric_in.view(1, -1)
            else:
                sweight_in_t = weight_in_t @ metric_in
            # Compute update
            solve_rhs = weight_out.mul(prox_reg_out) + weight_out @ (weight_in @ sweight_in_t.T)
            grad_out = solve_rhs.clone().mul(0)
            for i in range(1, len(coefficients)):
                _, pfactor_out = pfactors[i]
                sfactor_in, _ = sfactors[i]
                solve_rhs.add_(
                    pfactor_out @ (sfactor_in @ weight_in_t.T),
                    alpha=coefficients[i]
                )
                grad_out.add_(
                    pfactor_out @ (sfactor_in @ weight_in_t.T),
                )
            # Precondition
            weight_out_out = _solve(
                weight_in_t @ sweight_in_t.T + eye_r.mul(prox_reg_out),
                solve_rhs.T,
            ).T
            grad_out = _solve(
                weight_in_t @ sweight_in_t.T + eye_r.mul(prox_reg_out),
                grad_out.T,
            ).T
            weight_out_proj = weight_out_out - grad_out
            weight_out_t = weight_out_out

    if return_grads:
        return weight_in_proj, weight_out_proj, grad_in, grad_out
    else:
        return weight_in_out, weight_out_out


def naive_orthogonalize(G) -> torch.Tensor:
    U, S, Vt = torch.linalg.svd(G, full_matrices=False)
    return U, Vt


def naive_sqrtm(G) -> torch.Tensor:
    U, S, Vt = torch.linalg.svd(G, full_matrices=False)
    return U @ torch.diag(torch.sqrt(S)) @ Vt


def sqrt_gram(X, which="right") -> torch.Tensor:
    """'right' returns sqrt(X^T X), 'left' returns sqrt(XX^T)"""
    U, S, Vt = torch.linalg.svd(X, full_matrices=False)
    if which == "right":
        return Vt.T @ torch.diag(S) @ Vt
    else:
        return U @ torch.diag(S) @ U.T


# ========================= #
# ===== Bregman stuff ===== #

def cubic_root_newton_step(a, b, c, x0=0, num_iters=5, min_val=-float('inf'), max_val=float('inf'), eps=1e-10, ftol=1e-10):
    """
    Solves the following cubic equation using Newton's method:
    x^3 + a x^2 + b x + c = 0
    """
    assert min_val <= x0 <= max_val

    def f(x):
        return x ** 3 + a * x ** 2 + b * x + c

    def g(x):
        return 3 * x ** 2 + 2 * a * x + b

    x = x0
    for _ in range(num_iters):
        x -= f(x) / (g(x) + eps)  # finds root
        x = min(max(x, min_val), max_val)
        if f(x) < ftol:
            break
    
    return x


def scalar_quartic_shrinkage_(
        weights,
        weights_next,
        metrics=None,
        sigma=0.001,
        alpha=0.01
    ) -> None:
    """
    Applies scalar quartic shrinkage to the LoRA weights in-place.
    The Bregman potential is:
        h(U, V) = (sigma / 2) * (||U||_F^2 + ||V||_F^2) + (alpha / 4) * (||U||_F^2 + ||V||_F^2)^2
    """
    weight_in, weight_out = weights
    weight_in_next, weight_out_next = weights_next
    if metrics is not None:
        metric_in, metric_out = metrics
        if metric_in.ndim == 1:
            norms = (weight_in.square() * metric_in.view(1, -1)).sum().item()
            norms += (weight_out.square() * metric_out.view(-1, 1)).sum().item()
        else:
            norms = torch.trace(weight_in @ metric_in @ weight_in.T).item()
            norms += torch.trace(weight_out.T @ metric_out @ weight_out).item()
    else:
        norms = weight_in.square().sum().item() + weight_out.square().sum().item()
    (a, b, c) = (-sigma, 0.0, -alpha * norms)
    shrink = cubic_root_newton_step(a, b, c, x0=1.0, num_iters=10, min_val=0.1, max_val=10.0)
    delta_in = weight_in_next.sub(weight_in)
    delta_out = weight_out_next.sub(weight_out)
    weight_in.add_(delta_in, alpha=shrink)
    weight_out.add_(delta_out, alpha=shrink)
    return shrink


def gram_quartic_shrinkage_(
        weights,
        weights_next,
        metrics=None,
        gamma=0.01
    ) -> None:
    """
    Applies gram quartic shrinkage to the LoRA weights in-place.
    The Bregman potential is:
        h(U, V) = (gamma / 4) * (||U^T U + V V^T||_F^2)
    """
    weight_in, weight_out = weights
    weight_in_next, weight_out_next = weights_next
    # Let X = [U; V], X_new = [U_new; V_new], and ΔX = X_new - X
    # Compute core = ΔX.T @ ΔX = ΔU.T @ ΔU + ΔV @ ΔV.T
    delta_in = weight_in_next.sub(weight_in)  # (r,n)
    delta_out = weight_out_next.sub(weight_out)  # (m,r)
    if metrics is not None:
        metric_in, metric_out = metrics
        if metric_in.ndim == 1:
            core = (delta_in * metric_in.view(1, -1)) @ delta_in.T + delta_out.T @ (metric_out.view(-1, 1) * delta_out)  # (r,r)
        else:
            core = delta_in @ metric_in @ delta_in.T + delta_out.T @ metric_out @ delta_out  # (r,r)
    else:
        core = delta_in @ delta_in.T + delta_out.T @ delta_out  # (r,r)
    # Compute eigs: core = P @ diag(eigs) @ P.T
    eigs, P = torch.linalg.eigh(core)
    # Compute shrinkages: s_i = 1.0 / sqrt(1.0 + gamma * eigs)
    s = torch.rsqrt(1.0 + gamma * eigs.clamp_min(0.0))
    # Apply shrinkage: B = P @ diag(s) @ P.T
    B = P @ torch.diag(s) @ P.T
    # Compute updates: ΔX_tilde = ΔX @ B
    weight_in.add_(B.T @ delta_in)
    weight_out.add_(delta_out @ B)
    return B.norm().item()
