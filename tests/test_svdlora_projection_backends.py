
import pytest
import torch

from src.psilora.svd_projection import (
    SVDProjectionConfig,
    factorize_low_rank_weight,
)


@pytest.mark.parametrize("backend", ["full", "randomized", "lanczos"])
def test_factorize_low_rank_weight_shapes_and_finiteness(backend: str) -> None:
    torch.manual_seed(0)
    weight = torch.randn(48, 32, dtype=torch.float32)
    config = SVDProjectionConfig(
        backend=backend,
        singular_value_power=0.5,
        randomized_oversample=8,
        randomized_niter=2,
        lanczos_maxiter=20,
        lanczos_tol=1e-5,
        fallback_to_full=True,
    )

    result = factorize_low_rank_weight(weight, rank=6, config=config)

    assert result.lora_B.shape == (48, 6)
    assert result.lora_A.shape == (6, 32)
    assert result.projected_weight.shape == (48, 32)
    assert result.effective_rank == 6
    assert torch.isfinite(result.projected_weight).all()
    assert torch.isfinite(result.lora_A).all()
    assert torch.isfinite(result.lora_B).all()


def test_factorize_low_rank_weight_pow_split_reconstructs_projected_weight() -> None:
    torch.manual_seed(1)
    weight = torch.randn(32, 24, dtype=torch.float32)
    config = SVDProjectionConfig(backend="full", singular_value_power=0.2)

    result = factorize_low_rank_weight(weight, rank=5, config=config)

    reconstructed = result.lora_B @ result.lora_A
    assert torch.allclose(reconstructed, result.projected_weight, atol=1e-6, rtol=1e-5)


def test_factorize_low_rank_weight_threshold_controls_effective_rank() -> None:
    weight = torch.diag(torch.tensor([4.0, 2.0, 0.5], dtype=torch.float32))
    config = SVDProjectionConfig(backend="full")

    result = factorize_low_rank_weight(
        weight,
        rank=3,
        threshold=1.0,
        config=config,
    )

    assert result.effective_rank == 2
    assert result.projected_weight.shape == (3, 3)


def test_randomized_backend_falls_back_to_full_when_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(2)
    weight = torch.randn(16, 12, dtype=torch.float32)
    config = SVDProjectionConfig(backend="randomized", fallback_to_full=True)

    def _raise(*args, **kwargs):
        raise RuntimeError("intentional randomized failure")

    monkeypatch.setattr(torch, "svd_lowrank", _raise)
    result = factorize_low_rank_weight(weight, rank=4, config=config)

    assert result.backend_used == "full"
    assert result.fallback_used is True


def test_randomized_backend_raises_when_fallback_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(3)
    weight = torch.randn(16, 12, dtype=torch.float32)
    config = SVDProjectionConfig(backend="randomized", fallback_to_full=False)

    def _raise(*args, **kwargs):
        raise RuntimeError("intentional randomized failure")

    monkeypatch.setattr(torch, "svd_lowrank", _raise)
    with pytest.raises(RuntimeError, match="intentional randomized failure"):
        factorize_low_rank_weight(weight, rank=4, config=config)


def test_lanczos_backend_falls_back_to_full_when_dimension_constraint_is_violated() -> None:
    torch.manual_seed(4)
    weight = torch.randn(8, 8, dtype=torch.float32)
    config = SVDProjectionConfig(backend="lanczos", fallback_to_full=True)

    result = factorize_low_rank_weight(weight, rank=3, config=config)

    assert result.backend_used == "full"
    assert result.fallback_used is True
