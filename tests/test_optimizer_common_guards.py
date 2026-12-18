import torch

from src.psilora.optimizers.common import (
    ensure_attr_flat_buffer,
    ensure_flat_buffer,
    ensure_state_tensor,
    tensor_needs_refresh,
)


def test_tensor_needs_refresh_honors_shape_device_dtype_and_numel() -> None:
    tensor = torch.empty(8, dtype=torch.float32)

    assert tensor_needs_refresh(tensor) is False
    assert tensor_needs_refresh(tensor, shape=(8,)) is False
    assert tensor_needs_refresh(tensor, shape=(4, 2)) is True
    assert tensor_needs_refresh(tensor, dtype=torch.float32) is False
    assert tensor_needs_refresh(tensor, dtype=torch.float16) is True
    assert tensor_needs_refresh(tensor, min_numel=4) is False
    assert tensor_needs_refresh(tensor, min_numel=32) is True


def test_ensure_state_tensor_reuses_when_compatible_and_reallocates_when_needed() -> None:
    pstate: dict[str, torch.Tensor] = {}
    state = ensure_state_tensor(
        pstate,
        "metric_work",
        shape=(5,),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    reused = ensure_state_tensor(
        pstate,
        "metric_work",
        shape=(5,),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    replaced = ensure_state_tensor(
        pstate,
        "metric_work",
        shape=(5,),
        device=torch.device("cpu"),
        dtype=torch.float16,
    )

    assert reused is state
    assert replaced is not state
    assert replaced.dtype == torch.float16


def test_ensure_flat_buffer_grows_but_does_not_shrink() -> None:
    container: dict[str, torch.Tensor] = {}
    buf = ensure_flat_buffer(
        container,
        "scratch",
        device=torch.device("cpu"),
        dtype=torch.float32,
        min_numel=8,
    )
    reused = ensure_flat_buffer(
        container,
        "scratch",
        device=torch.device("cpu"),
        dtype=torch.float32,
        min_numel=4,
    )
    grown = ensure_flat_buffer(
        container,
        "scratch",
        device=torch.device("cpu"),
        dtype=torch.float32,
        min_numel=16,
    )

    assert reused is buf
    assert grown is not buf
    assert grown.numel() >= 16


def test_ensure_attr_flat_buffer_reuses_owner_buffer() -> None:
    class _Owner:
        pass

    owner = _Owner()
    buf = ensure_attr_flat_buffer(
        owner,
        "_scratch",
        device=torch.device("cpu"),
        dtype=torch.float32,
        min_numel=6,
    )
    reused = ensure_attr_flat_buffer(
        owner,
        "_scratch",
        device=torch.device("cpu"),
        dtype=torch.float32,
        min_numel=5,
    )
    replaced = ensure_attr_flat_buffer(
        owner,
        "_scratch",
        device=torch.device("cpu"),
        dtype=torch.float16,
        min_numel=5,
    )

    assert reused is buf
    assert replaced is not buf
    assert replaced.dtype == torch.float16
