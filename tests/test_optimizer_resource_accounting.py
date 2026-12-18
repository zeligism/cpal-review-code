from dataclasses import dataclass
from types import SimpleNamespace

import torch
import pytest

from optimizer_resource_accounting import optimizer_storage_bytes
from psilora.utils import DiagLowRankMetricPower


def test_recursive_descriptor_storage_includes_caches_and_deduplicates_views():
    torch.manual_seed(0)
    descriptor = DiagLowRankMetricPower(torch.randn(4, 12), diag=torch.ones(12), power=0.5)
    tensors = [value for value in vars(descriptor).values() if isinstance(value, torch.Tensor)]
    expected = sum({
        (value.untyped_storage().data_ptr(), value.untyped_storage().nbytes()): value.untyped_storage().nbytes()
        for value in tensors
    }.values())
    parameter = torch.nn.Parameter(torch.ones(2))
    inner = SimpleNamespace(state={parameter: {
        "descriptor": descriptor, "nested": [descriptor.factor.T, {"alias": descriptor.diag[:2]}],
    }})
    wrapped = SimpleNamespace(optimizer=SimpleNamespace(optimizer=inner))
    measured = optimizer_storage_bytes(wrapped)
    assert measured["optimizer_state_storage_bytes"] == expected
    assert expected > descriptor.factor.numel() * 4 + descriptor.diag.numel() * 4


def test_scratch_is_exclusive_and_views_count_backing_storage_not_elements():
    parameter = torch.nn.Parameter(torch.ones(10))
    parameter.grad = torch.ones_like(parameter)
    buffer = torch.ones(100)

    @dataclass
    class Cache:
        tensor: torch.Tensor

    state = {parameter: {"nested": Cache(buffer[:2]), "parameter_alias": parameter.detach(),
                         "gradient_alias": parameter.grad.view(-1)}}
    state[parameter]["cycle"] = state
    optimizer = SimpleNamespace(
        state=state, param_groups=[{"params": [parameter]}],
        _scratch_buffers={"alias": buffer.view(-1), "work": torch.ones(3, dtype=torch.float64)},
    )
    assert optimizer_storage_bytes(optimizer) == {
        "optimizer_state_storage_bytes": 400,
        "optimizer_scratch_storage_bytes": 24,
        "optimizer_accounted_storage_bytes": 424,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_mixed_cpu_cuda_state_and_descriptor_storage():
    cpu = torch.ones(3, dtype=torch.float64)
    descriptor = DiagLowRankMetricPower(
        torch.randn(4, 12, device="cuda"), diag=torch.ones(12, device="cuda"), power=0.5,
    )
    cuda_tensors = [value for value in vars(descriptor).values() if isinstance(value, torch.Tensor)]
    expected_cuda = sum({
        (str(value.device), value.untyped_storage().data_ptr(), value.untyped_storage().nbytes()): value.untyped_storage().nbytes()
        for value in cuda_tensors
    }.values())
    optimizer = SimpleNamespace(state={"cpu": cpu, "cuda": descriptor, "alias": descriptor.factor.T})
    assert optimizer_storage_bytes(optimizer)["optimizer_state_storage_bytes"] == cpu.untyped_storage().nbytes() + expected_cuda