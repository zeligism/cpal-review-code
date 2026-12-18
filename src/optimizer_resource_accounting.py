"""Scoped optimizer storage accounting; this is not total process/CUDA memory."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass

import torch

from psilora.utils import DiagLowRankMetricPower


OPTIMIZER_STORAGE_ACCOUNTING = {
    "version": 1,
    "unit": "bytes of unique tensor backing storage, across CPU and CUDA",
    "state": "Recursive optimizer.state values, containers, dataclasses and DiagLowRankMetricPower attributes (including cached descriptor tensors). Mapping keys are not traversed.",
    "scratch": "Optimizer._scratch_buffers storage not already counted in state.",
    "sampling": "After each optimizer step; report maximum over measured steps and ranks.",
    "excluded": "Parameter/gradient storage, hook activation/grad-output factors outside state, temporary tensors, Python objects, allocator slack, CUDA context, model/DDP buffers and unregistered optimizer attributes. Not a full optimizer/process footprint.",
}


def optimizer_storage_bytes(optimizer) -> dict[str, int]:
    """Count physical backing storage once, even for views and descriptor aliases.

    Scratch is an exclusive increment so state + scratch equals the union.
    Never walk a model, parameter-group keys, or an arbitrary object graph.
    """
    wrappers_seen = set()
    while hasattr(optimizer, "optimizer") and id(optimizer) not in wrappers_seen:
        wrappers_seen.add(id(optimizer))
        optimizer = optimizer.optimizer

    def storage_key(tensor):
        storage = tensor.untyped_storage()
        return (str(tensor.device), storage.data_ptr(), storage.nbytes())

    excluded = set()
    for group in getattr(optimizer, "param_groups", []):
        for parameter in group.get("params", []):
            excluded.add(storage_key(parameter))
            if parameter.grad is not None:
                excluded.add(storage_key(parameter.grad))

    objects_seen = set()
    storages_seen = set(excluded)

    def count(value):
        if id(value) in objects_seen:
            return 0
        objects_seen.add(id(value))
        if isinstance(value, torch.Tensor):
            if isinstance(value, torch.nn.Parameter):
                return 0
            key = storage_key(value)
            if key in storages_seen:
                return 0
            storages_seen.add(key)
            return value.untyped_storage().nbytes()
        if isinstance(value, Mapping):
            return sum(count(item) for item in value.values())
        if isinstance(value, (list, tuple, set)):
            return sum(count(item) for item in value)
        if isinstance(value, DiagLowRankMetricPower):
            return count(vars(value))
        if is_dataclass(value) and not isinstance(value, type):
            return sum(count(getattr(value, field.name)) for field in fields(value))
        return 0

    state_bytes = count(getattr(optimizer, "state", {}))
    scratch_bytes = count(getattr(optimizer, "_scratch_buffers", {}))
    return {
        "optimizer_state_storage_bytes": state_bytes,
        "optimizer_scratch_storage_bytes": scratch_bytes,
        "optimizer_accounted_storage_bytes": state_bytes + scratch_bytes,
    }