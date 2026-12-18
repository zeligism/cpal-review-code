
from collections.abc import Iterator, Mapping

import torch
import torch.nn as nn


def _is_mapping_like(value) -> bool:
    return isinstance(value, Mapping) or (hasattr(value, "keys") and hasattr(value, "__getitem__"))


def is_lora_module(module: nn.Module) -> bool:
    return hasattr(module, "lora_A") and hasattr(module, "lora_B")


def iter_lora_modules(model: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    for name, module in model.named_modules():
        if is_lora_module(module):
            yield name, module


def list_adapter_names(module: nn.Module) -> list[str]:
    if not is_lora_module(module):
        return []

    lora_A = getattr(module, "lora_A")
    lora_B = getattr(module, "lora_B")
    if not (_is_mapping_like(lora_A) and _is_mapping_like(lora_B)):
        return []

    shared_keys = set(lora_A.keys()) & set(lora_B.keys())
    return sorted(shared_keys)


def _iter_active_adapters(module: nn.Module) -> list[str]:
    active_adapters = getattr(module, "active_adapters", None)
    if active_adapters is None:
        return []
    if isinstance(active_adapters, str):
        return [active_adapters]
    return list(active_adapters)


def resolve_adapter_name(module: nn.Module, adapter_name: str | None = None) -> str | None:
    adapter_names = list_adapter_names(module)
    if not adapter_names:
        if adapter_name is not None:
            raise ValueError(f"Explicit adapter '{adapter_name}' provided for a non-adapter LoRA module.")
        return None

    if adapter_name is not None:
        if adapter_name not in adapter_names:
            raise ValueError(
                f"Adapter '{adapter_name}' not found. Available adapters: {', '.join(adapter_names)}"
            )
        return adapter_name

    for active_adapter in _iter_active_adapters(module):
        if active_adapter in adapter_names:
            return active_adapter

    if "default" in adapter_names:
        return "default"

    return adapter_names[0]


def _unwrap_weight(value) -> torch.Tensor:
    value = getattr(value, "default", value)
    value = getattr(value, "weight", value)
    if not torch.is_tensor(value):
        raise TypeError(f"Expected a tensor-like LoRA weight, got type: {type(value).__name__}.")
    return value


def get_lora_weights(module: nn.Module, adapter_name: str | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    if not is_lora_module(module):
        raise ValueError(f"Module '{module.__class__.__name__}' is not a LoRA module.")

    lora_A = getattr(module, "lora_A")
    lora_B = getattr(module, "lora_B")
    has_mapping_A = _is_mapping_like(lora_A)
    has_mapping_B = _is_mapping_like(lora_B)

    if has_mapping_A != has_mapping_B:
        raise TypeError("Inconsistent LoRA containers: `lora_A` and `lora_B` must both be mapping-like or neither.")

    if has_mapping_A:
        resolved_adapter = resolve_adapter_name(module, adapter_name=adapter_name)
        if resolved_adapter is None:
            raise ValueError("Could not resolve an adapter name for this LoRA module.")
        lora_A = lora_A[resolved_adapter]
        lora_B = lora_B[resolved_adapter]
    elif adapter_name is not None:
        raise ValueError(
            f"Adapter '{adapter_name}' was provided, but module '{module.__class__.__name__}' "
            "uses tensor-style LoRA weights."
        )

    return _unwrap_weight(lora_A), _unwrap_weight(lora_B)


def get_base_weight(module: nn.Module) -> torch.Tensor:
    if hasattr(module, "get_base_layer"):
        base_layer = module.get_base_layer()
    elif hasattr(module, "base_layer"):
        base_layer = module.base_layer
    else:
        base_layer = module

    weight = getattr(base_layer, "weight", None)
    if weight is None:
        raise ValueError(f"Module '{module.__class__.__name__}' does not expose a base weight.")
    if not torch.is_tensor(weight):
        raise TypeError(f"Expected base weight to be a tensor-like object, got {type(weight).__name__}.")
    return weight


__all__ = [
    "get_base_weight",
    "get_lora_weights",
    "is_lora_module",
    "iter_lora_modules",
    "list_adapter_names",
    "resolve_adapter_name",
]
