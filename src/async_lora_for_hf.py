import torch
import torch.nn as nn
from peft.tuners.lora import Linear

try:
    from psilora.no_grad_bridge import (
        apply_no_lora_autograd_bridge,
        clear_no_lora_autograd_bridge_grad,
        enable_no_lora_autograd_bridge,
    )
except ImportError:  # pragma: no cover - package-mode import path
    from src.psilora.no_grad_bridge import (
        apply_no_lora_autograd_bridge,
        clear_no_lora_autograd_bridge_grad,
        enable_no_lora_autograd_bridge,
    )


class AsyncNoGradLoRALinear(Linear, nn.Module):
    """
    PEFT LoRA linear layer variant used by async PSI-LoRA no-param-grad mode.
    """

    def __init__(self, base_layer, adapter_name: str, **kwargs):
        super().__init__(base_layer, adapter_name, **kwargs)
        enable_no_lora_autograd_bridge(self, enabled=True)
        self._disable_lora_param_grads()

    def _iter_lora_submodules(self, attr_name: str) -> list[nn.Module]:
        container = getattr(self, attr_name, None)
        if container is None:
            return []
        if hasattr(container, "values"):
            return list(container.values())
        if isinstance(container, nn.Module):
            return [container]
        return []

    def _disable_lora_param_grads(self) -> None:
        for lora_module in self._iter_lora_submodules("lora_A"):
            if getattr(lora_module, "weight", None) is not None:
                lora_module.weight.requires_grad_(False)
        for lora_module in self._iter_lora_submodules("lora_B"):
            if getattr(lora_module, "weight", None) is not None:
                lora_module.weight.requires_grad_(False)
            if getattr(lora_module, "bias", None) is not None:
                lora_module.bias.requires_grad_(False)

    def set_adapter(self, adapter_names, **kwargs):
        super().set_adapter(adapter_names, **kwargs)
        self._disable_lora_param_grads()
        enable_no_lora_autograd_bridge(self, enabled=True)

    def enable_no_lora_autograd_bridge(self, enabled: bool = True) -> None:
        enable_no_lora_autograd_bridge(self, enabled=enabled)

    def clear_no_lora_autograd_bridge_grad(self) -> None:
        clear_no_lora_autograd_bridge_grad(self)

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        result = super().forward(x, *args, **kwargs)
        return apply_no_lora_autograd_bridge(self, result)
