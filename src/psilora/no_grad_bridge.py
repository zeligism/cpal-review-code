import torch


class NoLoraParamGradBridgeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output: torch.Tensor, proxy: torch.Tensor) -> torch.Tensor:
        del ctx, proxy
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        del ctx
        return grad_output, None


def enable_no_lora_autograd_bridge(module, enabled: bool = True) -> None:
    setattr(module, "_psilora_no_lora_autograd_bridge_enabled", bool(enabled))
    if not enabled:
        clear_no_lora_autograd_bridge_grad(module)


def clear_no_lora_autograd_bridge_grad(module) -> None:
    proxy = getattr(module, "_psilora_no_lora_autograd_bridge_proxy", None)
    if proxy is not None and proxy.grad is not None:
        proxy.grad = None


def _ensure_bridge_proxy(module, out_tensor: torch.Tensor) -> torch.Tensor:
    proxy = getattr(module, "_psilora_no_lora_autograd_bridge_proxy", None)
    if proxy is None or proxy.device != out_tensor.device or proxy.dtype != out_tensor.dtype:
        proxy = torch.zeros(
            (),
            device=out_tensor.device,
            dtype=out_tensor.dtype,
            requires_grad=True,
        )
        setattr(module, "_psilora_no_lora_autograd_bridge_proxy", proxy)
    return proxy


def apply_no_lora_autograd_bridge(module, output):
    if not bool(getattr(module, "_psilora_no_lora_autograd_bridge_enabled", False)):
        return output

    def _bridge(out_tensor: torch.Tensor) -> torch.Tensor:
        proxy = _ensure_bridge_proxy(module, out_tensor)
        return NoLoraParamGradBridgeFn.apply(out_tensor, proxy)

    if torch.is_tensor(output):
        return _bridge(output)

    if isinstance(output, tuple) and output and torch.is_tensor(output[0]):
        return (_bridge(output[0]), *output[1:])

    return output
