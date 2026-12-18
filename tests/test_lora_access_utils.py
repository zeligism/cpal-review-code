
import pytest
import torch
import torch.nn as nn

from psilora.lora_access import (
    get_base_weight,
    get_lora_weights,
    is_lora_module,
    iter_lora_modules,
    list_adapter_names,
    resolve_adapter_name,
)


class TensorStyleLoRAModule(nn.Module):
    def __init__(self, in_features: int = 4, out_features: int = 3, rank: int = 2):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.lora_A = nn.Parameter(torch.randn(rank, in_features))
        self.lora_B = nn.Parameter(torch.randn(out_features, rank))


class PeftStyleLoRAModule(nn.Module):
    def __init__(
        self,
        adapter_names_A: list[str],
        adapter_names_B: list[str],
        active_adapters: list[str] | None = None,
    ):
        super().__init__()
        in_features = 4
        out_features = 3
        rank = 2
        self.base_layer = nn.Linear(in_features, out_features, bias=False)
        self.lora_A = nn.ModuleDict({name: nn.Linear(in_features, rank, bias=False) for name in adapter_names_A})
        self.lora_B = nn.ModuleDict({name: nn.Linear(rank, out_features, bias=False) for name in adapter_names_B})
        shared_names = set(adapter_names_A) & set(adapter_names_B)
        self.r = {name: rank for name in shared_names}
        self.active_adapters = list(active_adapters or [])

    def get_base_layer(self):
        return self.base_layer


class BaseWeightByAttribute(nn.Module):
    def __init__(self):
        super().__init__()
        self.base_layer = nn.Linear(5, 6, bias=False)


class DirectWeightOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(3, 3))


class NoWeightModule(nn.Module):
    pass


def test_is_lora_module_and_iter() -> None:
    class Container(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4)
            self.tensor_lora = TensorStyleLoRAModule()
            self.block = nn.Module()
            self.block.peft_lora = PeftStyleLoRAModule(["default"], ["default"])

    model = Container()
    module_names = [name for name, _ in iter_lora_modules(model)]

    assert "tensor_lora" in module_names
    assert "block.peft_lora" in module_names
    assert not is_lora_module(model.linear)
    assert is_lora_module(model.tensor_lora)


def test_adapter_name_listing_and_resolution() -> None:
    peft_module = PeftStyleLoRAModule(
        adapter_names_A=["default", "zeta", "orphan"],
        adapter_names_B=["default", "zeta"],
        active_adapters=["missing", "zeta", "default"],
    )
    assert list_adapter_names(peft_module) == ["default", "zeta"]
    assert resolve_adapter_name(peft_module) == "zeta"
    assert resolve_adapter_name(peft_module, adapter_name="default") == "default"
    with pytest.raises(ValueError):
        resolve_adapter_name(peft_module, adapter_name="missing")

    peft_default = PeftStyleLoRAModule(
        adapter_names_A=["default", "beta"],
        adapter_names_B=["default", "beta"],
        active_adapters=["missing"],
    )
    assert resolve_adapter_name(peft_default) == "default"

    peft_sorted = PeftStyleLoRAModule(
        adapter_names_A=["beta", "alpha"],
        adapter_names_B=["alpha", "beta"],
        active_adapters=[],
    )
    assert resolve_adapter_name(peft_sorted) == "alpha"

    tensor_module = TensorStyleLoRAModule()
    assert list_adapter_names(tensor_module) == []
    assert resolve_adapter_name(tensor_module) is None


def test_get_lora_weights() -> None:
    tensor_module = TensorStyleLoRAModule()
    tensor_A, tensor_B = get_lora_weights(tensor_module)
    assert tensor_A is tensor_module.lora_A
    assert tensor_B is tensor_module.lora_B

    peft_module = PeftStyleLoRAModule(
        adapter_names_A=["default", "zeta"],
        adapter_names_B=["default", "zeta"],
        active_adapters=["zeta"],
    )
    active_A, active_B = get_lora_weights(peft_module)
    assert active_A is peft_module.lora_A["zeta"].weight
    assert active_B is peft_module.lora_B["zeta"].weight

    default_A, default_B = get_lora_weights(peft_module, adapter_name="default")
    assert default_A is peft_module.lora_A["default"].weight
    assert default_B is peft_module.lora_B["default"].weight

    with pytest.raises(ValueError):
        get_lora_weights(peft_module, "missing")


def test_get_base_weight() -> None:
    peft_module = PeftStyleLoRAModule(
        adapter_names_A=["default"],
        adapter_names_B=["default"],
        active_adapters=["default"],
    )
    assert get_base_weight(peft_module) is peft_module.base_layer.weight

    attr_wrapper = BaseWeightByAttribute()
    assert get_base_weight(attr_wrapper) is attr_wrapper.base_layer.weight

    direct_weight = DirectWeightOnly()
    assert get_base_weight(direct_weight) is direct_weight.weight

    with pytest.raises(ValueError):
        get_base_weight(NoWeightModule())
