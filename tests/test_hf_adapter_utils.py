import logging
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("peft")

from async_lora_for_hf import AsyncNoGradLoRALinear
from hf_adapter_utils import (
    HFProfilerCallback,
    _optimizer_state_tensor_bytes,
    build_hf_runtime_profiler,
    wrap_hf_model_with_lora,
)
from svdlora_for_hf import SVDLoRALinear
from runtime_profiler import RuntimeProfiler, RuntimeProfilerConfig


class _WrappedPeftModel(torch.nn.Module):
    def __init__(self, base_model: torch.nn.Module):
        super().__init__()
        self.base_model = base_model

    def print_trainable_parameters(self):
        return None


def _make_training_args(**overrides):
    defaults = dict(
        adapter_method="lora",
        adapter_optimizer="psilora_async",
        target_modules="linear",
        lora_rank=4,
        lora_alpha=4,
        lora_dropout=0.0,
        gradient_checkpointing=False,
        psilora_async_no_lora_autograd_grads=True,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def test_runtime_profiler_uses_rank_local_output_paths(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("RANK", "1")
    args = SimpleNamespace(
        profile_runtime=True,
        profile_output_file=str(tmp_path / "profile.json"),
        profile_csv_output_file=str(tmp_path / "profile.csv"),
        profile_warmup_steps=20,
        profile_trace_steps=0,
        profile_trace_dir=None,
        output_dir=str(tmp_path),
    )

    profiler = build_hf_runtime_profiler(args, profile_name="rank_test")

    assert profiler is not None
    assert profiler.output_file == tmp_path / "profile.rank1.json"
    assert profiler.csv_output_file == tmp_path / "profile.rank1.csv"


def test_optimizer_state_tensor_bytes_unwraps_and_deduplicates() -> None:
    parameter = torch.nn.Parameter(torch.ones(2))
    shared_state = torch.ones(3, dtype=torch.float32)
    inner = SimpleNamespace(state={parameter: {"exp_avg": shared_state, "alias": shared_state}})
    wrapped = SimpleNamespace(optimizer=inner)

    assert _optimizer_state_tensor_bytes(wrapped) == 12


@pytest.mark.parametrize("wrapped", [False, True])
def test_profiler_callback_records_inner_optimizer_runtime_metrics(wrapped):
    records, ended, called = [], [], []

    def get_metrics():
        called.append(True)
        return {"metric_factor_time_s": .01, "projection_time_s": .02}

    inner = SimpleNamespace(state={}, get_runtime_metrics=get_metrics)
    optimizer = SimpleNamespace(optimizer=inner) if wrapped else inner
    profiler = SimpleNamespace(record_step_metrics=records.append, end_step=lambda: ended.append(True))
    HFProfilerCallback(profiler).on_step_end(None, None, None, optimizer=optimizer)
    assert called == [True]
    assert records[0] == {"metric_factor_time_s": .01, "projection_time_s": .02}
    assert records[1]["optimizer_state_tensor_bytes"] == 0
    assert ended == [True]


def test_profiler_records_actual_optimizer_clipping_and_dtypes(tmp_path) -> None:
    profiler = RuntimeProfiler(RuntimeProfilerConfig(
        enabled=True, output_file=str(tmp_path / "profile.json"),
    ))
    callback = HFProfilerCallback(profiler)
    model = torch.nn.Linear(3, 2)
    optimizer = SimpleNamespace(
        defaults={"max_grad_norm": 1.0, "betas": (0.0, 0.95)},
        param_groups=[{"params": list(model.parameters()), "max_grad_norm": 1.0}],
    )
    args = SimpleNamespace(max_grad_norm=0.0, psilora_clip_norm_mode="bf16_output")
    callback.on_train_begin(args, None, None, model=model, optimizer=SimpleNamespace(optimizer=optimizer))
    report = profiler.finalize()
    metadata = report["metadata"]
    assert metadata["training_settings"]["max_grad_norm"] == 0.0
    assert metadata["optimizer_settings_at_train_begin"]["defaults"]["max_grad_norm"] == 1.0
    assert metadata["optimizer_settings_at_train_begin"]["defaults"]["betas"] == [0.0, 0.95]
    assert "params" not in metadata["optimizer_settings_at_train_begin"]["parameter_groups"][0]
    assert metadata["trainable_parameter_dtypes"] == ["torch.float32"]


@pytest.mark.parametrize("adapter_optimizer", ["psilora_async", "f3_psilora"])
def test_wrap_hf_model_registers_async_no_grad_custom_module_when_flag_enabled(
    monkeypatch: pytest.MonkeyPatch,
    adapter_optimizer: str,
) -> None:
    captured: dict = {}

    def fake_get_peft_model(model, peft_config):
        custom_modules = getattr(peft_config, "_custom_modules", None) or {}
        captured["custom_modules"] = dict(custom_modules)
        return _WrappedPeftModel(model)

    monkeypatch.setattr("hf_adapter_utils.get_peft_model", fake_get_peft_model)

    args = _make_training_args(
        adapter_optimizer=adapter_optimizer,
        psilora_async_no_lora_autograd_grads=True,
    )
    model = torch.nn.Linear(4, 3)
    wrapped = wrap_hf_model_with_lora(
        model,
        args,
        task_type="SEQ_CLS",
        log=logging.getLogger(__name__),
    )

    assert isinstance(wrapped, _WrappedPeftModel)
    custom_modules = captured["custom_modules"]
    assert torch.nn.Linear in custom_modules
    assert custom_modules[torch.nn.Linear] is AsyncNoGradLoRALinear


def test_wrap_hf_model_does_not_register_async_no_grad_custom_module_when_flag_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_get_peft_model(model, peft_config):
        custom_modules = getattr(peft_config, "_custom_modules", None) or {}
        captured["custom_modules"] = dict(custom_modules)
        return _WrappedPeftModel(model)

    monkeypatch.setattr("hf_adapter_utils.get_peft_model", fake_get_peft_model)

    args = _make_training_args(psilora_async_no_lora_autograd_grads=False)
    model = torch.nn.Linear(4, 3)
    wrapped = wrap_hf_model_with_lora(
        model,
        args,
        task_type="SEQ_CLS",
        log=logging.getLogger(__name__),
    )

    assert isinstance(wrapped, _WrappedPeftModel)
    custom_modules = captured["custom_modules"]
    assert torch.nn.Linear not in custom_modules


def test_wrap_hf_model_registers_sync_scaled_no_grad_custom_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    def fake_get_peft_model(model, peft_config):
        custom_modules = getattr(peft_config, "_custom_modules", None) or {}
        captured["custom_modules"] = dict(custom_modules)
        return _WrappedPeftModel(model)

    monkeypatch.setattr("hf_adapter_utils.get_peft_model", fake_get_peft_model)
    args = _make_training_args(
        adapter_optimizer="scaled_psilora",
        psilora_no_lora_autograd_grads=True,
    )

    wrap_hf_model_with_lora(
        torch.nn.Linear(4, 3),
        args,
        task_type="SEQ_CLS",
        log=logging.getLogger(__name__),
    )

    assert captured["custom_modules"][torch.nn.Linear] is AsyncNoGradLoRALinear


def test_wrap_hf_model_enables_native_dora_parameterization() -> None:
    args = _make_training_args(
        adapter_method="dora",
        adapter_optimizer="default",
        target_modules="0",
    )

    model = wrap_hf_model_with_lora(
        torch.nn.Sequential(torch.nn.Linear(4, 3, bias=False)),
        args,
        task_type="SEQ_CLS",
        log=logging.getLogger(__name__),
    )
    module = model.base_model.model[0]

    assert module.use_dora["default"] is True
    assert "default" in module.lora_magnitude_vector
    assert module.lora_magnitude_vector["default"].weight.requires_grad is True

    loss = module(torch.randn(5, 4)).square().mean()
    loss.backward()

    assert torch.isfinite(module.lora_B["default"].weight.grad).all()
    assert torch.isfinite(module.lora_magnitude_vector["default"].weight.grad).all()


def test_svdlora_hf_module_freezes_peft_lora_factors_and_backprops_through_lora_w() -> None:
    from peft import LoraConfig, get_peft_model

    peft_config = LoraConfig(
        target_modules=["0"],
        r=2,
        lora_alpha=2,
        lora_dropout=0.0,
    )
    peft_config._register_custom_module({torch.nn.Linear: SVDLoRALinear})
    model = get_peft_model(
        torch.nn.Sequential(torch.nn.Linear(4, 3, bias=False)),
        peft_config,
    )

    requires_grad = {name: parameter.requires_grad for name, parameter in model.named_parameters()}

    assert requires_grad["base_model.model.0.lora_A.default.weight"] is False
    assert requires_grad["base_model.model.0.lora_B.default.weight"] is False
    assert requires_grad["base_model.model.0.lora_W.default.weight"] is True

    loss = model(torch.randn(5, 4)).sum()
    loss.backward()

    trainable_grads = {
        name: parameter.grad
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    assert set(trainable_grads) == {"base_model.model.0.lora_W.default.weight"}
    assert trainable_grads["base_model.model.0.lora_W.default.weight"] is not None
