import functools
import logging
import os
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import TrainerCallback

from lora_one_for_hf import initialize_lora_one
from optimizer_resource_accounting import OPTIMIZER_STORAGE_ACCOUNTING, optimizer_storage_bytes
from psilora_training_args import resolve_adapter_config, resolve_svdlora_hyperparams

try:
    from runtime_profiler import RuntimeProfiler
except ImportError:  # pragma: no cover - package-mode import path
    from src.runtime_profiler import RuntimeProfiler


def _parse_target_modules(target_modules: str) -> list[str]:
    modules = [target_module.strip() for target_module in target_modules.split(",") if target_module.strip()]
    if not modules:
        raise ValueError("Adapter methods require at least one non-empty target module.")
    return modules


def _register_svdlora_modules(peft_config) -> None:
    from torch.nn import Linear
    from svdlora_for_hf import SVDLoRALinear

    custom_modules = {Linear: SVDLoRALinear}

    try:
        from transformers.pytorch_utils import Conv1D

        custom_modules[Conv1D] = SVDLoRALinear
    except Exception:
        pass

    peft_config._register_custom_module(custom_modules)


def _register_async_no_grad_lora_modules(peft_config) -> None:
    from torch.nn import Linear
    from async_lora_for_hf import AsyncNoGradLoRALinear

    custom_modules = {Linear: AsyncNoGradLoRALinear}

    try:
        from transformers.pytorch_utils import Conv1D

        custom_modules[Conv1D] = AsyncNoGradLoRALinear
    except Exception:
        pass

    peft_config._register_custom_module(custom_modules)


def _configure_svdlora_projection(training_args) -> None:
    from svdlora_for_hf import set_svdlora_projection_config

    svdlora_hparams = resolve_svdlora_hyperparams(training_args)
    set_svdlora_projection_config(
        projection_backend=svdlora_hparams.projection_backend,
        singular_value_power=svdlora_hparams.singular_value_power,
        randomized_oversample=svdlora_hparams.randomized_oversample,
        randomized_niter=svdlora_hparams.randomized_niter,
        lanczos_maxiter=svdlora_hparams.lanczos_maxiter,
        lanczos_tol=svdlora_hparams.lanczos_tol,
        projection_fallback_to_full=svdlora_hparams.projection_fallback_to_full,
    )


def _uses_no_grad_custom_modules(training_args, adapter_config) -> bool:
    variant = adapter_config.psilora_variant
    if variant == "scaled_psilora":
        return bool(getattr(training_args, "psilora_no_lora_autograd_grads", False))
    if variant not in {"psilora_async", "scaled_psilora_async", "f3_psilora"}:
        return False
    return bool(getattr(training_args, "psilora_async_no_lora_autograd_grads", True))


def wrap_hf_model_with_lora(
    model,
    training_args,
    *,
    task_type: str,
    log: logging.Logger,
    fan_in_fan_out: bool = False,
    modules_to_save: list[str] | None = None,
):
    adapter_config = resolve_adapter_config(training_args)
    if not adapter_config.enabled:
        return model

    log.info("-----> Using %s", "DoRA" if adapter_config.method == "dora" else "LoRA")
    peft_kwargs = {
        "task_type": task_type,
        "target_modules": _parse_target_modules(training_args.target_modules),
        "r": training_args.lora_rank,
        "lora_alpha": training_args.lora_alpha,
        "lora_dropout": training_args.lora_dropout,
        "use_dora": adapter_config.method == "dora",
    }
    if fan_in_fan_out:
        peft_kwargs["fan_in_fan_out"] = True
    if modules_to_save is not None:
        peft_kwargs["modules_to_save"] = modules_to_save

    peft_config = LoraConfig(**peft_kwargs)

    if training_args.gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )

    if adapter_config.uses_svdlora_custom_modules:
        _configure_svdlora_projection(training_args)
        _register_svdlora_modules(peft_config)
    elif _uses_no_grad_custom_modules(training_args, adapter_config):
        _register_async_no_grad_lora_modules(peft_config)

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model


def maybe_initialize_hf_lora_one(model, train_dataset, data_collator, training_args, log: logging.Logger) -> None:
    adapter_config = resolve_adapter_config(training_args)
    if not adapter_config.uses_lora_one_init:
        return

    log.info("-----> Using LoRA-One")
    initialize_lora_one(
        model=model,
        train_dataset=train_dataset,
        data_collator=data_collator,
        training_args=training_args,
        log=log,
    )


def build_hf_runtime_profiler(training_args, *, profile_name: str) -> RuntimeProfiler | None:
    if not training_args.profile_runtime:
        return None

    profiler = RuntimeProfiler.from_dict(
        {
            "enabled": True,
            "output_file": training_args.profile_output_file,
            "csv_output_file": training_args.profile_csv_output_file,
            "warmup_steps": training_args.profile_warmup_steps,
            "trace_steps": training_args.profile_trace_steps,
            "trace_dir": training_args.profile_trace_dir,
        },
        profile_name=profile_name,
    )
    profiler.with_output_defaults(Path(training_args.output_dir))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        rank = int(os.environ.get("RANK", "0"))
        profiler.output_file = _append_rank_suffix(profiler.output_file, rank)
        profiler.csv_output_file = _append_rank_suffix(profiler.csv_output_file, rank)
        if profiler.trace_dir is not None:
            profiler.trace_dir = profiler.trace_dir / f"rank{rank}"
    return profiler


def _append_rank_suffix(path: Path | None, rank: int) -> Path | None:
    if path is None:
        return None
    return path.with_name(f"{path.stem}.rank{rank}{path.suffix}")


def _optimizer_state_tensor_bytes(optimizer) -> int:
    # Compatibility name; schema v3 counts unique storage recursively, including descriptors.
    return optimizer_storage_bytes(optimizer)["optimizer_state_storage_bytes"]


class HFProfilerCallback(TrainerCallback):
    def __init__(self, profiler: RuntimeProfiler):
        self.profiler = profiler

    def on_train_begin(self, args, state, control, **kwargs):
        self.profiler.metadata["optimizer_storage_accounting"] = OPTIMIZER_STORAGE_ACCOUNTING
        # Record effective parser defaults without collecting tokens or other secrets.
        names = (
            "learning_rate", "learning_rate_for_non_lora", "optim", "momentum",
            "adam_beta1", "adam_beta2", "adam_epsilon", "max_grad_norm", "weight_decay",
            "lora_rank", "lora_alpha", "lora_dropout", "target_modules", "adapter_method",
            "adapter_optimizer", "bf16", "gradient_checkpointing", "lr_scheduler_type",
            "warmup_ratio", "seed", "per_device_train_batch_size", "gradient_accumulation_steps",
        )
        self.profiler.metadata["training_settings"] = {
            name: getattr(args, name).value if hasattr(getattr(args, name), "value") else getattr(args, name)
            for name in (*names, *(name for name in vars(args) if name.startswith("psilora_")))
            if hasattr(args, name)
        }
        model = kwargs.get("model")
        if model is not None:
            self.profiler.metadata["trainable_parameter_dtypes"] = sorted({
                str(parameter.dtype) for parameter in model.parameters() if parameter.requires_grad
            })
        optimizer = kwargs.get("optimizer")
        inner = getattr(optimizer, "optimizer", optimizer)
        if inner is not None:
            # Capture the actual custom clipping threshold: HF's max_grad_norm is
            # disabled after transferring the original threshold to PSI-LoRA.
            def setting(value):
                if isinstance(value, (str, bool, int, float)) or value is None:
                    return value
                if isinstance(value, (tuple, list)):
                    return [setting(item) for item in value]
                if isinstance(value, dict):
                    return {key: setting(item) for key, item in value.items() if key != "params"}
                return str(type(value).__name__)

            self.profiler.metadata["optimizer_settings_at_train_begin"] = {
                "class": type(inner).__name__,
                "defaults": setting(getattr(inner, "defaults", {})),
                "parameter_groups": setting(getattr(inner, "param_groups", [])),
                "adam_args_for_other_parameters": setting(getattr(inner, "adam_args_for_other_parameters", None)),
            }
        if torch.cuda.is_available():
            self.profiler.metadata["cuda_device_name"] = torch.cuda.get_device_name()
        self.profiler.start()

    def on_step_begin(self, args, state, control, **kwargs):
        optimizer = kwargs.get("optimizer")
        if optimizer is not None:
            _wrap_optimizer_step_for_runtime_profiler(optimizer, self.profiler)
        self.profiler.start_step(global_step=state.global_step)

    def on_step_end(self, args, state, control, **kwargs):
        optimizer = kwargs.get("optimizer")
        trainer = kwargs.get("trainer")
        if optimizer is None and trainer is not None:
            optimizer = getattr(trainer, "optimizer", None)
        inner_optimizer = getattr(optimizer, "optimizer", optimizer)
        get_metrics = getattr(inner_optimizer, "get_runtime_metrics", None) if inner_optimizer is not None else None
        if callable(get_metrics):
            self.profiler.record_step_metrics(get_metrics())
        if optimizer is not None:
            storage = optimizer_storage_bytes(optimizer)
            self.profiler.record_step_metrics(
                {**storage, "optimizer_state_tensor_bytes": storage["optimizer_state_storage_bytes"]}
            )
        self.profiler.end_step()

    def on_train_end(self, args, state, control, **kwargs):
        self.profiler.finalize()


def instrument_hf_trainer_with_runtime_profiler(trainer, profiler: RuntimeProfiler | None) -> None:
    if profiler is None:
        return

    _wrap_trainer_compute_loss_for_runtime_profiler(trainer, profiler)
    _wrap_trainer_backward_for_runtime_profiler(trainer, profiler)
    if getattr(trainer, "optimizer", None) is not None:
        _wrap_optimizer_step_for_runtime_profiler(trainer.optimizer, profiler)
    trainer.add_callback(HFProfilerCallback(profiler=profiler))


def get_hf_optimizer_preconditioner_metrics(trainer) -> dict[str, float | int]:
    optimizer = getattr(trainer, "optimizer", None)
    inner_optimizer = getattr(optimizer, "optimizer", optimizer)
    get_metrics = getattr(inner_optimizer, "get_preconditioner_metrics", None)
    metrics = get_metrics() if callable(get_metrics) else {}
    clip_norm_mode = getattr(inner_optimizer, "defaults", {}).get("clip_norm_mode")
    local_grad_norm = getattr(inner_optimizer, "_last_clip_total_norm", None)
    if clip_norm_mode in {"bf16_output", "factor_norm", "lora_norm"} and local_grad_norm is not None:
        metrics = {
            **metrics,
            "grad_norm": float(local_grad_norm),
            "local_grad_norm": float(local_grad_norm),
        }
    return metrics


def instrument_hf_trainer_with_optimizer_metrics(trainer) -> None:
    if getattr(trainer, "_optimizer_metrics_log_wrapped", False):
        return
    original_log = trainer.log

    @functools.wraps(original_log)
    def wrapped_log(logs, *args, **kwargs):
        optimizer_metrics = get_hf_optimizer_preconditioner_metrics(trainer)
        if optimizer_metrics:
            logs = {**logs, **optimizer_metrics}
        return original_log(logs, *args, **kwargs)

    trainer.log = wrapped_log
    trainer._optimizer_metrics_log_wrapped = True


def _wrap_trainer_compute_loss_for_runtime_profiler(trainer, profiler: RuntimeProfiler) -> None:
    if getattr(trainer, "_runtime_profiler_compute_loss_wrapped", False):
        return
    original_compute_loss = getattr(trainer, "compute_loss", None)
    if not callable(original_compute_loss):
        return
    if getattr(original_compute_loss, "_runtime_profiler_wrapped", False):
        return

    @functools.wraps(original_compute_loss)
    def wrapped_compute_loss(*args, **kwargs):
        start_time = time.perf_counter()
        try:
            return original_compute_loss(*args, **kwargs)
        finally:
            profiler.record_phase_time("forward", time.perf_counter() - start_time)

    wrapped_compute_loss._runtime_profiler_wrapped = True
    try:
        trainer.compute_loss = wrapped_compute_loss
        trainer._runtime_profiler_compute_loss_wrapped = True
    except Exception:
        return


def _wrap_trainer_backward_for_runtime_profiler(trainer, profiler: RuntimeProfiler) -> None:
    accelerator = getattr(trainer, "accelerator", None)
    if accelerator is None:
        return
    if getattr(accelerator, "_runtime_profiler_backward_wrapped", False):
        return
    original_backward = getattr(accelerator, "backward", None)
    if not callable(original_backward):
        return
    if getattr(original_backward, "_runtime_profiler_wrapped", False):
        return

    @functools.wraps(original_backward)
    def wrapped_backward(*args, **kwargs):
        start_time = time.perf_counter()
        try:
            return original_backward(*args, **kwargs)
        finally:
            profiler.record_phase_time("backward", time.perf_counter() - start_time)

    wrapped_backward._runtime_profiler_wrapped = True
    try:
        accelerator.backward = wrapped_backward
        accelerator._runtime_profiler_backward_wrapped = True
    except Exception:
        return


def _wrap_optimizer_step_for_runtime_profiler(optimizer, profiler: RuntimeProfiler) -> None:
    if getattr(optimizer, "_runtime_profiler_step_wrapped", False):
        return
    original_step = getattr(optimizer, "step", None)
    if not callable(original_step):
        return
    if getattr(original_step, "_runtime_profiler_wrapped", False):
        return

    @functools.wraps(original_step)
    def wrapped_step(*args, **kwargs):
        start_time = time.perf_counter()
        try:
            return original_step(*args, **kwargs)
        finally:
            profiler.record_phase_time("optimizer", time.perf_counter() - start_time)

    wrapped_step._runtime_profiler_wrapped = True
    try:
        optimizer.step = wrapped_step
        optimizer._runtime_profiler_step_wrapped = True
    except Exception:
        return


def build_hf_callbacks(training_args, log: logging.Logger) -> list:
    adapter_config = resolve_adapter_config(training_args)
    if not adapter_config.uses_svdlora_custom_modules:
        return []

    if adapter_config.uses_svdlora_fista_callback:
        log.info("-----> Using SVDLoRA with FISTA")
        from svdlora_for_hf import SVDFISTACallback

        return [SVDFISTACallback(momentum=training_args.momentum)]

    log.info("-----> Using SVDLoRA")
    from svdlora_for_hf import SVDCallback

    return [SVDCallback]
