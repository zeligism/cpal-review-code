from collections import defaultdict
import threading

import torch
import torch.nn as nn
import torch.optim as optim

from ..lora_access import get_lora_weights as resolve_lora_weights
from ..lora_access import is_lora_module, resolve_adapter_name
from ..utils import low_rank_sum
from .common import PSILORA_MODULE_KEY, logger


CLIP_NORM_MODES = ("fp32", "bf16_output", "factor_norm", "lora_norm")


def _resolve_lora_scaling(module: nn.Module) -> float:
    scaling = getattr(module, "scaling", 1.0)
    if isinstance(scaling, (int, float)):
        return float(scaling)
    if hasattr(scaling, "keys") and hasattr(scaling, "__getitem__"):
        adapter_name = resolve_adapter_name(module)
        if adapter_name is not None and adapter_name in scaling:
            return float(scaling[adapter_name])
    return 1.0


class LoRAFactorBatch:
    """Accumulated LoRA factors for one module between optimizer steps."""

    def __init__(
        self,
        inputs: list[torch.Tensor] | None = None,
        grad_outputs: list[torch.Tensor] | None = None,
    ) -> None:
        self.pending_inputs: list[torch.Tensor] = []
        self.inputs: list[torch.Tensor] = list(inputs or [])
        self.grad_outputs: list[torch.Tensor] = list(grad_outputs or [])

    def __len__(self) -> int:
        return min(len(self.inputs), len(self.grad_outputs))

    @property
    def latest_input(self) -> torch.Tensor | None:
        return self.inputs[-1] if self.inputs else None

    @property
    def latest_grad_output(self) -> torch.Tensor | None:
        return self.grad_outputs[-1] if self.grad_outputs else None

    def clear(self) -> None:
        self.pending_inputs.clear()
        self.inputs.clear()
        self.grad_outputs.clear()

    def drain(self) -> "LoRAFactorBatch":
        batch = LoRAFactorBatch(self.inputs[:], self.grad_outputs[:])
        self.clear()
        return batch

    def save_input(self, input: torch.Tensor, *, replace_unmatched: bool) -> None:
        if replace_unmatched and self.pending_inputs:
            self.pending_inputs[-1] = input
        else:
            self.pending_inputs.append(input)

    def save_grad_output(
        self,
        grad_output: torch.Tensor,
        *,
        fallback_input: torch.Tensor | None = None,
        row_limit: int | None = None,
    ) -> torch.Tensor | None:
        input = self.pending_inputs.pop() if self.pending_inputs else fallback_input
        if input is None:
            return None
        self.inputs.append(input)
        self.grad_outputs.append(grad_output)
        self.trim_(row_limit)
        return input

    def trim_(self, row_limit: int | None) -> None:
        if row_limit is None or row_limit <= 0:
            return
        total_rows = sum(int(input.shape[0]) for input in self.inputs)
        while len(self.inputs) > 1 and total_rows - int(self.inputs[0].shape[0]) >= row_limit:
            total_rows -= int(self.inputs[0].shape[0])
            self.inputs.pop(0)
            self.grad_outputs.pop(0)
        if self.inputs and total_rows > row_limit:
            logger.warning("Accumulated factor rows exceeded max limit, truncating oldest samples.")
            excess = total_rows - row_limit
            self.inputs[0] = self.inputs[0][excess:, :]
            self.grad_outputs[0] = self.grad_outputs[0][excess:, :]

    def tensors(
        self,
        *,
        target_device: torch.device | None = None,
        target_dtype: torch.dtype | None = None,
        input_scale: float = 1.0,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        pair_count = len(self)
        if pair_count == 0:
            return None, None

        def move(tensor: torch.Tensor) -> torch.Tensor:
            if target_device is None and target_dtype is None:
                return tensor
            kwargs = {}
            if target_device is not None:
                kwargs["device"] = target_device
            if target_dtype is not None:
                kwargs["dtype"] = target_dtype
            return tensor.to(**kwargs)

        if pair_count == 1:
            input = move(self.inputs[0])
            grad_output = move(self.grad_outputs[0])
        else:
            input = move(torch.cat(self.inputs[:pair_count], dim=0))
            grad_output = move(torch.cat(self.grad_outputs[:pair_count], dim=0))
        if input_scale != 1.0:
            input = input.mul(input_scale)
        return input, grad_output

    def grad_norm_square(
        self,
        *,
        metric_in: torch.Tensor | None = None,
        metric_out: torch.Tensor | None = None,
        clip_norm_mode: str = "fp32",
        return_tensor: bool = False,
    ) -> float | torch.Tensor:
        if metric_in is not None and metric_out is not None:
            total = 0.0
            inv_metric_in = metric_in.pow(-1).view(1, -1)
            inv_metric_out = metric_out.pow(-1).view(1, -1)
            for input, grad_output in zip(self.inputs, self.grad_outputs):
                input_cov = torch.sum(input.square() * inv_metric_in, dim=1)
                grad_output_cov = torch.sum(grad_output.square() * inv_metric_out, dim=1)
                total += torch.sum(input_cov * grad_output_cov).item()
            return total

        if clip_norm_mode not in {"fp32", "bf16_output", "factor_norm"}:
            raise ValueError(f"Unsupported clipping norm mode: {clip_norm_mode!r}.")

        if clip_norm_mode == "factor_norm":
            input_norm_sq: torch.Tensor | None = None
            grad_output_norm_sq: torch.Tensor | None = None
            for input, grad_output in zip(self.inputs, self.grad_outputs):
                acc_dtype = torch.float64 if input.dtype == torch.float64 else torch.float32
                in_sq = torch.linalg.vector_norm(input, dtype=acc_dtype).square()
                out_sq = torch.linalg.vector_norm(grad_output, dtype=acc_dtype).square()
                input_norm_sq = in_sq if input_norm_sq is None else input_norm_sq.add(in_sq)
                grad_output_norm_sq = (
                    out_sq if grad_output_norm_sq is None else grad_output_norm_sq.add(out_sq)
                )
            if input_norm_sq is None or grad_output_norm_sq is None:
                return 0.0
            norm_square = grad_output_norm_sq * input_norm_sq
            return norm_square if return_tensor else norm_square.item()

        grad_weight = None
        for input, grad_output in zip(self.inputs, self.grad_outputs):
            if clip_norm_mode == "bf16_output":
                next_grad_weight = (
                    grad_output.to(dtype=torch.bfloat16).T
                    @ input.to(dtype=torch.bfloat16)
                ).to(dtype=torch.float32)
            else:
                next_grad_weight = grad_output.to(dtype=torch.float32).T @ input.to(dtype=torch.float32)
            grad_weight = next_grad_weight if grad_weight is None else grad_weight.add(next_grad_weight)
        if grad_weight is None:
            return 0.0
        norm_square = grad_weight.to(dtype=torch.float32).square().sum()
        return norm_square if return_tensor else norm_square.item()

    def lora_grad_norm_square(
        self,
        weight_in: torch.Tensor,
        weight_out: torch.Tensor,
        *,
        scaling: float = 1.0,
        return_tensor: bool = False,
    ) -> float | torch.Tensor:
        if len(self) == 0:
            return 0.0
        grad_in: torch.Tensor | None = None
        grad_out: torch.Tensor | None = None
        acc_dtype = torch.float64 if weight_in.dtype == torch.float64 else torch.float32
        for input, grad_output in zip(self.inputs, self.grad_outputs):
            if input.dtype == torch.bfloat16 and grad_output.dtype == torch.bfloat16:
                w_in = weight_in.detach().to(device=input.device, dtype=torch.bfloat16)
                w_out = weight_out.detach().to(device=grad_output.device, dtype=torch.bfloat16)
                next_in = ((grad_output @ w_out).T @ input).to(dtype=acc_dtype)
                next_out = (grad_output.T @ (input @ w_in.T)).to(dtype=acc_dtype)
            else:
                w_in = weight_in.detach().to(device=input.device, dtype=acc_dtype)
                w_out = weight_out.detach().to(device=grad_output.device, dtype=acc_dtype)
                x = input.to(dtype=acc_dtype)
                s = grad_output.to(dtype=acc_dtype)
                next_in = (s @ w_out).T @ x
                next_out = s.T @ (x @ w_in.T)
            grad_in = next_in if grad_in is None else grad_in.add_(next_in)
            grad_out = next_out if grad_out is None else grad_out.add_(next_out)
        if grad_in is None or grad_out is None:
            return 0.0
        norm_square = grad_in.square().sum() + grad_out.square().sum()
        if scaling != 1.0:
            norm_square = norm_square * (float(scaling) ** 2)
        return norm_square if return_tensor else norm_square.item()


class PSILoraOptimizerBase(optim.Optimizer):
    def __init__(
        self,
        params,
        defaults,
        *,
        model_context: nn.Module,
    ):
        params, resolved_model = self._resolve_params_and_model(params, model_context=model_context)

        if isinstance(resolved_model, nn.DataParallel):
            logger.warning(
                "Detected torch.nn.DataParallel wrapping. This is slower and can be fragile with hooks. "
                "Prefer DDP via `torchrun` (recommended) or `accelerate launch` to avoid DataParallel. "
                "This optimizer keeps best-effort DataParallel support for robustness."
            )

        self.model = resolved_model
        super().__init__(params, defaults)

        self.lora_modules: dict[str, nn.Module] = {}
        self.other_parameters: dict[str, nn.Parameter] = {}
        # NOTE: when running with `torch.nn.DataParallel`, the model is replicated per device.
        # Hooks execute on replica module objects, which won't match the original module object id.
        # To avoid mismatches at `step()`, we save inputs/grad_outputs by a stable key stored on the module.
        self.inputs: dict[str, torch.Tensor] = {}
        self.grad_outputs: dict[str, torch.Tensor] = {}
        self._factor_batches: defaultdict[str, LoRAFactorBatch] = defaultdict(LoRAFactorBatch)
        self.is_stale_grad_outputs: defaultdict[str, bool] = defaultdict(lambda: True)
        self._hook_lock = threading.Lock()

        # Handle gradient accumulation internally
        # NOTE: gradient accumulation and compression are experimental and have not yet
        # shown improvements (though lorsum seems to be the least bad compression, yay).
        # I'm keeping the implementation intact for the interested reader.
        self.num_grad_accumulated = 0
        self.accumulated_vectors_limit = 2 ** 14  # to limit memory usage
        self.loss_reduction = "mean"
        self.grad_compression_ratio = 0.5  # TODO: add min compression size to avoid compressing small batches (e.g., last batch). Use `self._cached_batch_size`, for example.
        self.grad_compression_method = "none"  # "none", "lorsum", "sample_idx", "sketch", "sketch_centered"
        self._cached_batch_size = None
        self.fallback_step_count = 0

        # Initialize the model and its parameters
        other_parameters_set = set(self.model.parameters())
        for name, module in self.model.named_modules():
            name = "self" + (f".{name}" if name != "" else "")
            if is_lora_module(module):
                logger.debug(f"Found LoRA module: {name}")
                self.lora_modules[name] = module
                setattr(module, PSILORA_MODULE_KEY, name)  # set global name/path to module
                if self._uses_lora_factor_hooks():
                    module.register_forward_pre_hook(self._save_input)
                    module.register_full_backward_hook(self._save_grad_output)
                # Remove from other parameters
                weight_in, weight_out = self.get_lora_weights(module)
                other_parameters_set -= set([weight_in, weight_out])
                self._init_buffers(weight_in, weight_out)  # TODO: remove, init at first step
            else:
                # logger.debug(f"Skipping non-LoRA module: {name}")
                pass

        for name, param in self.model.named_parameters():
            if param in other_parameters_set and param.requires_grad:
                self.other_parameters[name] = param

    @classmethod
    def _resolve_params_and_model(cls, params, *, model_context: nn.Module):
        if params is None:
            raise ValueError(
                f"{cls.__name__} requires `params`. Use `{cls.__name__}.from_model(model, ...)` for convenience."
            )
        return params, model_context

    @classmethod
    def from_model(cls, model: nn.Module, **kwargs):
        return cls(model.parameters(), model_context=model, **kwargs)

    def _init_buffers(self, weight_in, weight_out):
        pass

    @staticmethod
    def _is_lora_module(module):
        return is_lora_module(module)

    @staticmethod
    def get_lora_weights(module, adapter_name: str | None = None):
        return resolve_lora_weights(module, adapter_name=adapter_name)

    @staticmethod
    def _get_module_key(module: nn.Module) -> str:
        key = getattr(module, PSILORA_MODULE_KEY, None)
        if key is None:
            # Shouldn't happen in normal runs!
            key = f"__unknown__:{module.__class__.__name__}:{id(module)}"
        return key

    def _record_fallback_step(self) -> None:
        self.fallback_step_count += 1

    def _uses_lora_factor_hooks(self) -> bool:
        return True

    def _uses_factor_accumulation(self) -> bool:
        return bool(self.defaults.get("factor_accumulation", False))

    def _on_factors_ready(
        self,
        *,
        module: nn.Module,
        key: str,
        input: torch.Tensor,
        grad_output: torch.Tensor,
        grad_input,
    ) -> None:
        """
        Extension hook fired after factor caches are finalized in backward.

        Subclasses can override this to start asynchronous optimizer-side work
        while backward is still running. Base implementation is intentionally a no-op.
        """
        pass

    def _pop_module_factors(
        self,
        *,
        module_name: str,
        module: nn.Module,
    ) -> tuple[str, torch.Tensor | None, torch.Tensor | None]:
        key = getattr(module, PSILORA_MODULE_KEY, module_name)
        input = self.inputs.pop(key, None)
        grad_output = self.grad_outputs.pop(key, None)
        self.is_stale_grad_outputs[key] = True
        return key, input, grad_output

    def _pop_module_factor_batch(
        self,
        *,
        module_name: str,
        module: nn.Module,
    ) -> tuple[str, LoRAFactorBatch]:
        if not self._uses_factor_accumulation():
            key, input, grad_output = self._pop_module_factors(
                module_name=module_name,
                module=module,
            )
            inputs = [] if input is None else [input]
            grad_outputs = [] if grad_output is None else [grad_output]
            return key, LoRAFactorBatch(inputs, grad_outputs)

        key = getattr(module, PSILORA_MODULE_KEY, module_name)
        with self._hook_lock:
            batch = self._factor_batches.pop(key, LoRAFactorBatch()).drain()
            self.inputs.pop(key, None)
            self.grad_outputs.pop(key, None)
            self.is_stale_grad_outputs[key] = True
        return key, batch

    def _iter_layer_records(
        self,
        *,
        lr_step: float,
        fallback_requires_grads: bool = False,
    ):
        """
        Yield per-module LoRA factor records for the current step.

        For modules with missing hook factors, this helper can optionally require
        both LoRA `.grad` tensors before applying fallback SGD updates.
        """
        for name, module in self.lora_modules.items():
            key, input, grad_output = self._pop_module_factors(
                module_name=name,
                module=module,
            )
            weight_in, weight_out = self.get_lora_weights(module)

            if input is None or grad_output is None:
                if fallback_requires_grads and (weight_in.grad is None or weight_out.grad is None):
                    continue
                self._record_fallback_step()
                logger.warning(f"Fallback SGD step on {name} since one of inputs or gradients are missing!")
                self.sgd_step_(weight_in, lr_step)
                self.sgd_step_(weight_out, lr_step)
                continue

            yield {
                "name": name,
                "key": key,
                "weight_in": weight_in,
                "weight_out": weight_out,
                "input": input,
                "grad_output": grad_output,
            }

    def _iter_layer_factor_records(
        self,
        *,
        lr_step: float,
        fallback_requires_grads: bool = False,
    ):
        """Yield per-module LoRA factor-list records for packet accumulation consumers."""
        for name, module in self.lora_modules.items():
            key, batch = self._pop_module_factor_batch(
                module_name=name,
                module=module,
            )
            weight_in, weight_out = self.get_lora_weights(module)

            if len(batch) == 0:
                if fallback_requires_grads and (weight_in.grad is None or weight_out.grad is None):
                    continue
                self._record_fallback_step()
                logger.warning(f"Fallback SGD step on {name} since one of inputs or gradients are missing!")
                self.sgd_step_(weight_in, lr_step)
                self.sgd_step_(weight_out, lr_step)
                continue

            yield {
                "name": name,
                "key": key,
                "weight_in": weight_in,
                "weight_out": weight_out,
                "factors": batch,
            }

    def set_loss_reduction(self, loss_reduction: str) -> None:
        self.loss_reduction = loss_reduction

    def _save_input(self, module, input):
        """
        Save the input to the module for later use in the optimizer step.
        During training we save inputs and mark the grad output as stale.

        Note: the forward pass can actually run under `torch.no_grad()` in some cases,
        (e.g. activation/gradient checkpointing). For our purposes we only need the values
        of the activations, not their gradients, so we check for `training`, not `grad_enabled`.
        """
        if module.training:
            key = self._get_module_key(module)
            if len(input) > 1:
                logger.warning(f"Module {module} received multiple inputs, using the first one.")
            input = input[0]
            input = input.detach().reshape(-1, input.shape[-1])
            if not input.is_contiguous():
                input = input.contiguous()
            with self._hook_lock:
                if self._uses_factor_accumulation():
                    self._factor_batches[key].save_input(
                        input,
                        replace_unmatched=self.is_stale_grad_outputs[key],
                    )
                    self.inputs[key] = input
                    self.is_stale_grad_outputs[key] = True  # should save grad_output
                    return
                if key in self.inputs and not self.is_stale_grad_outputs[key]:
                    # A previous forward/backward pair is already cached, so this
                    # forward belongs to a new accumulation micro-step.
                    prev_input = self.inputs[key]
                    input = self._accumulate_vectors(prev_input, input, self.accumulated_vectors_limit)
                # If the cached grad output is stale, the existing input has no
                # matching backward factor yet. Activation checkpointing can fire
                # the forward hook again during recomputation in that state; keep
                # the latest activation so input/grad_output rows stay aligned.
                self.inputs[key] = input
                self.is_stale_grad_outputs[key] = True  # should save grad_output
        else:
            # Evaluation mode, do nothing
            pass

    def _save_grad_output(self, module, grad_input, grad_output):
        """
        Save the gradient output to the module for later use in the optimizer step.
        grad_output becomes stale when a new input is saved.
        """
        key = self._get_module_key(module)
        with self._hook_lock:
            is_stale = self.is_stale_grad_outputs[key]
        if is_stale:
            if len(grad_output) > 1:
                logger.warning(f"Module {module} received multiple grad outputs, using the first one.")
            grad_output = grad_output[0]
            grad_output = grad_output.detach().reshape(-1, grad_output.shape[-1])
            if not grad_output.is_contiguous():
                grad_output = grad_output.contiguous()

            # Cache batch size once
            if self._cached_batch_size is None:
                self._cached_batch_size = grad_output.shape[0]

            if self._uses_factor_accumulation():
                with self._hook_lock:
                    batch = self._factor_batches[key]
                    input = batch.save_grad_output(
                        grad_output,
                        fallback_input=self.inputs.get(key),
                        row_limit=int(self.accumulated_vectors_limit),
                    )
                    if input is None:
                        return
                    self.inputs[key] = input
                    self.grad_outputs[key] = grad_output
                    self.num_grad_accumulated = len(batch)
                    self.is_stale_grad_outputs[key] = False
                    input_ready = input
                    grad_output_ready = grad_output

                try:
                    self._on_factors_ready(
                        module=module,
                        key=key,
                        input=input_ready,
                        grad_output=grad_output_ready,
                        grad_input=grad_input,
                    )
                except Exception as err:
                    logger.warning(f"Failed async factor hook for {key}: {err}")
                return

            with self._hook_lock:
                if key in self.grad_outputs:
                    # Accumulate grad outputs if multiple backward passes occur before stepping
                    prev_grad_output = self.grad_outputs[key]
                    if self.loss_reduction == "mean":
                        prev_grad_output *= prev_grad_output.shape[0]
                    grad_output = self._accumulate_vectors(prev_grad_output, grad_output, self.accumulated_vectors_limit)
                    if self.loss_reduction == "mean":
                        grad_output *= 1.0 / grad_output.shape[0]
                    # Adjust grad_output to account for accumulation
                    self.num_grad_accumulated += 1
                else:
                    self.num_grad_accumulated = 1
                self.grad_outputs[key] = grad_output
                self.is_stale_grad_outputs[key] = False  # saved grad_output

            # Compress vectors after accumulation
            # TODO: figure out what to do when grad_accumulation > 1 ?
            if self.num_grad_accumulated > 1:
                lookahead_iters = int(self.defaults.get("lookahead_iters", 1))
                prox_reg = float(self.defaults.get("prox_reg", 0.0))
                scale_with_lr = bool(self.defaults.get("scale_prox_reg_with_lr", True))
                current_lr = float(self.defaults.get("lr", 1.0))
                compression_reg = current_lr * prox_reg if scale_with_lr else prox_reg
                with self._hook_lock:
                    self.inputs[key], self.grad_outputs[key] = (
                        self._compress_grad_factors(
                            self.inputs[key],
                            self.grad_outputs[key],
                            ratio=self.grad_compression_ratio,
                            lorsum_args={
                                "num_iters": lookahead_iters,
                                "prox_reg": compression_reg,
                            },
                            method=self.grad_compression_method,
                        )
                    )

            with self._hook_lock:
                input_ready = self.inputs.get(key)
                grad_output_ready = self.grad_outputs.get(key)
            if input_ready is not None and grad_output_ready is not None:
                try:
                    self._on_factors_ready(
                        module=module,
                        key=key,
                        input=input_ready,
                        grad_output=grad_output_ready,
                        grad_input=grad_input,
                    )
                except Exception as err:
                    logger.warning(f"Failed async factor hook for {key}: {err}")


    @staticmethod
    def _accumulate_vectors(prev_vectors, new_vectors, limit=10**10):
        vector = torch.cat([prev_vectors, new_vectors], dim=0)
        if vector.shape[0] > limit:
            logger.warning("Accumulated vectors exceeded max limit, truncating oldest samples.")
            vector = vector[-limit:, :]
        return vector

    @staticmethod
    def _compress_grad_factors(input, grad_output, ratio=0.5, lorsum_args=None, method="none"):
        if lorsum_args is None:
            lorsum_args = {}
        assert method in [
            "lorsum", "sample_idx", "sketch", "sketch_centered", "none"
        ], f"Unknown compression method: {method}"
        compressed_len = round(ratio) if ratio > 1.0 else max(1, round(ratio * input.shape[0]))
        if method == "lorsum":
            input, grad_output_T = low_rank_sum(
                factors=(
                    (input[:compressed_len, :], grad_output[:compressed_len, :].T),
                    (input[compressed_len:, :], grad_output[compressed_len:, :].T),
                ),
                coefficients=(1.0, 1.0),
                **lorsum_args
            )
            return input, grad_output_T.T

        elif method == "sample_idx":
            weights = input.square().sum(dim=1).sqrt() * grad_output.square().sum(dim=1).sqrt()
            sampled_idx = torch.multinomial(weights, num_samples=compressed_len, replacement=False)
            # grad_output = grad_output * (input.shape[0] / compressed_len)  # rescale
            return input[sampled_idx, :], grad_output[sampled_idx, :]

        elif method == "sketch":
            full_len = input.shape[0]
            rademacher = torch.randint(0, 2, (compressed_len, full_len)).to(input) * 2 - 1
            sketch_matrix = rademacher / (compressed_len ** 0.5)  # E[R^T R] = I
            input = sketch_matrix @ input
            grad_output = sketch_matrix @ grad_output
            return input, grad_output

        elif method == "sketch_centered":
            # Get batch means and centered vectors
            full_len = input.shape[0]
            input_mean = input.mean(dim=0, keepdim=True)
            grad_output_mean = grad_output.mean(dim=0, keepdim=True)
            input_centered = input - input_mean
            grad_output_centered = grad_output - grad_output_mean
            # Compute sketch of centered vectors (because less variance)
            rademacher = torch.randint(0, 2, (compressed_len, full_len)).to(input) * 2 - 1
            sketch_matrix = rademacher / (compressed_len ** 0.5)  # E[R^T R] = I
            # Augment centered vectors with means
            # (we can do this because: S_aug^T X_aug ≈ S_c^T X_c + B mu_s mu_x^T = S^T X)
            input_augmented = [
                sketch_matrix @ input_centered,
                input_mean * (full_len ** 0.5)
            ]
            grad_output_augmented = [
                sketch_matrix @ grad_output_centered,
                grad_output_mean * (full_len ** 0.5)
            ]
            return torch.cat(input_augmented), torch.cat(grad_output_augmented)

        elif method == "none":
            return input, grad_output

        else:
            raise ValueError(f"Unknown compression method: {method}")

    @torch.no_grad()
    def clip_grads_(self, max_grad_norm, use_lora_norm=False, use_metric=False):
        total_norm_square = 0.0
        lora_total_norm_square = 0.0
        group = self.param_groups[0]
        clip_norm_mode = group.get("clip_norm_mode", "fp32")
        if clip_norm_mode not in CLIP_NORM_MODES:
            raise ValueError(f"Unsupported clipping norm mode: {clip_norm_mode!r}.")
        effective_use_lora_norm = bool(use_lora_norm or clip_norm_mode == "lora_norm")
        use_device_local_norm = (
            clip_norm_mode in {"bf16_output", "factor_norm", "lora_norm"} and not use_metric
        )
        device_total_norm_square: torch.Tensor | None = None
        device_lora_norm_square: torch.Tensor | None = None

        def accumulate_device_norm(norm_square: torch.Tensor) -> None:
            nonlocal device_total_norm_square
            norm_square = norm_square.to(dtype=torch.float32)
            if device_total_norm_square is None:
                device_total_norm_square = norm_square.clone()
            else:
                device_total_norm_square.add_(norm_square.to(device=device_total_norm_square.device))

        def accumulate_device_lora_norm(norm_square: torch.Tensor) -> None:
            nonlocal device_lora_norm_square
            norm_square = norm_square.to(dtype=torch.float32)
            if device_lora_norm_square is None:
                device_lora_norm_square = norm_square.clone()
            else:
                device_lora_norm_square.add_(norm_square.to(device=device_lora_norm_square.device))

        def _get_module_batch(key: str) -> LoRAFactorBatch:
            factor_batch = self._factor_batches.get(key)
            if self._uses_factor_accumulation() and factor_batch is not None and len(factor_batch) > 0:
                return factor_batch
            input = self.inputs.get(key, None)
            grad_output = self.grad_outputs.get(key, None)
            return LoRAFactorBatch(
                [] if input is None else [input],
                [] if grad_output is None else [grad_output],
            )

        # Use ||S^T X||_F^2 = Tr((S^T X)^T S^T X) to avoid explicit BxB covariances.
        # Use ||S^T X||_KFAC^2 = Tr(( E[SS^T]^-p S^T X E[XX^T]^-p )^T E[SS^T]^-p S^T X E[XX^T]^-p)
        #   = Tr(X E[XX^T]^-2p X^T S E[SS^T]^-2p S^T)
        for name, module in self.lora_modules.items():
            key = getattr(module, PSILORA_MODULE_KEY, name)
            weight_in, weight_out = self.get_lora_weights(module)

            if effective_use_lora_norm:
                # Skip the 56 dense-gradient contractions completely when clipping by LoRA norm.
                has_autograd_grad = weight_in.grad is not None or weight_out.grad is not None
                if has_autograd_grad:
                    if weight_in.grad is not None:
                        accumulate_device_lora_norm(
                            torch.linalg.vector_norm(weight_in.grad, dtype=torch.float32).square()
                        )
                    if weight_out.grad is not None:
                        accumulate_device_lora_norm(
                            torch.linalg.vector_norm(weight_out.grad, dtype=torch.float32).square()
                        )
                else:
                    batch = _get_module_batch(key)
                    if len(batch) > 0:
                        lora_sq = batch.lora_grad_norm_square(
                            weight_in,
                            weight_out,
                            scaling=_resolve_lora_scaling(module),
                            return_tensor=True,
                        )
                        if torch.is_tensor(lora_sq):
                            accumulate_device_lora_norm(lora_sq)
                        else:
                            lora_total_norm_square += lora_sq
                continue

            batch = _get_module_batch(key)
            if len(batch) == 0:
                continue
            if use_metric:
                assert group["metric_type"] == "diagonal"
                metric_in = self.state[weight_in]["metric"]
                metric_out = self.state[weight_out]["metric"]
                metric_power = group["metric_power"]
                metric_in = metric_in.pow(metric_power)
                metric_out = metric_out.pow(metric_power)
                metric_in = metric_in.add(group["damping"])
                metric_out = metric_out.add(group["damping"])
                total_norm_square += batch.grad_norm_square(metric_in=metric_in, metric_out=metric_out)
            else:
                # Hook caches can be mixed precision under AMP/autocast.
                norm_square = batch.grad_norm_square(
                    clip_norm_mode=clip_norm_mode,
                    return_tensor=use_device_local_norm,
                )
                if torch.is_tensor(norm_square):
                    accumulate_device_norm(norm_square)
                else:
                    total_norm_square += norm_square

        # Compute norm of other parameters as normal
        for name, param in self.other_parameters.items():
            if param.grad is not None:
                norm_square = torch.linalg.vector_norm(param.grad, dtype=torch.float32).square()
                if effective_use_lora_norm:
                    accumulate_device_lora_norm(norm_square)
                elif use_device_local_norm:
                    accumulate_device_norm(norm_square)
                else:
                    total_norm_square += norm_square.item()

        if device_total_norm_square is not None:
            total_norm_square += float(device_total_norm_square.item())
        if device_lora_norm_square is not None:
            lora_total_norm_square += float(device_lora_norm_square.item())

        # Calculate clip scale
        total_norm = total_norm_square ** 0.5
        clip_coef = max_grad_norm / (total_norm + 1e-6)
        clip_coef = min(clip_coef, 1.0)  # PyTorch does something similar, says it's GPU-friendly

        lora_total_norm = lora_total_norm_square ** 0.5
        lora_clip_coef = max_grad_norm / (lora_total_norm + 1e-6)
        lora_clip_coef = min(lora_clip_coef, 1.0)

        if effective_use_lora_norm:
            clip_coef = lora_clip_coef

        self._last_clip_total_norm = float(lora_total_norm if effective_use_lora_norm else total_norm)
        self._last_clip_coef = float(clip_coef)

        # Clip non-LoRA grads in place; LoRA low-rank factors consume `clip_coef` explicitly.
        for name, param in self.other_parameters.items():
            if param.grad is not None:
                param.grad.mul_(clip_coef)

        return clip_coef

    @torch.no_grad()
    def sgd_step_(self, param, lr, momentum=0.0, dampening=0.0, weight_decay=0.0):
        if param.grad is None:
            return
        g = param.grad
        if momentum > 0.0:
            pstate = self.state[param]
            if "momentum_buffer" not in pstate:
                pstate["momentum_buffer"] = param.grad.clone().detach()
            else:
                pstate["momentum_buffer"].mul_(momentum).add_(param.grad, alpha=1.0 - dampening)
            g = pstate["momentum_buffer"]
        if weight_decay > 0.0:
            param.sub_(param, alpha=lr * weight_decay)
        param.sub_(g, alpha=lr)

    @torch.no_grad()
    def adam_step_(
        self,
        param,
        lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        correct_bias=True,
    ):
        if param.grad is None:
            return
        pstate = self.state[param]
        if "exp_avg" not in pstate:
            pstate["exp_avg"] = torch.zeros_like(param)
        if "exp_avg_sq" not in pstate:
            pstate["exp_avg_sq"] = torch.zeros_like(param)
        exp_avg, exp_avg_sq = pstate["exp_avg"], pstate["exp_avg_sq"]
        exp_avg.mul_(betas[0]).add_(param.grad, alpha=1 - betas[0])
        exp_avg_sq.mul_(betas[1]).addcmul_(param.grad, param.grad, value=1 - betas[1])
        denom = exp_avg_sq.sqrt().add_(eps)
        pstate["step"] = pstate.get("step", 0) + 1
        step_size = lr
        if correct_bias:
            bias_correction1 = 1 - betas[0] ** pstate["step"]
            bias_correction2 = 1 - betas[1] ** pstate["step"]
            step_size *= (bias_correction2 ** 0.5) / bias_correction1
        if weight_decay > 0.0:
            param.sub_(param, alpha=lr * weight_decay)
        param.addcdiv_(exp_avg, denom, value=-step_size)
