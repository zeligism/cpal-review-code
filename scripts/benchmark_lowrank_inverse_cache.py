#!/usr/bin/env python3
"""Probe low-rank implementations without changing the production optimizer.

Synthetic Qwen Q/V geometry, not full-model training. Includes descriptor
construction at the requested cadence, but excludes statistics, metric ALS,
clipping, factor staging and forward/backward. Under torchrun, the production
projection's distributed mean reductions are included. The diagnostics-only
mode separately measures production raw statistics/ALS and a diagonal projection
control. Those independent scopes are not an additive training decomposition.
"""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import shlex
import statistics
import sys
import time
import runpy
import functools
import importlib
import hashlib

import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.psilora.utils import DiagLowRankMetricPower, _solve, scaled_low_rank_sum
from src.models import LoRALinear
from src.psilora.optimizers import ScaledPSILoraOptimizer


def shared_input_groups(records):
    groups = {}
    for record in records:
        if len(record["factors"]) != 1:
            continue
        inputs, gradients = record["factors"].tensors()
        if inputs is None or gradients is None:
            continue
        key = (inputs.device, inputs.dtype, inputs.data_ptr(), tuple(inputs.shape), tuple(inputs.stride()),
               tuple(record["weight_in"].shape))
        groups.setdefault(key, []).append(record)
    return [group for group in groups.values() if len(group) > 1]


class SharedInputMetricTrainingProbe(ScaledPSILoraOptimizer):
    """Reuse verified identical input metrics; keep independent state buffers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.param_groups[0]["metric_type"] != "lowrank":
            raise ValueError("Shared input metric probe requires low-rank K-FAC")
        self._known_input_pairs = set()
        self._input_owners = {}
        self._staged_inputs = {}
        self._dependent_input_state = None
        self._canonical_input_state = None
        self._canonical_refresh_failed = set()

    def load_state_dict(self, state_dict):
        self._known_input_pairs = set()
        return super().load_state_dict(state_dict)

    def get_runtime_metrics(self):
        result = super().get_runtime_metrics()
        result["shared_input_sides"] = len(self._input_owners)
        return result

    def _step_lora_modules(self, **kwargs):
        records = list(self._iter_layer_factor_records(lr_step=kwargs["lr_step"], fallback_requires_grads=True))
        owners, current_pairs = {}, set()
        for records_with_input in shared_input_groups(records):
            canonical = records_with_input[0]["weight_in"]
            for record in records_with_input[1:]:
                dependent = record["weight_in"]
                pair = (canonical, dependent)
                states = self.state[canonical], self.state[dependent]
                equal = pair in self._known_input_pairs or all(
                    key in states[0] and key in states[1] and torch.equal(states[0][key], states[1][key])
                    for key in ("metric_diag", "metric_A", "metric_B"))
                if equal:
                    owners[dependent] = canonical
                    current_pairs.add(pair)
        if dist.is_initialized() and dist.get_world_size() > 1:
            names = {record["weight_in"]: record["name"] for record in records}
            layout = repr(sorted((names[dependent], names[canonical]) for dependent, canonical in owners.items()))
            fingerprint = int.from_bytes(hashlib.blake2b(layout.encode(), digest_size=8).digest(), "little") % (2**63 - 1)
            flags = torch.tensor([fingerprint, -fingerprint], device=self.param_groups[0]["params"][0].device, dtype=torch.int64)
            dist.all_reduce(flags, op=dist.ReduceOp.MAX)
            maximum, negative_minimum = flags.cpu().tolist()
            if maximum != -negative_minimum:
                owners, current_pairs = {}, set()
        self._input_owners, self._known_input_pairs = owners, current_pairs
        self._staged_inputs = {}
        self._canonical_refresh_failed = set()
        try:
            for record in records:
                inputs, gradients = record["factors"].tensors()
                if inputs is None or gradients is None:
                    continue
                self._step_lora_module_from_factors(name=record["name"], weight_in=record["weight_in"],
                    weight_out=record["weight_out"], input=inputs, grad_output=gradients,
                    clip_coef=kwargs["clip_coef"], step_val=kwargs["step_val"],
                    perform_amortized=kwargs["perform_amortized"], use_preconditioner=kwargs["use_preconditioner"])
        finally:
            self._staged_inputs = {}
            self._dependent_input_state = self._canonical_input_state = None

    def _step_lora_module_from_factors(self, **kwargs):
        weight_in = kwargs["weight_in"]
        canonical = self._input_owners.get(weight_in)
        self._dependent_input_state = self.state[weight_in] if canonical is not None else None
        self._canonical_input_state = self.state[canonical] if canonical is not None else None
        if canonical is not None:
            kwargs["input"] = self._staged_inputs[canonical]
        elif any(weight_in is owner for owner in self._input_owners.values()):
            kwargs["input"] = kwargs["input"].to(dtype=torch.float32)
            self._staged_inputs[weight_in] = kwargs["input"]
        return super()._step_lora_module_from_factors(**kwargs)

    def _update_lowrank_metric_diag(self, **kwargs):
        if kwargs["pstate"] is self._dependent_input_state:
            kwargs["pstate"]["metric_diag"].copy_(self._canonical_input_state["metric_diag"])
            return
        return super()._update_lowrank_metric_diag(**kwargs)

    def _update_lowrank_metric_factor_lorsum(self, **kwargs):
        if kwargs["pstate"] is self._dependent_input_state:
            for key in ("metric_A", "metric_B"):
                kwargs["pstate"][key].copy_(self._canonical_input_state[key])
            return
        return super()._update_lowrank_metric_factor_lorsum(**kwargs)

    def _get_preconditioner_metrics(self, weight_in, weight_out, *, perform_amortized):
        canonical = self._input_owners.get(weight_in)
        if canonical is None:
            previous = self.state[weight_in].get("metric_transformed")
            result = super()._get_preconditioner_metrics(weight_in, weight_out, perform_amortized=perform_amortized)
            if perform_amortized and previous is not None and result[0] is previous:
                self._canonical_refresh_failed.add(weight_in)
            return result
        if canonical in self._canonical_refresh_failed:
            return super()._get_preconditioner_metrics(weight_in, weight_out, perform_amortized=perform_amortized)
        state_in, state_out = self.state[weight_in], self.state[weight_out]
        cache_in, cache_out = state_in.get("metric_transformed"), state_out.get("metric_transformed")
        if not perform_amortized and cache_in is not None and cache_out is not None:
            self._runtime_stats["metric_skipped"] += 1
            return cache_in, cache_out
        group = self.param_groups[0]
        start = time.perf_counter()
        try:
            metric_out = DiagLowRankMetricPower(state_out["metric_A"],
                diag=self._lowrank_metric_diag_floor(state_out, damping=group["damping"], diag_scale=group["lowrank_diag_scale"]),
                power=group["metric_power"], power_mode=group["lowrank_power_mode"])
        except Exception:
            self._metric_refresh_failures += 1
            if cache_in is not None and cache_out is not None and self._metric_refresh_failures <= group["num_tolerated_failed_metric_refreshes"]:
                self._runtime_stats["metric_skipped"] += 1
                return cache_in, cache_out
            raise
        metric_in = self.state[canonical]["metric_transformed"]
        state_in["metric_transformed"], state_out["metric_transformed"] = metric_in, metric_out
        self._metric_refresh_failures = 0
        self._runtime_stats["metric_refresh"] += 1
        self._runtime_stats["metric_transform_time_s"] += time.perf_counter() - start
        return metric_in, metric_out


class CachedInverseProbe(DiagLowRankMetricPower):
    """Experimental reassociation; retain the original checked fallback."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._inverse_basis = None
        self._inverse_action = None
        if self.power_mode == "additive" and self._woodbury_cholesky.numel() > 0:
            self._inverse_basis = self._vh * self._diag_inv_power.view(1, -1)
            self._inverse_action = torch.cholesky_solve(
                self._inverse_basis, self._woodbury_cholesky,
            )

    def _apply_additive_to_rows(self, rows, *, inverse):
        if not inverse or self._inverse_basis is None:
            return super()._apply_additive_to_rows(rows, inverse=inverse)
        correction = (rows @ self._inverse_basis.T) @ self._inverse_action
        return rows * self._diag_inv_power.view(1, -1) - correction


def batched_metric_powers(pairs, *, power, eps=1e-12, preserve_matrix_ops=False):
    """Batch additive descriptor construction, retaining reference application."""
    if power == 0.0:
        return [DiagLowRankMetricPower(factor, diag=diag, power=power, eps=eps)
                for factor, diag in pairs]
    groups = {}
    descriptors = [None] * len(pairs)
    for index, (factor, diag) in enumerate(pairs):
        if factor.shape[0] > factor.shape[1] or factor.numel() == 0:
            descriptors[index] = DiagLowRankMetricPower(factor, diag=diag, power=power, eps=eps)
            continue
        key = (tuple(factor.shape), factor.device)
        groups.setdefault(key, []).append(index)
    for indices in groups.values():
        factors = torch.stack([pairs[index][0].detach().float() for index in indices])
        diags = torch.stack([pairs[index][1].detach().float() for index in indices])
        if bool((diags <= 0.0).any()):
            raise ValueError("Diagonal-floor low-rank metric powers require positive diagonal entries.")
        gram = (torch.stack([factor @ factor.T for factor in factors])
                if preserve_matrix_ops else factors @ factors.transpose(-2, -1))
        gram = 0.5 * (gram + gram.transpose(-2, -1))
        if preserve_matrix_ops:
            decompositions = [torch.linalg.eigh(matrix) for matrix in gram]
            eigenvalues = torch.stack([values for values, _ in decompositions])
            basis = torch.stack([vectors for _, vectors in decompositions])
        else:
            eigenvalues, basis = torch.linalg.eigh(gram)
        order = torch.argsort(eigenvalues, dim=-1, descending=True)
        eigenvalues = eigenvalues.gather(1, order).clamp_min(0.0)
        basis = basis.gather(2, order[:, None, :].expand_as(basis))
        keep = eigenvalues > eps
        safe_values = torch.where(keep, eigenvalues, torch.ones_like(eigenvalues))
        if preserve_matrix_ops:
            retained_counts = keep.sum(1).cpu().tolist()
            rows = []
            for batch_index, retained in enumerate(retained_counts):
                compressed = basis[batch_index, :, :retained].contiguous().T @ factors[batch_index]
                active_vh = compressed / eigenvalues[batch_index, :retained].sqrt().clamp_min(eps ** 0.5).view(-1, 1)
                rows.append(torch.nn.functional.pad(active_vh, (0, 0, 0, factors.shape[1] - retained)))
            vh = torch.stack(rows)
        else:
            compressed = basis.transpose(-2, -1) @ factors
            vh = compressed / safe_values.sqrt().clamp_min(eps ** 0.5).unsqueeze(-1)
            vh = torch.where(keep.unsqueeze(-1), vh, torch.zeros_like(vh))
        diag_half = diags.pow(0.5 * power)
        diag_inv_half = diags.pow(-0.5 * power)
        diag_power = diags.pow(power)
        diag_inv_power = diags.pow(-power)
        correction = safe_values.pow(power)
        if preserve_matrix_ops:
            matrices, choleskies, statuses = [], [], []
            for batch_index, retained in enumerate(retained_counts):
                active_vh = vh[batch_index, :retained]
                matrix = torch.diag(eigenvalues[batch_index, :retained].pow(-power))
                matrix = matrix + (active_vh * diag_inv_power[batch_index].view(1, -1)) @ active_vh.T
                identity = torch.eye(retained, device=matrix.device, dtype=matrix.dtype)
                chol, status = torch.linalg.cholesky_ex(matrix + identity.mul(1e-6))
                padding = (0, factors.shape[1] - retained, 0, factors.shape[1] - retained)
                matrices.append(torch.nn.functional.pad(matrix, padding))
                choleskies.append(torch.nn.functional.pad(chol, padding))
                statuses.append(status)
            middle, cholesky, info = torch.stack(matrices), torch.stack(choleskies), torch.stack(statuses)
        else:
            middle = torch.diag_embed(safe_values.pow(-power))
            middle = middle + (vh * diag_inv_power.unsqueeze(1)) @ vh.transpose(-2, -1)
            identity = torch.eye(middle.shape[-1], device=middle.device, dtype=middle.dtype)
            cholesky, info = torch.linalg.cholesky_ex(middle + identity.mul(1e-6))
        metadata = torch.stack((keep.sum(1), info), dim=1).cpu().tolist()
        for batch_index, index in enumerate(indices):
            retained, status = metadata[batch_index]
            descriptor = DiagLowRankMetricPower.__new__(DiagLowRankMetricPower)
            descriptor.factor = factors[batch_index]
            descriptor.diag = diags[batch_index]
            descriptor.power = float(power)
            descriptor.power_mode = "additive"
            descriptor.eps = float(eps)
            descriptor.dimension = descriptor.diag.shape[0]
            descriptor._diag_half = diag_half[batch_index]
            descriptor._diag_inv_half = diag_inv_half[batch_index]
            descriptor._diag_power = diag_power[batch_index]
            descriptor._diag_inv_power = diag_inv_power[batch_index]
            descriptor._eigenvalues = eigenvalues[batch_index, :retained]
            descriptor._vh = vh[batch_index, :retained]
            descriptor._correction = correction[batch_index, :retained]
            descriptor._inv_correction = descriptor.diag.new_empty(0)
            descriptor._woodbury_matrix = middle[batch_index, :retained, :retained]
            descriptor._woodbury_cholesky = (
                cholesky[batch_index, :retained, :retained]
                if status == 0 else descriptor.diag.new_empty(0, 0)
            )
            descriptors[index] = descriptor
    return descriptors


class BatchedTransformTrainingProbe(ScaledPSILoraOptimizer):
    """Benchmark-only grouped metric refresh, with unchanged update arithmetic."""

    def __init__(self, *args, transform_variant="batched_transform", **kwargs):
        super().__init__(*args, **kwargs)
        group = self.param_groups[0]
        if group["metric_type"] != "lowrank" or group["lowrank_power_mode"] != "additive":
            raise ValueError("The training probe requires additive low-rank metrics")
        self.transform_variant = transform_variant

    def _step_lora_modules(self, *, lr_step, clip_coef, step_val, perform_amortized, use_preconditioner):
        if not use_preconditioner or not perform_amortized:
            return super()._step_lora_modules(lr_step=lr_step, clip_coef=clip_coef, step_val=step_val,
                                             perform_amortized=perform_amortized, use_preconditioner=use_preconditioner)
        group = self.param_groups[0]
        updates, states, pairs = [], [], []
        metric_start = time.perf_counter()
        for record in self._iter_layer_factor_records(lr_step=lr_step, fallback_requires_grads=True):
            inputs, gradients = record["factors"].tensors()
            if inputs is None or gradients is None:
                continue
            weights_in, weights_out = record["weight_in"], record["weight_out"]
            staged = self._prepare_step_factors(group=group, weight_in=weights_in, weight_out=weights_out,
                                               input=inputs, grad_output=gradients, clip_coef=clip_coef)
            self._accumulate_raw_metric_stats(weights_in, weights_out, staged.input, staged.grad_output,
                                              step_val=step_val, refresh_lowrank_factor=True)
            updates.append((weights_in, weights_out, staged))
            for weights in (weights_in, weights_out):
                state = self.state[weights]
                states.append(state)
                pairs.append((state["metric_A"], self._lowrank_metric_diag_floor(
                    state, damping=group["damping"], diag_scale=group["lowrank_diag_scale"])))
        if not pairs:
            return
        transform_start = time.perf_counter()
        try:
            descriptors = batched_metric_powers(pairs, power=group["metric_power"],
                                                preserve_matrix_ops=self.transform_variant == "deferred_checks")
        except Exception:
            descriptors = []
            for weights_in, weights_out, _ in updates:
                descriptors.extend(super()._get_preconditioner_metrics(weights_in, weights_out, perform_amortized=True))
        else:
            for state, descriptor in zip(states, descriptors):
                state["metric_transformed"] = descriptor
            self._metric_refresh_failures = 0
            self._runtime_stats["metric_refresh"] += len(updates)
            self._runtime_stats["metric_transform_time_s"] += time.perf_counter() - transform_start
        self._runtime_stats["metric_time_s"] += time.perf_counter() - metric_start
        for index, (weights_in, weights_out, staged) in enumerate(updates):
            projection_start = time.perf_counter()
            self._apply_scaled_update(weight_in=weights_in, weight_out=weights_out,
                                      input=staged.input, grad_output=staged.grad_output,
                                      metric_in=descriptors[2 * index], metric_out=descriptors[2 * index + 1],
                                      beta1=group["betas"][0], lr_step=lr_step)
            self._runtime_stats["projection_time_s"] += time.perf_counter() - projection_start


class TrainingAttributionRecorder:
    """Opt-in stream elapsed intervals; these include dispatch gaps, not just kernels."""

    def __init__(self):
        self.samples = []

    def wrap(self, operation, label):
        @functools.wraps(operation)
        def measured(*args, **kwargs):
            use_cuda = torch.cuda.is_available()
            begin = torch.cuda.Event(enable_timing=True) if use_cuda else None
            end = torch.cuda.Event(enable_timing=True) if use_cuda else None
            if begin is not None:
                begin.record()
            host_start = time.perf_counter()
            with torch.profiler.record_function("attribution::" + label):
                try:
                    return operation(*args, **kwargs)
                finally:
                    if end is not None:
                        end.record()
                    self.samples.append((label, time.perf_counter() - host_start, begin, end))
        return measured

    def metrics(self):
        if any(begin is not None for _, _, begin, _ in self.samples):
            torch.cuda.synchronize()
        result = {}
        for label, host_time, begin, end in self.samples:
            host_key, cuda_key = "attrib_host_" + label + "_s", "attrib_stream_" + label + "_s"
            result[host_key] = result.get(host_key, 0.) + host_time
            result["attrib_calls_" + label] = result.get("attrib_calls_" + label, 0) + 1
            if begin is not None:
                result[cuda_key] = result.get(cuda_key, 0.) + begin.elapsed_time(end) / 1000
        self.samples.clear()
        return result


def install_training_attribution(recorder):
    import hf_adapter_utils
    import hf_optimizer_utils
    from transformers import TrainerCallback

    original_optimizer = hf_optimizer_utils.ScaledPSILoraOptimizer

    class AttributedOptimizer(original_optimizer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            for name, label in (("step", "optimizer"), ("clip_grads_", "clip"),
                                ("_prepare_step_factors", "staging"),
                                ("_accumulate_raw_metric_stats", "raw_stats"),
                                ("_update_lowrank_metric_factor_lorsum", "raw_factor"),
                                ("_get_preconditioner_metrics", "transform"),
                                ("_apply_scaled_update", "projection")):
                setattr(self, name, recorder.wrap(getattr(self, name), label))

    hf_optimizer_utils.ScaledPSILoraOptimizer = AttributedOptimizer
    base_optimizer = next(base for base in original_optimizer.__mro__ if base.__name__ == "ScaledPSILoraOptimizer")
    optimizer_module = importlib.import_module(base_optimizer.__module__)
    utils_module = importlib.import_module(optimizer_module.scaled_low_rank_sum.__module__)
    metric_class = utils_module.DiagLowRankMetricPower
    metric_class.solve_right = recorder.wrap(metric_class.solve_right, "metric_inverse")
    metric_class.mul_right = recorder.wrap(metric_class.mul_right, "metric_multiply")
    utils_module._solve_spd = recorder.wrap(utils_module._solve_spd, "projection_proximal_solve")
    optimizer_module.copy_update_and_maybe_shrink_ = recorder.wrap(
        optimizer_module.copy_update_and_maybe_shrink_, "parameter_copy")
    original_instrument = hf_adapter_utils.instrument_hf_trainer_with_runtime_profiler

    class AttributionCallback(TrainerCallback):
        def __init__(self, profiler):
            self.profiler = profiler

        def on_step_begin(self, args, state, control, **kwargs):
            recorder.samples.clear()
            optimizer = kwargs.get("optimizer")
            inner = getattr(optimizer, "optimizer", optimizer)
            if optimizer is not None and not isinstance(inner, AttributedOptimizer):
                if not getattr(optimizer, "_attribution_step_wrapped", False):
                    optimizer.step = recorder.wrap(optimizer.step, "optimizer")
                    optimizer._attribution_step_wrapped = True

        def on_step_end(self, args, state, control, **kwargs):
            self.profiler.record_step_metrics(recorder.metrics())

    def instrument(trainer, profiler):
        if profiler is None:
            raise ValueError("CUDA attribution requires --profile_runtime")
        trainer.add_callback(AttributionCallback(profiler))
        original_instrument(trainer, profiler)
        trainer.compute_loss = recorder.wrap(trainer.compute_loss, "forward")
        trainer.accelerator.backward = recorder.wrap(trainer.accelerator.backward, "backward")

    hf_adapter_utils.instrument_hf_trainer_with_runtime_profiler = instrument


def install_single_packet_norm_probe(batch_type=None):
    if batch_type is None:
        from src.psilora.optimizers.base import LoRAFactorBatch
        batch_type = LoRAFactorBatch

    original = batch_type.grad_norm_square
    counts = {"optimized": 0, "fallback": 0}

    @functools.wraps(original)
    def norm(batch, **kwargs):
        if (kwargs.get("clip_norm_mode", "fp32") != "bf16_output"
                or kwargs.get("metric_in") is not None or kwargs.get("metric_out") is not None
                or len(batch.inputs) != 1 or len(batch.grad_outputs) != 1):
            counts["fallback"] += 1
            return original(batch, **kwargs)
        counts["optimized"] += 1
        gradient = batch.grad_outputs[0].to(dtype=torch.bfloat16).T @ batch.inputs[0].to(dtype=torch.bfloat16)
        square = torch.linalg.vector_norm(gradient, dim=1, dtype=torch.float32).square().sum()
        return square if kwargs.get("return_tensor", False) else square.item()

    batch_type.grad_norm_square = norm
    return counts


def run_qwen_training(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--transform-candidate", choices=("reference", "batched_transform", "deferred_checks", "shared_inputs"), required=True)
    parser.add_argument("--cuda-attribution", action="store_true")
    parser.add_argument("--resource-accounting", action="store_true")
    parser.add_argument("--clip-norm-candidate", choices=("reference", "vector_norm"), default="reference")
    probe_args, remaining = parser.parse_known_args(argv)
    sys.path.insert(0, str(REPO_ROOT / "src"))
    import hf_optimizer_utils

    if probe_args.transform_candidate == "shared_inputs":
        hf_optimizer_utils.ScaledPSILoraOptimizer = SharedInputMetricTrainingProbe
    elif probe_args.transform_candidate != "reference":
        class TrainingCandidate(BatchedTransformTrainingProbe):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, transform_variant=probe_args.transform_candidate, **kwargs)

        hf_optimizer_utils.ScaledPSILoraOptimizer = TrainingCandidate
    if probe_args.cuda_attribution:
        install_training_attribution(TrainingAttributionRecorder())
    if probe_args.resource_accounting:
        from benchmark_qwen_resources import install_resource_accounting
        install_resource_accounting()
    if probe_args.clip_norm_candidate == "vector_norm":
        optimizer_class = hf_optimizer_utils.ScaledPSILoraOptimizer
        owner = next(base for base in optimizer_class.__mro__ if base.__module__.endswith(".optimizers.base"))
        batch_type = importlib.import_module(owner.__module__).LoRAFactorBatch
        counts = install_single_packet_norm_probe(batch_type)
        original_metrics = optimizer_class.get_runtime_metrics

        def metrics(optimizer):
            result = original_metrics(optimizer)
            result.update(clip_norm_optimized_calls=counts["optimized"], clip_norm_fallback_calls=counts["fallback"])
            counts["optimized"] = counts["fallback"] = 0
            return result

        optimizer_class.get_runtime_metrics = metrics
    sys.argv = [str(REPO_ROOT / "src" / "run_clm.py"), *remaining]
    runpy.run_path(sys.argv[0], run_name="__main__")


def profile_scope(operation, *, device, label, output, process_rank):
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    _sync(device)
    with torch.profiler.profile(activities=activities, record_shapes=True) as profiler:
        with torch.profiler.record_function(label):
            built = operation()
        _sync(device)
    result = {
        "ops": [{"name": event.key, "count": event.count,
                 "self_cpu_ms": event.self_cpu_time_total / 1000,
                 "cpu_ms": event.cpu_time_total / 1000,
                 "device_ms": event.device_time_total / 1000}
                for event in profiler.key_averages()
                if event.key.startswith(("aten::", "c10d::")) or event.key == label],
    }
    if process_rank == 0:
        output.parent.mkdir(parents=True, exist_ok=True)
        trace_path = output.with_name(output.stem + "_" + label + "_trace.json")
        profiler.export_chrome_trace(str(trace_path))
        trace_events = json.loads(trace_path.read_text(encoding="utf-8"))["traceEvents"]
        kernels = [event for event in trace_events if event.get("cat") == "kernel"]
        result["summed_cuda_kernel_ms"] = sum(event["dur"] for event in kernels) / 1000
        result["cuda_kernel_count"] = len(kernels)
    del built
    return result


def packed_metric_refresh(optimizer, states, local_factors, coefficients, *, beta2=.95, pack_reductions=True):
    """Pack initialized metric contractions; retain reference matrix operations."""
    distributed = dist.is_initialized() and dist.get_world_size() > 1
    world_size = dist.get_world_size() if distributed else 1
    flags = torch.stack([torch.count_nonzero(state["metric_A"]).eq(0).int() for state in states])
    if distributed:
        dist.all_reduce(flags, op=dist.ReduceOp.MAX)
    group = optimizer.param_groups[0]
    if bool(flags.any()):
        for state, factor, coefficient in zip(states, local_factors, coefficients):
            optimizer._update_lowrank_metric_factor_lorsum(
                pstate=state, local_factor=factor, beta2=beta2,
                stat_coefficient=coefficient, group=group,
            )
        return
    ridge = max(optimizer._resolve_group_prox_reg(group, "metric_prox_reg"), group["min_metric_prox_reg"])
    originals = [(state["metric_A"], state["metric_B"]) for state in states]
    next_in = [weights[0] for weights in originals]
    next_out = [weights[1] for weights in originals]
    identity = torch.eye(next_in[0].shape[0], device=next_in[0].device, dtype=next_in[0].dtype)

    def scaled_factor(factor, coefficient):
        current = factor.float().mul(coefficient ** .5) if coefficient > 0 else factor[:0].float()
        return current.mul(world_size ** -.5) if distributed else current

    def reduced(contractions):
        if not pack_reductions:
            if distributed:
                work = [dist.all_reduce(matrix, op=dist.ReduceOp.SUM, async_op=True) for matrix in contractions]
                for pending in work:
                    pending.wait()
            return contractions
        packed = torch.cat([matrix.reshape(-1) for matrix in contractions])
        if distributed:
            dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        outputs, offset = [], 0
        for matrix in contractions:
            outputs.append(packed[offset:offset + matrix.numel()].view_as(matrix))
            offset += matrix.numel()
        return outputs

    for _ in range(max(1, int(group["lookahead_iters"]))):
        local_inputs = []
        for weights, factor, coefficient in zip(next_out, local_factors, coefficients):
            current = scaled_factor(factor, coefficient)
            local_inputs.append((weights.T @ current.T) @ current)
        inputs = reduced(local_inputs)
        new_inputs = []
        for (old_in, old_out), weights, data in zip(originals, next_out, inputs):
            rhs = old_in.mul(ridge)
            rhs.add_((weights.T @ old_out) @ old_in, alpha=beta2)
            rhs.add_(data)
            new_inputs.append(_solve(weights.T @ weights + identity.mul(ridge), rhs))
        next_in = new_inputs
        local_outputs = []
        for weights, factor, coefficient in zip(next_in, local_factors, coefficients):
            current = scaled_factor(factor, coefficient)
            local_outputs.append(current.T @ (current @ weights.T))
        outputs = reduced(local_outputs)
        new_outputs = []
        for (old_in, old_out), weights, data in zip(originals, next_in, outputs):
            rhs = old_out.mul(ridge)
            rhs.add_(old_out @ (old_in @ weights.T), alpha=beta2)
            rhs.add_(data)
            new_outputs.append(_solve(weights @ weights.T + identity.mul(ridge), rhs.T).T)
        next_out = new_outputs
    for state, weights_in, weights_out in zip(states, next_in, next_out):
        optimizer._copy_lowrank_metric_factor_(state, .5 * (weights_in + weights_out.T))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--candidate", choices=("inverse_cache", "batched_transform", "deferred_checks"), default="inverse_cache")
    parser.add_argument("--profile-transforms", action="store_true")
    parser.add_argument("--diagnostics-only", action="store_true")
    parser.add_argument("--async-reductions", action="store_true")
    parser.add_argument("--input-width", type=int, default=1536)
    parser.add_argument("--value-width", type=int, default=256)
    parser.add_argument("--layers", type=int, default=28)
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--metric-rank", type=int, default=8)
    parser.add_argument("--frequency", type=int, default=5)
    parser.add_argument("--diag-floor", type=float, default=0.3)
    parser.add_argument("--factor-scale", type=float, default=0.1)
    parser.add_argument("--power", type=float, default=0.5)
    parser.add_argument("--prox-reg", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "output" / "inverse_cache" / "benchmark.json")
    args = parser.parse_args(argv)
    if min(args.input_width, args.value_width, args.layers, args.rows, args.rank,
           args.metric_rank, args.frequency, args.steps, args.trials) <= 0:
        parser.error("dimensions, ranks, layers, frequency, steps and trials must be positive")
    if args.warmup < 0 or args.diag_floor <= 0 or args.factor_scale < 0 or args.prox_reg < 0:
        parser.error("warmup/scales/prox must be nonnegative and diag-floor positive")
    if not 0 <= args.power <= 1:
        parser.error("power must lie in [0, 1]")
    if args.steps % args.frequency or args.warmup % args.frequency:
        parser.error("steps and warmup must be multiples of frequency for complete refresh cycles")
    return args


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _summary_ms(values):
    if not values:
        return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {"mean": statistics.fmean(values) * 1000,
            "median": statistics.median(values) * 1000,
            "min": min(values) * 1000, "max": max(values) * 1000}


def _error(actual, expected):
    delta = (actual - expected).abs()
    return {"max_abs": float(delta.max()),
            "relative_norm": float(delta.norm() / expected.norm().clamp_min(1e-30)),
            "elementwise_failures_rtol1e4_atol1e5": int((~torch.isclose(
                actual, expected, rtol=1e-4, atol=1e-5,
            )).sum())}


def numerical_checks(device, seed, candidate="inverse_cache"):
    """Report strict elementwise failures as well as global norm-relative error."""
    records = []
    generator = torch.Generator(device=device).manual_seed(seed)
    for width in (64, 256, 1536):
        for power in (0.5, 1.0):
            for kind in ("regular", "small_floor", "dependent", "zero"):
                factor = torch.randn(8, width, device=device, generator=generator) * 0.1
                if kind == "dependent":
                    factor[1].copy_(factor[0])
                if kind == "zero":
                    factor.zero_()
                floor = 1e-5 if kind == "small_floor" else 0.3
                diag = torch.full((width,), floor, device=device)
                rows = torch.randn(8, width, device=device, generator=generator)
                old = DiagLowRankMetricPower(factor, diag=diag, power=power)
                if candidate in ("batched_transform", "deferred_checks"):
                    new = batched_metric_powers([(factor, diag)], power=power,
                                               preserve_matrix_ops=candidate == "deferred_checks")[0]
                else:
                    new = CachedInverseProbe(factor, diag=diag, power=power)
                expected, actual = old.solve_right(rows), new.solve_right(rows)
                error = _error(actual, expected)
                if not torch.isfinite(actual).all() or error["relative_norm"] > 1e-4:
                    raise AssertionError(f"inverse-action sanity failed: {width}, {power}, {kind}, {error}")
                records.append({"width": width, "power": power, "case": kind, **error})
    return records


def benchmark(args, device, process_rank):
    # Distinct adapter weights/metrics; shared synthetic factors reduce input
    # storage. This is a geometry microbenchmark, not real Qwen hook traffic.
    generator = torch.Generator(device=device).manual_seed(args.seed)
    records = []
    for _ in range(args.layers):
        for output_width in (args.input_width, args.value_width):
            records.append({
                "weights": (torch.randn(args.rank, args.input_width, device=device, generator=generator) * 0.1,
                            torch.randn(output_width, args.rank, device=device, generator=generator) * 0.1),
                "factors": (torch.randn(args.metric_rank, args.input_width, device=device, generator=generator) * args.factor_scale,
                            torch.randn(args.metric_rank, output_width, device=device, generator=generator) * args.factor_scale),
                "diags": (torch.full((args.input_width,), args.diag_floor, device=device),
                          torch.full((output_width,), args.diag_floor, device=device)),
            })
    generator.manual_seed(args.seed + process_rank + 1)
    inputs = torch.randn(args.rows, args.input_width, device=device, generator=generator)
    gradients = {
        width: torch.randn(args.rows, width, device=device, generator=generator) / args.rows
        for width in (args.input_width, args.value_width)
    }

    def build_metrics(record, cls):
        return tuple(cls(factor, diag=diag, power=args.power)
                     for factor, diag in zip(record["factors"], record["diags"]))

    def build_all_metrics(candidate):
        if candidate and args.candidate in ("batched_transform", "deferred_checks"):
            pairs = [(factor, diag) for record in records
                     for factor, diag in zip(record["factors"], record["diags"])]
            flat = batched_metric_powers(pairs, power=args.power,
                                        preserve_matrix_ops=args.candidate == "deferred_checks")
            return [tuple(flat[index:index + 2]) for index in range(0, len(flat), 2)]
        cls = CachedInverseProbe if candidate else DiagLowRankMetricPower
        return [build_metrics(record, cls) for record in records]

    def project(record, metrics):
        weights = record["weights"]
        grad_output = gradients[weights[1].shape[0]]
        return scaled_low_rank_sum(
            [weights, (inputs, grad_output.T)], [1.0, -0.2], metrics,
            num_iters=0, prox_reg=args.prox_reg,
        )

    projection_errors = []
    reference_metrics = build_all_metrics(False)
    candidate_metrics = build_all_metrics(True)
    gate_records = records if args.candidate != "inverse_cache" else records[:2]
    for index, record in enumerate(gate_records):
        old = project(record, reference_metrics[index])
        new = project(record, candidate_metrics[index])
        for actual, expected in zip(new, old):
            torch.testing.assert_close(actual, expected, rtol=3e-4, atol=3e-6)
            projection_errors.append(_error(actual, expected))
    del reference_metrics, candidate_metrics

    candidate_name = args.candidate if args.candidate != "inverse_cache" else "cached_inverse"
    profiles = {}
    if args.profile_transforms:
        for name, candidate in (("reference", False), (candidate_name, True)):
            profiles[name] = profile_scope(lambda: build_all_metrics(candidate), device=device,
                                          label=name + "_descriptor_construction", output=args.output,
                                          process_rank=process_rank)

    if args.diagnostics_only:
        model = LoRALinear(4, 3, rank=2, bias=False).to(device)
        optimizer = ScaledPSILoraOptimizer(
            model.parameters(), model_context=model, metric_type="lowrank",
            lookahead_iters=0, metric_prox_reg=1e-6, min_metric_prox_reg=1e-6,
            prox_reg=args.prox_reg, scale_prox_reg_with_lr=False,
        )
        states = [{"metric_A": factor.clone(), "metric_B": factor.T.contiguous().clone(),
                   "metric_diag": diag.clone()}
                  for record in records for factor, diag in zip(record["factors"], record["diags"])]
        local_factors = [factor for record in records
                         for factor in (inputs, gradients[record["weights"][1].shape[0]])]
        coefficients = [.05 / args.rows, .05 * args.rows] * len(records)
        packed_states = [{key: value.clone() for key, value in state.items()} for state in states]
        lowrank_metrics = build_all_metrics(False)
        diagonal_metrics = [tuple(diag.pow(args.power) for diag in record["diags"]) for record in records]

        def refresh_factors():
            for state, factor, coefficient in zip(states, local_factors, coefficients):
                optimizer._update_lowrank_metric_factor_lorsum(
                    pstate=state, local_factor=factor, beta2=.95,
                    stat_coefficient=coefficient, group=optimizer.param_groups[0],
                )

        def diagonal_statistics():
            for state, factor, coefficient in zip(states, local_factors, coefficients):
                optimizer._update_lowrank_metric_diag(
                    pstate=state, local_factor=factor, beta2=.95, stat_coefficient=coefficient,
                )

        refresh_factors()
        packed_metric_refresh(optimizer, packed_states, local_factors, coefficients,
                      pack_reductions=not args.async_reductions)
        refresh_errors = []
        for expected, actual in zip(states, packed_states):
            torch.testing.assert_close(actual["metric_A"], expected["metric_A"], rtol=1e-4, atol=1e-5)
            refresh_errors.append(_error(actual["metric_A"], expected["metric_A"]))
        refreshed_metrics = [[DiagLowRankMetricPower(state["metric_A"], diag=state["metric_diag"], power=args.power)
                              for state in bank] for bank in (states, packed_states)]
        refresh_projection_errors = []
        for index, record in enumerate(records):
            expected = project(record, refreshed_metrics[0][2 * index:2 * index + 2])
            actual = project(record, refreshed_metrics[1][2 * index:2 * index + 2])
            for current, old in zip(actual, expected):
                torch.testing.assert_close(current, old, rtol=3e-4, atol=3e-6)
                refresh_projection_errors.append(_error(current, old))
        del refreshed_metrics
        operations = {
            "raw_factor_refresh": refresh_factors,
            ("raw_factor_refresh_async" if args.async_reductions else "raw_factor_refresh_packed"):
                lambda: packed_metric_refresh(optimizer, packed_states, local_factors, coefficients,
                                              pack_reductions=not args.async_reductions),
            "raw_diagonal_statistics": diagonal_statistics,
            "projection_lowrank_reference": lambda: [project(record, metrics) for record, metrics in zip(records, lowrank_metrics)],
            "projection_diagonal_control": lambda: [project(record, metrics) for record, metrics in zip(records, diagonal_metrics)],
        }
        diagnostic_profiles = {}
        if args.profile_transforms:
            for name, operation in operations.items():
                if name.startswith("raw_factor_refresh"):
                    diagnostic_profiles[name] = profile_scope(operation, device=device, label=name,
                                                              output=args.output, process_rank=process_rank)
        phase_trials = {name: [] for name in operations}
        for trial in range(args.trials):
            order = list(operations) if trial % 2 == 0 else list(reversed(operations))
            for name in order:
                for _ in range(args.warmup):
                    operations[name]()
                _sync(device)
                if dist.is_initialized():
                    dist.barrier()
                values = []
                for _ in range(args.steps):
                    start = time.perf_counter()
                    operations[name]()
                    _sync(device)
                    values.append(time.perf_counter() - start)
                values = torch.tensor(values, device=device, dtype=torch.float64)
                if dist.is_initialized():
                    dist.all_reduce(values, op=dist.ReduceOp.MAX)
                phase_trials[name].append(float(values.mean().item()) * 1000)
        return {"projection_errors": projection_errors, "transform_profiles": profiles, "timings": {},
            "diagnostic_profiles": diagnostic_profiles,
            "refresh_errors": refresh_errors, "refresh_projection_errors": refresh_projection_errors,
                "phase_diagnostics": {name: {"trial_mean_ms": values, "median_trial_mean_ms": statistics.median(values)}
                                      for name, values in phase_trials.items()},
                "phase_diagnostic_config": {"beta2": .95, "metric_prox_reg": 1e-6, "metric_sweeps": 1,
                                            "initialized_state": True, "raw_state_evolves": True,
                                            "note": "Separate scopes, not additive training attribution; diagonal projection is a diagnostic metric ablation."}}

    report = {}
    for scope in ("inverse_only", "transform_only", "projection_only", "amortized_projection"):
        measurements = {name: {"values": [], "refresh": [], "ordinary": [], "trials": [], "peaks": []}
                        for name in ("reference", candidate_name)}
        for trial in range(args.trials):
            order = ("reference", candidate_name) if trial % 2 == 0 else (candidate_name, "reference")
            for name in order:
                candidate = name != "reference"
                cls = CachedInverseProbe if candidate else DiagLowRankMetricPower
                metrics = build_all_metrics(candidate)

                def operation(step):
                    refresh = scope == "transform_only" or (scope == "amortized_projection" and step % args.frequency == 0)
                    if refresh and candidate and args.candidate != "inverse_cache":
                        metrics[:] = build_all_metrics(True)
                    for index, record in enumerate(records):
                        if refresh and not (candidate and args.candidate != "inverse_cache"):
                            metrics[index] = build_metrics(record, cls)
                        if scope == "inverse_only":
                            metrics[index][0].solve_right(record["weights"][0])
                            metrics[index][1].solve_left(record["weights"][1])
                        elif scope != "transform_only":
                            project(record, metrics[index])

                for step in range(args.warmup):
                    operation(step)
                _sync(device)
                if dist.is_initialized():
                    dist.barrier()
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                values = []
                for step in range(args.steps):
                    _sync(device)
                    start = time.perf_counter()
                    operation(step)
                    _sync(device)
                    values.append(time.perf_counter() - start)
                peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
                slowest = torch.tensor(values, device=device, dtype=torch.float64)
                if dist.is_initialized():
                    dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
                    peak_tensor = torch.tensor(peak, device=device, dtype=torch.int64)
                    dist.all_reduce(peak_tensor, op=dist.ReduceOp.MAX)
                    peak = int(peak_tensor.item())
                values = slowest.cpu().tolist()
                entry = measurements[name]
                entry["values"].extend(values)
                entry["trials"].append(statistics.fmean(values) * 1000)
                entry["refresh"].extend(value for step, value in enumerate(values) if step % args.frequency == 0)
                entry["ordinary"].extend(value for step, value in enumerate(values) if step % args.frequency != 0)
                entry["peaks"].append(peak)
                del metrics
        scope_report = {}
        for name, entry in measurements.items():
            scope_report[name] = {
                "wall_ms": _summary_ms(entry["values"]),
                "trial_mean_ms": entry["trials"],
                "median_trial_mean_ms": statistics.median(entry["trials"]),
                "peak_allocated_bytes": max(entry["peaks"]),
            }
            if scope == "amortized_projection":
                scope_report[name]["refresh_step_ms"] = _summary_ms(entry["refresh"])
                scope_report[name]["ordinary_step_ms"] = _summary_ms(entry["ordinary"])
        old = scope_report["reference"]["median_trial_mean_ms"]
        new = scope_report[candidate_name]["median_trial_mean_ms"]
        scope_report["median_trial_mean_speedup"] = old / new
        scope_report["median_trial_mean_saved_ms"] = old - new
        report[scope] = scope_report
    return {"projection_errors": projection_errors, "transform_profiles": profiles, "timings": report}


@torch.no_grad()
def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(1)
    # Keep FP32 reduction behavior explicit; no TF32 speedup mixed into comparison.
    torch.backends.cuda.matmul.allow_tf32 = False
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    process_rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA benchmark requires an available GPU")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")
    if world_size > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(seconds=180))
    config = vars(args).copy()
    config["output"] = str(args.output)
    try:
        checks = numerical_checks(device, args.seed, args.candidate)
        result = benchmark(args, device, process_rank)
        if process_rank == 0:
            artifact = {
                "status": "passed_geometry_gate",
                "config": config, "world_size": world_size,
                "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
                "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "worker_command": shlex.join([sys.executable, *sys.argv]),
                "tf32": False, "numerical_checks": checks,
                "scope": __doc__,
                "extra_cache_bytes_full_spectral_rank": (
                    args.layers * (3 * args.input_width + args.value_width) * args.metric_rank * 8
                    if args.candidate == "inverse_cache" else 0
                ),
                **result,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
            print(json.dumps({"output": str(args.output), "world_size": world_size,
                              "numerical_max_relative_error": max(check["relative_norm"] for check in checks),
                              "phase_diagnostics": result.get("phase_diagnostics", {}),
                              "scopes": {scope: {name: data[name]["median_trial_mean_ms"] for name in data if name in ("reference", "cached_inverse", "batched_transform", "deferred_checks")}
                                         | {"saved_ms": data["median_trial_mean_saved_ms"]}
                                         for scope, data in result["timings"].items()}}, indent=2))
    except AssertionError as error:
        if process_rank == 0:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps({
                "status": "numerical_gate_failed", "config": config,
                "worker_command": shlex.join([sys.executable, *sys.argv]),
                "world_size": world_size, "error": str(error),
                "note": "No timing claim for a configuration that failed the preset projection tolerance.",
            }, indent=2) + "\n", encoding="utf-8")
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--qwen-training":
        run_qwen_training(sys.argv[2:])
    else:
        raise SystemExit(main())