#!/usr/bin/env python3

import argparse
import json
import math
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METHODS = (
    "lora_adamw",
    "rplora_adamw",
    "lora_pro",
    "rsvdlora",
    "f_psilora_rf0",
    "f_psilora_rf0_no_grad",
    "f_psilora_rfr",
    "f_psilora_rfr_no_grad",
    "lora_one",
    "dora",
)


@dataclass(frozen=True)
class MethodSpec:
    learning_rate: str
    args: tuple[str, ...]


def estimate_resource_terms(model_config: dict, *, targets: str, rank: int,
                            metric_rank: int, retained_tokens: int) -> dict:
    hidden = model_config["hidden_size"]
    intermediate = model_config["intermediate_size"]
    head_dim = model_config.get("head_dim", hidden // model_config["num_attention_heads"])
    query_width = model_config["num_attention_heads"] * head_dim
    kv_width = model_config["num_key_value_heads"] * head_dim
    shapes = {"q_proj": (hidden, query_width), "k_proj": (hidden, kv_width),
              "v_proj": (hidden, kv_width), "o_proj": (query_width, hidden),
              "gate_proj": (hidden, intermediate), "up_proj": (hidden, intermediate),
              "down_proj": (intermediate, hidden)}
    names = targets.split(",")
    if len(set(names)) != len(names) or any(name not in shapes for name in names):
        raise ValueError("Expected distinct standard Qwen attention/MLP target names")
    if min(rank, metric_rank, retained_tokens) <= 0:
        raise ValueError("Rank, metric rank and retained tokens must be positive")
    layers = model_config["num_hidden_layers"]
    modules = layers * len(names)
    dimension_sum = layers * sum(sum(shapes[name]) for name in names)
    dense_size = layers * sum(shapes[name][0] * shapes[name][1] for name in names)
    return {
        "modules": modules, "dimension_sum": dimension_sum,
        "fp32_adapter_bytes": 4 * rank * dimension_sum,
        "fp32_adapter_gradient_bytes": 4 * rank * dimension_sum,
        "adamw_state_bytes": 8 * rank * dimension_sum + 8 * modules,
        "diagonal_state_bytes": 12 * dimension_sum,
        "lowrank_state_bytes": 4 * ((7 + 4 * metric_rank) * dimension_sum
                                    + modules * (4 * metric_rank**2 + 4 * metric_rank)),
        "bf16_hook_factor_upper_bound_bytes": 2 * retained_tokens * dimension_sum,
        "dense_clipping_gemm_flops": 2 * retained_tokens * dense_size,
        "projection_rank_squared_dimension_term": rank**2 * dimension_sum,
        "scope": "FP32 adapters; rank-one momentum; additive low-rank caches; BF16 hooks. "
                 "State estimates exclude scratch; hook upper bound ignores aliases. "
                 "Not a CUDA peak or runtime prediction.",
    }


def optimizer_storage_snapshot(optimizer) -> dict:
    import torch

    optimizer = getattr(optimizer, "optimizer", optimizer)

    def storages(root):
        seen, result = set(), {}

        def visit(value):
            if id(value) in seen:
                return
            seen.add(id(value))
            if isinstance(value, torch.Tensor):
                storage = value.untyped_storage()
                key = (str(value.device), storage.data_ptr(), storage.nbytes())
                result[key] = storage.nbytes()
            elif isinstance(value, dict):
                for child in value.values():
                    visit(child)
            elif isinstance(value, (tuple, list)):
                for child in value:
                    visit(child)
            elif hasattr(value, "__dict__"):
                visit(vars(value))

        visit(root)
        return result

    state = storages(optimizer.state)
    direct_state = storages([value for parameter_state in optimizer.state.values()
                             for value in parameter_state.values()
                             if isinstance(value, torch.Tensor)])
    scratch = storages(getattr(optimizer, "_scratch_buffers", {}))
    return {"registered_state_bytes": sum(state.values()),
            "direct_tensor_state_bytes": sum(direct_state.values()),
            "nested_state_bytes": sum(size for key, size in state.items() if key not in direct_state),
            "exclusive_scratch_bytes": sum(size for key, size in scratch.items() if key not in state),
            "accounted_union_bytes": sum((state | scratch).values()),
            "scope": "End-of-training storage snapshot including descriptor attributes, not a sampled peak. "
                     "Direct/nested state partition is storage-deduplicated; direct state is not necessarily raw metrics only. "
                     "Excludes parameters, gradients, hook factors and unregistered temporaries."}


def install_resource_accounting() -> None:
    import torch
    import hf_adapter_utils

    callback = hf_adapter_utils.HFProfilerCallback
    original_begin, original_end, original_finish = callback.on_step_begin, callback.on_step_end, callback.on_train_end

    def begin(self, args, state, control, **kwargs):
        index = len(self.profiler.step_records)
        if torch.cuda.is_available() and index <= self.profiler.warmup_steps:
            self._resource_warmup_peak = max(getattr(self, "_resource_warmup_peak", 0),
                                            torch.cuda.max_memory_allocated())
        original_begin(self, args, state, control, **kwargs)
        if index == self.profiler.warmup_steps:
            self._resource_window_start = self.profiler._current_step["start_time"]

    def end(self, args, state, control, **kwargs):
        original_end(self, args, state, control, **kwargs)
        self._resource_window_end = time.perf_counter()

    def finish(self, args, state, control, **kwargs):
        original_finish(self, args, state, control, **kwargs)
        optimizer = kwargs.get("optimizer")
        if optimizer is None:
            raise RuntimeError("Resource accounting callback did not receive an optimizer")
        measured = [step for step in self.profiler.step_records if not step["is_warmup"]]
        report = optimizer_storage_snapshot(optimizer)
        elapsed = (self._resource_window_end - self._resource_window_start) if measured else None
        report.update(measured_steps=len(measured), continuous_window_s=elapsed,
                      continuous_s_per_update=elapsed / len(measured) if measured else None,
                      synchronized_step_mean_s=sum(step["wall_time_s"] for step in measured) / len(measured) if measured else None,
                      training_including_warmup_peak_allocated_bytes=max(
                          getattr(self, "_resource_warmup_peak", 0),
                          max((step["cuda_peak_allocated_bytes"] for step in self.profiler.step_records), default=0)),
                      torch_version=torch.__version__, cuda_version=torch.version.cuda,
                      gpu_name=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                      timing_scope="Same synchronized run including between-step host work, not an independent "
                                   "profiler-disabled timer. Final recursive accounting is outside timing.")
        rank = int(os.environ.get("RANK", "0"))
        path = self.profiler.output_file.parent / f"resource_snapshot.rank{rank}.json"
        path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    callback.on_step_begin, callback.on_step_end, callback.on_train_end = begin, end, finish


def method_specs(rank: int, metric_rank: int | None = None, metric_refresh_frequency: int = 5) -> dict[str, MethodSpec]:
    metric_multiplier = "1" if metric_rank is None else format(metric_rank / rank, ".12g")
    adamw = (
        "--optim", "adamw_torch", "--adam_beta1", "0.9", "--adam_beta2", "0.99",
        "--adam_epsilon", "1e-8",
    )
    lora = ("--lora_rank", str(rank), "--lora_alpha", str(rank))
    f_psilora = (
        "--optim", "sgd", "--momentum", "0.9", "--adapter_method", "lora",
        "--adapter_optimizer", "scaled_psilora", *lora, "--psilora_lookahead_iters", "0",
        "--psilora_beta1", "0.0",
        "--psilora_clip_norm_mode", "bf16_output",
        "--psilora_update_prox_reg", "1e-5", "--psilora_momentum_prox_reg", "1e-5",
        "--psilora_metric_prox_reg", "1e-5", "--psilora_min_update_prox_reg", "1e-6",
        "--psilora_min_momentum_prox_reg", "1e-6", "--psilora_min_metric_prox_reg", "1e-6",
        "--psilora_damping", "1e-5",
        "--psilora_kfac_metric", "true", "--psilora_metric_power", "0.5",
        "--learning_rate_for_non_lora", "1e-4",
    )
    return {
        "lora_adamw": MethodSpec("5e-4", ("--adapter_method", "lora", "--adapter_optimizer", "default", *lora, *adamw)),
        "rplora_adamw": MethodSpec("5e-4", ("--adapter_method", "lora", "--adapter_optimizer", "precond_lora", *lora, "--psilora_prox_reg", "1e-6", *adamw)),
        "lora_pro": MethodSpec("2e-4", ("--adapter_method", "lora", "--adapter_optimizer", "lora_pro", *lora, *adamw)),
        "rsvdlora": MethodSpec("2e-4", ("--adapter_method", "svdlora", "--adapter_optimizer", "default", *lora, "--svdlora_projection_backend", "randomized", *adamw)),
        "f_psilora_rf0": MethodSpec("0.2", (*f_psilora, "--psilora_beta2", "0.99", "--psilora_metric_type", "diagonal", "--psilora_momentum_rank_multiplier", "1e-10")),
        "f_psilora_rf0_compiled": MethodSpec("0.2", (*f_psilora, "--psilora_beta2", "0.99", "--psilora_metric_type", "diagonal", "--psilora_momentum_rank_multiplier", "1e-10", "--psilora_compile_projection")),
        "f_psilora_rf0_compiled_no_grad": MethodSpec("0.2", (*f_psilora, "--psilora_beta2", "0.99", "--psilora_metric_type", "diagonal", "--psilora_momentum_rank_multiplier", "1e-10", "--psilora_compile_projection", "--psilora_no_lora_autograd_grads", "true")),
        "f_psilora_rf0_no_grad": MethodSpec("0.2", (*f_psilora, "--psilora_beta2", "0.99", "--psilora_metric_type", "diagonal", "--psilora_momentum_rank_multiplier", "1e-10", "--psilora_no_lora_autograd_grads", "true")),
        "f_psilora_rfr": MethodSpec("0.2", (*f_psilora, "--psilora_beta2", "0.95", "--psilora_metric_type", "lowrank", "--psilora_metric_rank_multiplier", metric_multiplier, "--psilora_momentum_rank_multiplier", "1e-10", "--psilora_precondition_frequency", str(metric_refresh_frequency))),
        "f_psilora_rfr_no_grad": MethodSpec("0.2", (*f_psilora, "--psilora_beta2", "0.95", "--psilora_metric_type", "lowrank", "--psilora_metric_rank_multiplier", metric_multiplier, "--psilora_momentum_rank_multiplier", "1e-10", "--psilora_precondition_frequency", str(metric_refresh_frequency), "--psilora_no_lora_autograd_grads", "true")),
        "lora_one": MethodSpec("5e-4", ("--adapter_method", "lora", "--adapter_optimizer", "lora_one", *lora, "--lora_one_init_batch_size", "1", "--lora_one_init_iters", "8", "--lora_one_gamma", "128", *adamw)),
        "dora": MethodSpec("5e-4", ("--adapter_method", "dora", "--adapter_optimizer", "default", *lora, *adamw)),
        "galore": MethodSpec("1e-4", ("--adapter_method", "full", "--adapter_optimizer", "galore", "--galore_rank", str(rank), "--galore_update_proj_gap", "200", "--galore_scale", "0.25", "--galore_proj_type", "std", *adamw)),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark matched Qwen2.5-1.5B resource usage.")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "output" / "qwen_resource_comparison")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS),
                        help="benchmark method IDs; compiled diagonal variants and galore are opt-in")
    parser.add_argument("--learning-rate", action="append", nargs=2, metavar=("METHOD", "VALUE"), default=[],
                        help="repeatable method-specific LR override for equal-budget calibration")
    parser.add_argument("--num-gpus", type=int, default=1)
    parser.add_argument("--ddp-timeout", type=int, default=1800, help="distributed operation timeout in seconds")
    parser.add_argument("--precision", choices=("bf16",), default="bf16")
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--global-batch-size", type=int, default=32)
    parser.add_argument("--per-device-train-batch-size", type=int, default=8)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--metric-rank", type=int, default=None, help="fixed low-rank F metric rank; default follows adapter rank")
    parser.add_argument("--precondition-frequency", "--metric-refresh-frequency", type=int, default=5,
                        help="low-rank F metric refresh cadence")
    parser.add_argument("--metric-transform", choices=("reference", "batched_transform", "deferred_checks", "shared_inputs"), default="reference",
                        help="benchmark-only transformed low-rank metric implementation")
    parser.add_argument("--adamw-implementation", choices=("adamw_torch", "adamw_torch_fused"), default="adamw_torch")
    parser.add_argument("--resource-accounting", action="store_true", help="final recursive storage snapshot and continuous measured-window timer")
    parser.add_argument("--clip-norm-candidate", choices=("reference", "vector_norm"), default="reference",
                        help="benchmark-only single-packet BF16 clipping reduction")
    parser.add_argument("--psilora-clip-norm-mode", choices=("bf16_output", "factor_norm", "lora_norm", "fp32"), default="bf16_output",
                        help="clipping norm mode passed to F-PSILoRA methods")
    parser.add_argument("--psilora-metric-comm-mode", choices=("auto", "all_reduce", "reduce_scatter"), default=None,
                        help="optional DDP collective mode override for F-PSILoRA methods")
    parser.add_argument("--preprocessing-num-workers", type=int, default=None)
    parser.add_argument("--cuda-attribution", action="store_true", help="benchmark-only CUDA-stream phase intervals")
    parser.add_argument("--trace-steps", type=int, default=0)
    parser.add_argument("--target-modules", default="q_proj,v_proj")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--measured-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summarize-training", action="store_true")
    parser.add_argument("--summarize-peak-memory", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true", help="keep incomplete peak-memory cases as explicit N/A rows")
    parser.add_argument("--summarize-attribution", action="store_true")
    args = parser.parse_args(argv)
    if args.allow_incomplete and not args.summarize_peak_memory:
        parser.error("--allow-incomplete requires --summarize-peak-memory")
    specs = method_specs(args.rank)
    unknown = sorted(set(args.methods) - set(specs))
    if unknown:
        parser.error(f"unsupported methods: {', '.join(unknown)}")
    args.learning_rates = {}
    for method, value in args.learning_rate:
        try:
            rate = float(value)
        except ValueError:
            parser.error("--learning-rate VALUE must be a positive finite number")
        if method not in args.methods or method in args.learning_rates or not math.isfinite(rate) or rate <= 0:
            parser.error("--learning-rate requires a selected method, a unique override and a positive finite value")
        args.learning_rates[method] = format(rate, ".12g")
    if args.warmup_steps < 20 or args.measured_steps < 100:
        parser.error("resource comparisons require at least 20 warm-up and 100 measured steps")
    for name in ("num_gpus", "ddp_timeout", "rank", "block_size", "global_batch_size", "per_device_train_batch_size", "precondition_frequency"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.metric_rank is not None and args.metric_rank <= 0:
        parser.error("--metric-rank must be positive; use the diagonal method for rank zero")
    if args.preprocessing_num_workers is not None and args.preprocessing_num_workers <= 0:
        parser.error("--preprocessing-num-workers must be positive")
    if args.metric_transform != "reference" and any(method not in ("f_psilora_rfr", "f_psilora_rfr_no_grad") for method in args.methods):
        parser.error("experimental metric transforms require low-rank F-PSILoRA methods only")
    if args.clip_norm_candidate != "reference" and any(not method.startswith("f_psilora_") for method in args.methods):
        parser.error("experimental clipping requires F-PSILoRA methods only")
    if not args.target_modules.strip() or any(not name.strip() for name in args.target_modules.split(",")):
        parser.error("--target-modules must be a comma-separated list of module names")
    micro_global_batch = args.num_gpus * args.per_device_train_batch_size
    if args.global_batch_size % micro_global_batch != 0:
        parser.error("--global-batch-size must be divisible by --num-gpus * --per-device-train-batch-size")
    return args


def build_command(args: argparse.Namespace, method: str, case_dir: Path) -> list[str]:
    spec = method_specs(
        args.rank, getattr(args, "metric_rank", None),
        getattr(args, "precondition_frequency", getattr(args, "metric_refresh_frequency", 5)),
    )[method]
    method_args = list(spec.args)
    if "--optim" in method_args:
        index = method_args.index("--optim")
        if method_args[index + 1] == "adamw_torch":
            method_args[index + 1] = getattr(args, "adamw_implementation", "adamw_torch")
    if "--psilora_clip_norm_mode" in method_args:
        clip_idx = method_args.index("--psilora_clip_norm_mode")
        method_args[clip_idx + 1] = getattr(args, "psilora_clip_norm_mode", "bf16_output")
    comm_mode = getattr(args, "psilora_metric_comm_mode", None)
    if comm_mode is not None and method.startswith("f_psilora_"):
        method_args.extend(("--psilora_metric_comm_mode", comm_mode))
    total_steps = args.warmup_steps + args.measured_steps
    gradient_accumulation = args.global_batch_size // (args.num_gpus * args.per_device_train_batch_size)
    command = [
        "torchrun", "--standalone", "--nproc_per_node", str(args.num_gpus), "src/run_clm.py",
        "--model_name_or_path", args.model, "--dataset_name", "wikitext",
        "--dataset_config_name", "wikitext-103-raw-v1", "--target_modules", getattr(args, "target_modules", "q_proj,v_proj"),
        "--do_train", "--do_eval", "--block_size", str(args.block_size),
        "--per_device_train_batch_size", str(args.per_device_train_batch_size),
        "--per_device_eval_batch_size", str(args.per_device_train_batch_size),
        "--gradient_accumulation_steps", str(gradient_accumulation), "--max_steps", str(total_steps),
        "--eval_strategy", "no", "--save_strategy", "no", "--logging_steps", "10",
        "--bf16", "--dtype", "bfloat16", "--lr_scheduler_type", "linear", "--warmup_ratio", "0.03",
        "--ddp_find_unused_parameters", "false", "--report_to", "none",
        "--ddp_timeout", str(getattr(args, "ddp_timeout", 1800)),
        "--weight_decay", "0.0", "--seed", str(args.seed), "--learning_rate", getattr(args, "learning_rates", {}).get(method, spec.learning_rate),
        "--output_dir", str(case_dir / "trainer"), "--overwrite_output_dir",
        "--profile_runtime", "--profile_warmup_steps", str(args.warmup_steps),
        "--profile_output_file", str(case_dir / "profile.json"),
        "--profile_csv_output_file", str(case_dir / "profile.csv"),
        *method_args,
    ]
    if getattr(args, "gradient_checkpointing", True):
        command.append("--gradient_checkpointing")
    if getattr(args, "preprocessing_num_workers", None) is not None:
        command.extend(("--preprocessing_num_workers", str(args.preprocessing_num_workers)))
    if getattr(args, "trace_steps", 0):
        command.extend(("--profile_trace_steps", str(args.trace_steps)))
    transform = getattr(args, "metric_transform", "reference")
    attribution = getattr(args, "cuda_attribution", False)
    accounting = getattr(args, "resource_accounting", False)
    clip_candidate = getattr(args, "clip_norm_candidate", "reference")
    if transform != "reference" or attribution or accounting or clip_candidate != "reference":
        if transform != "reference" and method not in ("f_psilora_rfr", "f_psilora_rfr_no_grad"):
            raise ValueError("experimental metric transforms require a low-rank F-PSILoRA method")
        command[4:5] = ["scripts/benchmark_lowrank_inverse_cache.py", "--qwen-training", "--transform-candidate", transform]
        if attribution:
            command.insert(8, "--cuda-attribution")
        if accounting:
            command.insert(8, "--resource-accounting")
        if clip_candidate != "reference":
            command[8:8] = ["--clip-norm-candidate", clip_candidate]
    return command


def is_completed(case_dir: Path, num_gpus: int) -> bool:
    if not (case_dir / "trainer" / "all_results.json").is_file():
        return False
    rank_profiles = list(case_dir.glob("profile.rank*.json"))
    if rank_profiles:
        return len(rank_profiles) == num_gpus
    return num_gpus == 1 and (case_dir / "profile.json").is_file()


def summarize_training(output_root: Path) -> dict:
    from benchmark_qwen_f_psilora_ddp_diagnostics import DiagnosticCase, _load_case_summary

    matched_keys = ("model", "rank", "metric_rank", "target_modules", "num_gpus", "precision",
                    "warmup_steps", "measured_steps", "precondition_frequency", "block_size",
                    "global_batch_size", "per_device_train_batch_size", "gradient_accumulation_steps", "seed",
                    "cuda_attribution", "trace_steps")
    rows, comparisons = [], []
    for seed_dir in sorted(output_root.glob("seed*")):
        seed_rows = {}
        for variant in ("reference", "batched_transform", "deferred_checks", "shared_inputs"):
            case_dir = seed_dir / variant / "f_psilora_rfr"
            config_path = case_dir / "run_config.json"
            if not config_path.exists():
                continue
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if not is_completed(case_dir, config["num_gpus"]):
                continue
            row = _load_case_summary(DiagnosticCase(variant, "f_psilora_rfr"), case_dir)
            row.update(seed=config["seed"], variant=variant, config_path=str(config_path), config=config)
            row["eval_perplexity"] = math.exp(row["validation_loss"])
            row["tokens_per_second"] = config["global_tokens_per_step"] / row["slowest_rank_mean_step_time_s"]
            rows.append(row)
            seed_rows[variant] = row
        reference = seed_rows.get("reference")
        if reference is None:
            continue
        for variant, candidate in seed_rows.items():
            if variant == "reference":
                continue
            mismatches = [key for key in matched_keys if reference["config"].get(key) != candidate["config"].get(key)]
            if mismatches:
                raise ValueError(f"Unmatched {seed_dir.name}/{variant} configuration: {mismatches}")
            old_time, new_time = reference["slowest_rank_mean_step_time_s"], candidate["slowest_rank_mean_step_time_s"]
            perplexity_change = math.expm1(candidate["validation_loss"] - reference["validation_loss"])
            comparisons.append({
                "seed": candidate["seed"], "variant": variant,
                "step_time_saved_ms": (old_time - new_time) * 1000,
                "relative_step_time_reduction": 1 - new_time / old_time,
                "throughput_speedup": old_time / new_time,
                "validation_loss_delta": candidate["validation_loss"] - reference["validation_loss"],
                "relative_perplexity_delta": perplexity_change,
                "quality_within_pilot_tolerance": math.isfinite(perplexity_change) and perplexity_change <= .005,
                "peak_allocated_delta_bytes": candidate["max_peak_allocated_bytes"] - reference["max_peak_allocated_bytes"],
            })
    report = {"benchmark": "batched_transform_qwen_training", "runs": rows, "paired_comparisons": comparisons,
              "criterion": {"relative_perplexity_tolerance": .005,
                            "note": "Pilot criterion only; short matched trajectories do not prove long-run convergence."}}
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "training_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _attribution_phase_means(steps, wall):
    phases = {}
    for label in ("forward", "backward", "optimizer", "clip", "staging", "raw_stats", "raw_factor",
                  "transform", "projection", "metric_inverse", "metric_multiply",
                  "projection_proximal_solve", "parameter_copy"):
        phases[label] = sum(step["metrics"].get(f"attrib_stream_{label}_s", 0.) for step in steps) / len(steps)
    phases["raw_stats_excluding_factor"] = phases["raw_stats"] - phases["raw_factor"]
    phases["optimizer_other"] = phases["optimizer"] - sum(phases[key] for key in
                                                          ("clip", "staging", "raw_stats", "transform", "projection"))
    phases["outside_macro_intervals"] = wall - sum(phases[key] for key in ("forward", "backward", "optimizer"))
    return phases


def summarize_attribution(output_root: Path) -> dict:
    rows = []
    common_keys = ("model", "rank", "target_modules", "gradient_checkpointing", "num_gpus", "precision",
                   "warmup_steps", "measured_steps", "trace_steps", "block_size", "global_batch_size",
                   "per_device_train_batch_size", "gradient_accumulation_steps", "seed")
    reference_config = None
    for case_dir in sorted(output_root.iterdir()):
        config_path = case_dir / "run_config.json"
        if not config_path.is_file():
            continue
        config = json.loads(config_path.read_text())
        if not is_completed(case_dir, config["num_gpus"]):
            continue
        if not config.get("cuda_attribution"):
            raise ValueError(f"{case_dir}: missing CUDA attribution instrumentation")
        if reference_config is not None:
            mismatches = [key for key in common_keys if config.get(key) != reference_config.get(key)]
            if mismatches:
                raise ValueError(f"Unmatched attribution configuration: {mismatches}")
        reference_config = config
        paths = sorted(case_dir.glob("profile.rank*.json")) or [case_dir / "profile.json"]
        candidates = []
        for path in paths:
            profile = json.loads(path.read_text())
            steps = [step for step in profile["steps"] if not step["is_warmup"] and
                     step["step_index"] >= config["warmup_steps"] + config.get("trace_steps", 0)]
            if not steps or any("attrib_stream_optimizer_s" not in step["metrics"] for step in steps):
                raise ValueError(f"{path}: no complete untraced attribution samples")
            wall = sum(step["wall_time_s"] for step in steps) / len(steps)
            candidates.append((wall, profile["rank"], steps, _attribution_phase_means(steps, wall)))
        wall, rank, steps, phases = max(candidates, key=lambda value: value[0])
        refresh = [step for step in steps if step["metrics"].get("attrib_calls_raw_factor", 0) > 0]
        ordinary = [step for step in steps if step["metrics"].get("attrib_calls_raw_factor", 0) == 0]
        rows.append({"method": config["method"], "rank": rank, "steps": len(steps), "wall_s": wall,
                     "rank_mean_wall_range_s": [min(value[0] for value in candidates), max(value[0] for value in candidates)],
                     "stream_intervals_s": phases, "config_path": str(config_path),
                     "rank_stream_intervals_s": [{"rank": value[1], "wall_s": value[0], "phases_s": value[3]} for value in candidates],
                     "mean_rank_wall_s": sum(value[0] for value in candidates) / len(candidates),
                     "mean_rank_stream_intervals_s": {key: sum(value[3][key] for value in candidates) / len(candidates) for key in phases},
                     "refresh_steps": len(refresh), "ordinary_steps": len(ordinary),
                     "refresh_wall_s": sum(step["wall_time_s"] for step in refresh) / len(refresh) if refresh else None,
                     "ordinary_wall_s": sum(step["wall_time_s"] for step in ordinary) / len(ordinary) if ordinary else None})
    report = {"runs": rows, "note": "Stream elapsed intervals include dispatch gaps and NCCL waiting; not kernel-only costs. "
              "raw_factor is nested in raw_stats; inverse/multiply/proximal/copy are nested in projection. Traced updates excluded."}
    by_method = {row["method"]: row for row in rows}
    if "f_psilora_rf0" in by_method and "f_psilora_rfr" in by_method:
        lowrank, diagonal = by_method["f_psilora_rfr"], by_method["f_psilora_rf0"]
        report["lowrank_minus_diagonal_s"] = {"wall": lowrank["wall_s"] - diagonal["wall_s"],
            **{key: lowrank["stream_intervals_s"][key] - diagonal["stream_intervals_s"][key]
               for key in lowrank["stream_intervals_s"]}}
        report["mean_rank_lowrank_minus_diagonal_s"] = {"wall": lowrank["mean_rank_wall_s"] - diagonal["mean_rank_wall_s"],
            **{key: lowrank["mean_rank_stream_intervals_s"][key] - diagonal["mean_rank_stream_intervals_s"][key]
               for key in lowrank["mean_rank_stream_intervals_s"]}}
    (output_root / "attribution_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def summarize_peak_memory(output_root: Path, *, allow_incomplete: bool = False) -> dict:
    rows, groups = [], {}
    matched_keys = ("model", "rank", "target_modules", "num_gpus", "precision", "gradient_checkpointing",
                    "block_size", "global_batch_size", "per_device_train_batch_size",
                    "gradient_accumulation_steps", "warmup_steps", "measured_steps", "seed")
    for config_path in sorted(output_root.rglob("run_config.json")):
        case = config_path.parent
        config = json.loads(config_path.read_text())
        if not is_completed(case, config["num_gpus"]):
            if allow_incomplete:
                row = {"method": config["method"], "num_gpus": config["num_gpus"], "seed": config["seed"],
                       "config_path": str(config_path), "config": config, "ranks": [],
                       "status": "incomplete", "validation_loss": None,
                       "error": f"Incomplete benchmark; see {case / 'stderr.log'}"}
                for key in ("measured_peak_allocated_bytes", "measured_peak_reserved_bytes",
                            "including_warmup_peak_allocated_bytes", "registered_state_bytes",
                            "exclusive_scratch_bytes", "accounted_union_bytes"):
                    row[key] = None
                rows.append(row)
                continue
            raise ValueError(f"Incomplete benchmark: {case}")
        profiles = sorted(case.glob("profile.rank*.json")) or [case / "profile.json"]
        snapshots = sorted(case.glob("resource_snapshot.rank*.json"))
        if len(snapshots) != config["num_gpus"]:
            raise ValueError(f"Missing final resource snapshots: {case}")
        rank_rows = []
        for profile_path in profiles:
            rank = int(profile_path.stem.split("rank")[-1]) if ".rank" in profile_path.stem else 0
            profile = json.loads(profile_path.read_text())
            measured = [step for step in profile["steps"] if not step["is_warmup"]]
            if len(measured) != config["measured_steps"]:
                raise ValueError(f"Unexpected measured-step count: {profile_path}")
            snapshot = json.loads((case / f"resource_snapshot.rank{rank}.json").read_text())
            if snapshot["measured_steps"] != len(measured):
                raise ValueError(f"Snapshot/profile step count mismatch: {case}")
            rank_rows.append({
                "rank": rank,
                "measured_peak_allocated_bytes": max(step["cuda_peak_allocated_bytes"] for step in measured),
                "measured_peak_reserved_bytes": max(step["cuda_peak_reserved_bytes"] for step in measured),
                "including_warmup_peak_allocated_bytes": snapshot["training_including_warmup_peak_allocated_bytes"],
                "registered_state_bytes": snapshot["registered_state_bytes"],
                "exclusive_scratch_bytes": snapshot["exclusive_scratch_bytes"],
                "accounted_union_bytes": snapshot["accounted_union_bytes"],
            })
        results = json.loads((case / "trainer" / "all_results.json").read_text())
        row = {"method": config["method"], "num_gpus": config["num_gpus"], "seed": config["seed"],
               "config_path": str(config_path), "config": config, "ranks": rank_rows,
             "status": "completed", "validation_loss": results.get("eval_loss")}
        for key in rank_rows[0]:
            if key != "rank":
                row[key] = max(rank_row[key] for rank_row in rank_rows)
        rows.append(row)
        group = tuple(config[key] for key in matched_keys)
        methods = groups.setdefault(group, {})
        if config["method"] in methods:
            raise ValueError(f"Duplicate method in matched workload: {case}")
        methods[config["method"]] = row
    comparisons = []
    for methods in groups.values():
        baseline = methods.get("lora_adamw")
        if baseline is None:
            continue
        for method, row in methods.items():
            if method == "lora_adamw":
                continue
            comparisons.append({"method": method, "num_gpus": row["num_gpus"], "seed": row["seed"],
                                "block_size": row["config"]["block_size"],
                                "per_device_train_batch_size": row["config"]["per_device_train_batch_size"],
                                "peak_allocated_saved_bytes": baseline["measured_peak_allocated_bytes"] - row["measured_peak_allocated_bytes"],
                                "relative_peak_reduction": 1 - row["measured_peak_allocated_bytes"] / baseline["measured_peak_allocated_bytes"],
                                "relative_including_warmup_peak_reduction": 1 - row["including_warmup_peak_allocated_bytes"] / baseline["including_warmup_peak_allocated_bytes"],
                                "including_warmup_saved_bytes": baseline["including_warmup_peak_allocated_bytes"] - row["including_warmup_peak_allocated_bytes"]})
    report = {"runs": rows, "matched_comparisons": comparisons,
              "scope": "Worst per-device PyTorch allocator peak across ranks, not summed GPU memory. "
                       "Training only; validation is excluded. Registered-state/scratch are final snapshots, not peaks."}
    (output_root / "peak_memory_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.summarize_peak_memory:
        print(json.dumps(summarize_peak_memory(args.output_root, allow_incomplete=args.allow_incomplete)["matched_comparisons"], indent=2))
        return 0
    if args.summarize_attribution:
        print(json.dumps(summarize_attribution(args.output_root), indent=2))
        return 0
    if args.summarize_training:
        print(json.dumps(summarize_training(args.output_root)["paired_comparisons"], indent=2))
        return 0
    for method in args.methods:
        case_dir = args.output_root / method
        command = build_command(args, method, case_dir)
        config_path = case_dir / "run_config.json"
        if not args.dry_run and config_path.exists():
            previous = json.loads(config_path.read_text(encoding="utf-8"))
            if previous.get("command") != command:
                print(f"[{method}] configuration differs from {config_path}; use a new --output-root", file=sys.stderr)
                return 2
        if is_completed(case_dir, args.num_gpus):
            if not config_path.exists():
                print(f"[{method}] legacy artifacts have no run_config.json; configuration cannot be verified")
            print(f"[{method}] skipping completed run")
            continue
        if args.dry_run:
            print(f"[{method}] {shlex.join(command)}")
            continue
        case_dir.mkdir(parents=True, exist_ok=True)
        lowrank = "--psilora_metric_rank_multiplier" in command
        config = {
            "schema_version": 1,
            "method": method,
            "model": args.model,
            "rank": args.rank,
            "metric_rank": (args.metric_rank if args.metric_rank is not None else args.rank) if lowrank else None,
            "target_modules": args.target_modules,
            "gradient_checkpointing": args.gradient_checkpointing,
            "num_gpus": args.num_gpus,
            "ddp_timeout": args.ddp_timeout,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE"),
            "precision": args.precision,
            "warmup_steps": args.warmup_steps,
            "measured_steps": args.measured_steps,
            "precondition_frequency": args.precondition_frequency if lowrank else None,
            "metric_transform": args.metric_transform if lowrank else None,
            "adamw_implementation": args.adamw_implementation if "adamw" in " ".join(command) else None,
            "resource_accounting": args.resource_accounting,
            "clip_norm_candidate": args.clip_norm_candidate,
            "psilora_clip_norm_mode": args.psilora_clip_norm_mode if method.startswith("f_psilora_") else None,
            "psilora_metric_comm_mode": args.psilora_metric_comm_mode if method.startswith("f_psilora_") else None,
            "preprocessing_num_workers": args.preprocessing_num_workers,
            "cuda_attribution": args.cuda_attribution,
            "trace_steps": args.trace_steps,
            "block_size": args.block_size,
            "global_batch_size": args.global_batch_size,
            "per_device_train_batch_size": args.per_device_train_batch_size,
            "gradient_accumulation_steps": args.global_batch_size // (args.num_gpus * args.per_device_train_batch_size),
            "global_tokens_per_step": args.global_batch_size * args.block_size,
            "local_retained_token_budget": (args.global_batch_size // args.num_gpus) * args.block_size,
            "seed": args.seed,
            "learning_rate": command[command.index("--learning_rate") + 1],
            "command": command,
        }
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        with (case_dir / "stdout.log").open("w", encoding="utf-8") as stdout, (case_dir / "stderr.log").open("w", encoding="utf-8") as stderr:
            completed = subprocess.run(command, cwd=REPO_ROOT, env=os.environ.copy(), stdout=stdout, stderr=stderr, check=False)
        if completed.returncode != 0:
            print(f"{method} failed; see {case_dir / 'stderr.log'}", file=sys.stderr)
            return completed.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())