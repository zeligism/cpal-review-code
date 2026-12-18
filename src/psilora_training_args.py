from dataclasses import dataclass, field
from typing import Iterable, Optional

from transformers import Seq2SeqTrainingArguments, TrainingArguments


ADAPTER_METHOD_CHOICES = ("full", "lora", "dora", "svdlora")
ADAPTER_OPTIMIZER_CHOICES = (
    "default",
    "galore",
    "lora_one",
    "lora_pro",
    "precond_lora",
    "psilora",
    "psilora_async",
    "psilora_proj",
    "psilora_fista",
    "scaled_psilora",
    "scaled_psilora_async",
    "f3_psilora",
    "svdlora_fista",
)
PSILORA_OPTIMIZER_CHOICES = (
    "psilora",
    "psilora_async",
    "psilora_proj",
    "psilora_fista",
    "scaled_psilora",
    "scaled_psilora_async",
    "f3_psilora",
)

PSILORA_HPARAM_DEFAULTS = {
    "psilora_prox_reg": 1e-5,
    "psilora_update_prox_reg": None,
    "psilora_momentum_prox_reg": None,
    "psilora_metric_prox_reg": None,
    "psilora_min_metric_prox_reg": 1e-8,
    "psilora_min_momentum_prox_reg": 0.0,
    "psilora_min_update_prox_reg": 1e-5,
    "psilora_lookahead_iters": 1,
    "psilora_damping": 1e-5,
    "psilora_beta1": 0.9,
    "psilora_beta2": 0.999,
    "psilora_kfac_metric": False,
    "psilora_metric_type": "diagonal",
    "psilora_lowrank_diag_scale": 1.0,
    "psilora_lowrank_power_mode": "additive",
    "psilora_metric_power": 0.5,
    "psilora_precondition_frequency": 1,
    "psilora_start_preconditioning_step": -1,
    "psilora_metric_comm_mode": "auto",
    "psilora_compile_projection": False,
    "psilora_clip_norm_mode": "fp32",
}

SVDLORA_HPARAM_DEFAULTS = {
    "svdlora_projection_backend": "full",
    "svdlora_singular_value_power": 0.5,
    "svdlora_randomized_oversample": 8,
    "svdlora_randomized_niter": 2,
    "svdlora_lanczos_maxiter": 20,
    "svdlora_lanczos_tol": 1e-5,
    "svdlora_projection_fallback_to_full": True,
}

REMOVED_ADAPTER_RUNTIME_FLAGS = {
    "psilora_inv_free": (
        "`--psilora_inv_free` was removed because inverse-free solves are now always enabled."
    ),
    "psilora_combined_subspace_iteration": (
        "`--psilora_combined_subspace_iteration` was removed because the combined update path is now always enabled."
    ),
    "hf_internal_grad_clip_disabled": (
        "`--hf_internal_grad_clip_disabled` was removed; HF grad clipping is now internally disabled on adapter optimizers "
        "to keep grad-norm logging behavior."
    ),
    "psilora_momentum_rank": (
        "`--psilora_momentum_rank` was removed; use `--psilora_momentum_rank_multiplier` "
        "(or shared `--psilora_rank_multiplier`) instead."
    ),
    "psilora_rank_mult": (
        "`--psilora_rank_mult` was removed; use `--psilora_rank_multiplier`."
    ),
    "psilora_lowrank_metric_update": (
        "`--psilora_lowrank_metric_update` was removed; scaled PSI-LoRA low-rank metrics now always "
        "use the LoRSum PSD factor plus diagonal-floor update."
    ),
    "psilora_factor_accumulation": (
        "`--psilora_factor_accumulation` was removed; use `--adapter_optimizer f3_psilora` "
        "for fixed-memory projected gradient accumulation."
    ),
}


@dataclass(frozen=True)
class ResolvedAdapterConfig:
    method: str
    optimizer: str

    @property
    def enabled(self) -> bool:
        return self.method != "full"

    @property
    def family(self) -> str | None:
        if self.method == "svdlora":
            return "svdlora"
        if self.method == "dora":
            return "dora"
        if self.method == "lora" and self.optimizer in PSILORA_OPTIMIZER_CHOICES:
            return "psilora"
        if self.method == "lora":
            return "lora"
        return None

    @property
    def uses_lora_one_init(self) -> bool:
        return self.optimizer == "lora_one"

    @property
    def uses_svdlora_custom_modules(self) -> bool:
        return self.method == "svdlora"

    @property
    def uses_svdlora_fista_callback(self) -> bool:
        return self.optimizer == "svdlora_fista"

    @property
    def optimizer_mode(self) -> str:
        if self.optimizer == "galore":
            return "galore"
        if self.optimizer == "lora_pro":
            return "lora_pro"
        if self.optimizer == "precond_lora":
            return "precond_lora"
        if self.optimizer in PSILORA_OPTIMIZER_CHOICES:
            return "psilora"
        return "default"

    @property
    def psilora_variant(self) -> str | None:
        if self.optimizer in PSILORA_OPTIMIZER_CHOICES:
            return self.optimizer
        return None


@dataclass(frozen=True)
class ResolvedPSILoRAHyperparams:
    prox_reg: float
    update_prox_reg: float
    momentum_prox_reg: float
    metric_prox_reg: float
    min_metric_prox_reg: float
    min_momentum_prox_reg: float
    min_update_prox_reg: float
    lookahead_iters: int
    damping: float
    beta1: float
    beta2: float
    kfac_metric: bool
    metric_type: str
    lowrank_diag_scale: float
    lowrank_power_mode: str
    metric_power: float
    rank_multiplier: float
    momentum_rank_multiplier: float
    metric_rank_multiplier: float
    scale_prox_reg_with_lr: bool
    scaled_momentum_mode: str
    precondition_frequency: int
    start_preconditioning_step: int
    metric_comm_mode: str
    compile_projection: bool
    clip_norm_mode: str
    lora_pro_eps: float


@dataclass(frozen=True)
class ResolvedSVDLoRAHyperparams:
    projection_backend: str
    singular_value_power: float
    randomized_oversample: int
    randomized_niter: int
    lanczos_maxiter: int
    lanczos_tol: float
    projection_fallback_to_full: bool


def _normalize_choice(raw_value, *, field_name: str, choices: tuple[str, ...]) -> str:
    value = raw_value.value if hasattr(raw_value, "value") else raw_value
    normalized = str(value).strip().lower()
    if normalized not in choices:
        raise ValueError(
            f"`--{field_name}` must be one of {', '.join(choices)}. Received: {raw_value!r}"
        )
    return normalized


def normalize_adapter_optimizer_name(raw_optimizer: str, *, warn_legacy: bool = True) -> str:
    del warn_legacy
    return _normalize_choice(
        raw_optimizer,
        field_name="adapter_optimizer",
        choices=ADAPTER_OPTIMIZER_CHOICES,
    )


def resolve_psilora_hyperparams(training_args) -> ResolvedPSILoRAHyperparams:
    rank_multiplier = float(getattr(training_args, "psilora_rank_multiplier", 1.0))
    raw_momentum_rank_multiplier = getattr(training_args, "psilora_momentum_rank_multiplier", None)
    raw_metric_rank_multiplier = getattr(training_args, "psilora_metric_rank_multiplier", None)
    momentum_rank_multiplier = (
        rank_multiplier
        if raw_momentum_rank_multiplier is None
        else float(raw_momentum_rank_multiplier)
    )
    metric_rank_multiplier = (
        rank_multiplier
        if raw_metric_rank_multiplier is None
        else float(raw_metric_rank_multiplier)
    )
    raw_prox_reg = getattr(training_args, "psilora_prox_reg", None)
    if raw_prox_reg is None:
        prox_reg = PSILORA_HPARAM_DEFAULTS["psilora_prox_reg"]
    else:
        prox_reg = float(raw_prox_reg)
    raw_update_prox_reg = getattr(training_args, "psilora_update_prox_reg", None)
    raw_momentum_prox_reg = getattr(training_args, "psilora_momentum_prox_reg", None)
    raw_metric_prox_reg = getattr(training_args, "psilora_metric_prox_reg", None)
    update_prox_reg = prox_reg if raw_update_prox_reg is None else float(raw_update_prox_reg)
    momentum_prox_reg = prox_reg if raw_momentum_prox_reg is None else float(raw_momentum_prox_reg)
    metric_prox_reg = prox_reg if raw_metric_prox_reg is None else float(raw_metric_prox_reg)
    return ResolvedPSILoRAHyperparams(
        prox_reg=float(prox_reg),
        update_prox_reg=float(update_prox_reg),
        momentum_prox_reg=float(momentum_prox_reg),
        metric_prox_reg=float(metric_prox_reg),
        min_metric_prox_reg=float(
            getattr(
                training_args,
                "psilora_min_metric_prox_reg",
                PSILORA_HPARAM_DEFAULTS["psilora_min_metric_prox_reg"],
            )
        ),
        min_momentum_prox_reg=float(
            getattr(
                training_args,
                "psilora_min_momentum_prox_reg",
                PSILORA_HPARAM_DEFAULTS["psilora_min_momentum_prox_reg"],
            )
        ),
        min_update_prox_reg=float(
            getattr(
                training_args,
                "psilora_min_update_prox_reg",
                PSILORA_HPARAM_DEFAULTS["psilora_min_update_prox_reg"],
            )
        ),
        lookahead_iters=int(
            getattr(training_args, "psilora_lookahead_iters", PSILORA_HPARAM_DEFAULTS["psilora_lookahead_iters"])
        ),
        damping=float(getattr(training_args, "psilora_damping", PSILORA_HPARAM_DEFAULTS["psilora_damping"])),
        beta1=float(getattr(training_args, "psilora_beta1", PSILORA_HPARAM_DEFAULTS["psilora_beta1"])),
        beta2=float(getattr(training_args, "psilora_beta2", PSILORA_HPARAM_DEFAULTS["psilora_beta2"])),
        kfac_metric=bool(
            getattr(training_args, "psilora_kfac_metric", PSILORA_HPARAM_DEFAULTS["psilora_kfac_metric"])
        ),
        metric_type=_normalize_choice(
            getattr(training_args, "psilora_metric_type", PSILORA_HPARAM_DEFAULTS["psilora_metric_type"]),
            field_name="psilora_metric_type",
            choices=("diagonal", "dense", "lowrank"),
        ),
        lowrank_diag_scale=float(
            getattr(
                training_args,
                "psilora_lowrank_diag_scale",
                PSILORA_HPARAM_DEFAULTS["psilora_lowrank_diag_scale"],
            )
        ),
        lowrank_power_mode=_normalize_choice(
            getattr(
                training_args,
                "psilora_lowrank_power_mode",
                PSILORA_HPARAM_DEFAULTS["psilora_lowrank_power_mode"],
            ),
            field_name="psilora_lowrank_power_mode",
            choices=("whitened", "additive"),
        ),
        metric_power=float(
            getattr(training_args, "psilora_metric_power", PSILORA_HPARAM_DEFAULTS["psilora_metric_power"])
        ),
        rank_multiplier=rank_multiplier,
        momentum_rank_multiplier=momentum_rank_multiplier,
        metric_rank_multiplier=metric_rank_multiplier,
        scale_prox_reg_with_lr=bool(getattr(training_args, "psilora_scale_prox_reg_with_lr", True)),
        scaled_momentum_mode=str(getattr(training_args, "scaled_psilora_momentum_mode", "normal")).strip().lower(),
        precondition_frequency=int(
            getattr(training_args, "psilora_precondition_frequency", PSILORA_HPARAM_DEFAULTS["psilora_precondition_frequency"])
        ),
        start_preconditioning_step=int(
            getattr(training_args, "psilora_start_preconditioning_step", PSILORA_HPARAM_DEFAULTS["psilora_start_preconditioning_step"])
        ),
        metric_comm_mode=str(
            getattr(training_args, "psilora_metric_comm_mode", PSILORA_HPARAM_DEFAULTS["psilora_metric_comm_mode"])
        ).strip().lower(),
        compile_projection=bool(
            getattr(
                training_args,
                "psilora_compile_projection",
                PSILORA_HPARAM_DEFAULTS["psilora_compile_projection"],
            )
        ),
        clip_norm_mode=_normalize_choice(
            getattr(
                training_args,
                "psilora_clip_norm_mode",
                PSILORA_HPARAM_DEFAULTS["psilora_clip_norm_mode"],
            ),
            field_name="psilora_clip_norm_mode",
            choices=("fp32", "bf16_output", "factor_norm", "lora_norm"),
        ),
        lora_pro_eps=float(getattr(training_args, "lora_pro_eps", 1e-8)),
    )


def resolve_svdlora_hyperparams(training_args) -> ResolvedSVDLoRAHyperparams:
    projection_backend = _normalize_choice(
        getattr(
            training_args,
            "svdlora_projection_backend",
            SVDLORA_HPARAM_DEFAULTS["svdlora_projection_backend"],
        ),
        field_name="svdlora_projection_backend",
        choices=("full", "randomized", "lanczos"),
    )
    return ResolvedSVDLoRAHyperparams(
        projection_backend=projection_backend,
        singular_value_power=float(
            getattr(
                training_args,
                "svdlora_singular_value_power",
                SVDLORA_HPARAM_DEFAULTS["svdlora_singular_value_power"],
            )
        ),
        randomized_oversample=int(
            getattr(
                training_args,
                "svdlora_randomized_oversample",
                SVDLORA_HPARAM_DEFAULTS["svdlora_randomized_oversample"],
            )
        ),
        randomized_niter=int(
            getattr(
                training_args,
                "svdlora_randomized_niter",
                SVDLORA_HPARAM_DEFAULTS["svdlora_randomized_niter"],
            )
        ),
        lanczos_maxiter=int(
            getattr(
                training_args,
                "svdlora_lanczos_maxiter",
                SVDLORA_HPARAM_DEFAULTS["svdlora_lanczos_maxiter"],
            )
        ),
        lanczos_tol=float(
            getattr(
                training_args,
                "svdlora_lanczos_tol",
                SVDLORA_HPARAM_DEFAULTS["svdlora_lanczos_tol"],
            )
        ),
        projection_fallback_to_full=bool(
            getattr(
                training_args,
                "svdlora_projection_fallback_to_full",
                SVDLORA_HPARAM_DEFAULTS["svdlora_projection_fallback_to_full"],
            )
        ),
    )


def reject_legacy_adapter_cli_flags(argv: Iterable[str]) -> None:
    seen: set[str] = set()
    found_removed_flags: list[str] = []

    for token in argv:
        if not token.startswith("--"):
            continue
        raw_name = token[2:].split("=", 1)[0]
        if raw_name in REMOVED_ADAPTER_RUNTIME_FLAGS and raw_name not in seen:
            found_removed_flags.append(raw_name)
            seen.add(raw_name)

    if not found_removed_flags:
        return

    messages: list[str] = []
    if found_removed_flags:
        removed_guidance = "\n".join(
            f"  --{flag}: {REMOVED_ADAPTER_RUNTIME_FLAGS[flag]}"
            for flag in found_removed_flags
        )
        messages.append(
            "Removed runtime flags detected.\n"
            f"Detected: {', '.join(f'--{flag}' for flag in found_removed_flags)}\n"
            "Guidance:\n"
            f"{removed_guidance}"
        )
    raise ValueError("\n\n".join(messages))


def _validate_method_optimizer_pair(method: str, optimizer: str) -> None:
    if method == "full" and optimizer not in {"default", "galore"}:
        raise ValueError("`--adapter_method full` requires `--adapter_optimizer default` or `galore`.")
    if method != "full" and optimizer == "galore":
        raise ValueError("`--adapter_optimizer galore` requires `--adapter_method full`.")
    if method == "dora" and optimizer != "default":
        raise ValueError("`--adapter_method dora` requires `--adapter_optimizer default`.")
    if method == "lora" and optimizer == "svdlora_fista":
        raise ValueError("`--adapter_optimizer svdlora_fista` requires `--adapter_method svdlora`.")
    if method == "svdlora" and optimizer in {
        "lora_one",
        "lora_pro",
        "precond_lora",
        "psilora",
        "psilora_async",
        "psilora_proj",
        "psilora_fista",
        "scaled_psilora",
        "scaled_psilora_async",
        "f3_psilora",
    }:
        raise ValueError(
            f"`--adapter_optimizer {optimizer}` requires `--adapter_method lora`."
        )
    if method == "svdlora" and optimizer not in {"default", "svdlora_fista"}:
        raise ValueError(
            f"`--adapter_optimizer {optimizer}` is incompatible with `--adapter_method svdlora`."
        )
    if method == "lora" and optimizer not in {
        "default",
        "lora_one",
        "lora_pro",
        "precond_lora",
        "psilora",
        "psilora_async",
        "psilora_proj",
        "psilora_fista",
        "scaled_psilora",
        "scaled_psilora_async",
        "f3_psilora",
    }:
        raise ValueError(
            f"`--adapter_optimizer {optimizer}` is incompatible with `--adapter_method lora`."
        )


def resolve_adapter_config(training_args) -> ResolvedAdapterConfig:
    method = _normalize_choice(
        getattr(training_args, "adapter_method", "full"),
        field_name="adapter_method",
        choices=ADAPTER_METHOD_CHOICES,
    )
    optimizer = normalize_adapter_optimizer_name(
        getattr(training_args, "adapter_optimizer", "default")
    )
    _validate_method_optimizer_pair(method, optimizer)
    return ResolvedAdapterConfig(method=method, optimizer=optimizer)


def get_adapter_method(training_args):
    adapter_config = resolve_adapter_config(training_args)
    return None if adapter_config.method == "full" else adapter_config.method


def uses_adapter_training(training_args):
    return resolve_adapter_config(training_args).enabled


def is_sgd_optimizer(optim_name) -> bool:
    if optim_name is None:
        return False
    if hasattr(optim_name, "value"):
        optim_name = optim_name.value
    normalized = str(optim_name).strip().lower()
    return normalized == "sgd" or normalized.startswith("sgd_")


def _validate_f3_psilora_fixed_path(training_args, psilora_hparams: ResolvedPSILoRAHyperparams) -> None:
    default_lookahead_iters = PSILORA_HPARAM_DEFAULTS["psilora_lookahead_iters"]
    if psilora_hparams.lookahead_iters not in {0, default_lookahead_iters}:
        raise ValueError(
            "`--adapter_optimizer f3_psilora` hardcodes `psilora_lookahead_iters=0`; "
            "remove `--psilora_lookahead_iters` or set it to 0."
        )
    if psilora_hparams.metric_type != "diagonal":
        raise ValueError("`--adapter_optimizer f3_psilora` hardcodes a diagonal Fisher metric.")
    if psilora_hparams.scaled_momentum_mode != "normal":
        raise ValueError("`--adapter_optimizer f3_psilora` hardcodes normal momentum.")
    if psilora_hparams.precondition_frequency != PSILORA_HPARAM_DEFAULTS["psilora_precondition_frequency"]:
        raise ValueError("`--adapter_optimizer f3_psilora` does not accept `--psilora_precondition_frequency`.")
    if psilora_hparams.start_preconditioning_step != PSILORA_HPARAM_DEFAULTS["psilora_start_preconditioning_step"]:
        raise ValueError("`--adapter_optimizer f3_psilora` does not accept `--psilora_start_preconditioning_step`.")
    if psilora_hparams.metric_comm_mode != PSILORA_HPARAM_DEFAULTS["psilora_metric_comm_mode"]:
        raise ValueError("`--adapter_optimizer f3_psilora` does not accept `--psilora_metric_comm_mode`.")
    if float(getattr(training_args, "psilora_rank_multiplier", 1.0)) != 1.0:
        raise ValueError("`--adapter_optimizer f3_psilora` does not use `--psilora_rank_multiplier`.")
    if getattr(training_args, "psilora_momentum_rank_multiplier", None) is not None:
        raise ValueError("`--adapter_optimizer f3_psilora` does not use `--psilora_momentum_rank_multiplier`.")
    if getattr(training_args, "psilora_metric_rank_multiplier", None) is not None:
        raise ValueError("`--adapter_optimizer f3_psilora` does not use `--psilora_metric_rank_multiplier`.")


def validate_adapter_flags(training_args):
    adapter_config = resolve_adapter_config(training_args)
    psilora_hparams = resolve_psilora_hyperparams(training_args)
    svdlora_hparams = resolve_svdlora_hyperparams(training_args)

    if adapter_config.enabled:
        if training_args.target_modules is None or not any(
            target_module.strip() for target_module in training_args.target_modules.split(",")
        ):
            raise ValueError("Adapter methods require `--target_modules`.")
        if training_args.lora_rank <= 0:
            raise ValueError("`--lora_rank` must be positive when adapter training is enabled.")
        if training_args.lora_alpha <= 0:
            raise ValueError("`--lora_alpha` must be positive when adapter training is enabled.")

    if adapter_config.optimizer == "galore":
        if not training_args.do_train:
            raise ValueError("`--adapter_optimizer galore` requires `--do_train`.")
        if training_args.target_modules is None or not any(
            target_module.strip() for target_module in training_args.target_modules.split(",")
        ):
            raise ValueError("`--adapter_optimizer galore` requires `--target_modules`.")
        if training_args.galore_rank <= 0:
            raise ValueError("`--galore_rank` must be positive.")
        if training_args.galore_update_proj_gap <= 0:
            raise ValueError("`--galore_update_proj_gap` must be positive.")
        if training_args.galore_scale <= 0.0:
            raise ValueError("`--galore_scale` must be positive.")
        if training_args.galore_proj_type not in {"std", "reverse_std", "left", "right", "full"}:
            raise ValueError(
                "`--galore_proj_type` must be one of: std, reverse_std, left, right, full."
            )
        optim_name = training_args.optim.value if hasattr(training_args.optim, "value") else str(training_args.optim)
        if not optim_name.lower().startswith("adamw"):
            raise ValueError("`--adapter_optimizer galore` requires an AdamW `--optim` setting.")

    if adapter_config.uses_lora_one_init:
        if training_args.lora_one_init_batch_size <= 0:
            raise ValueError("`--lora_one_init_batch_size` must be positive.")
        if training_args.lora_one_init_iters <= 0:
            raise ValueError("`--lora_one_init_iters` must be positive.")
        if training_args.lora_one_gamma <= 0:
            raise ValueError("`--lora_one_gamma` must be positive.")
        if not training_args.do_train:
            raise ValueError("`--adapter_optimizer lora_one` requires `--do_train`.")

    if adapter_config.optimizer == "lora_pro":
        if not training_args.do_train:
            raise ValueError("`--adapter_optimizer lora_pro` requires `--do_train`.")
        if training_args.weight_decay != 0.0:
            raise ValueError(
                "`--adapter_optimizer lora_pro` currently requires `--weight_decay 0.0` "
                "on the HF adapter-only path."
            )
        if psilora_hparams.lora_pro_eps <= 0:
            raise ValueError("`--lora_pro_eps` must be > 0.")

    if adapter_config.optimizer in PSILORA_OPTIMIZER_CHOICES:
        if not is_sgd_optimizer(training_args.optim):
            raise ValueError("PSI-LoRA adapter optimizers currently require an SGD optimizer.")
        if training_args.weight_decay != 0.0:
            raise ValueError("PSI-LoRA adapter optimizers currently require `--weight_decay 0.0`.")
        if psilora_hparams.prox_reg < 0:
            raise ValueError("`--psilora_prox_reg` must be >= 0.")
        if psilora_hparams.update_prox_reg < 0:
            raise ValueError("`--psilora_update_prox_reg` must be >= 0 when provided.")
        if psilora_hparams.momentum_prox_reg < 0:
            raise ValueError("`--psilora_momentum_prox_reg` must be >= 0 when provided.")
        if psilora_hparams.metric_prox_reg < 0:
            raise ValueError("`--psilora_metric_prox_reg` must be >= 0 when provided.")
        if psilora_hparams.min_metric_prox_reg < 0:
            raise ValueError("`--psilora_min_metric_prox_reg` must be >= 0.")
        if psilora_hparams.min_momentum_prox_reg < 0:
            raise ValueError("`--psilora_min_momentum_prox_reg` must be >= 0.")
        if psilora_hparams.min_update_prox_reg < 0:
            raise ValueError("`--psilora_min_update_prox_reg` must be >= 0.")
        if psilora_hparams.lookahead_iters < 0:
            raise ValueError("`--psilora_lookahead_iters` must be >= 0.")
        if training_args.learning_rate_for_non_lora <= 0:
            raise ValueError("`--learning_rate_for_non_lora` must be positive.")
        if psilora_hparams.rank_multiplier <= 0:
            raise ValueError("`--psilora_rank_multiplier` must be > 0.")
        if psilora_hparams.momentum_rank_multiplier <= 0:
            raise ValueError("`--psilora_momentum_rank_multiplier` must be > 0 when provided.")
        if psilora_hparams.metric_rank_multiplier <= 0:
            raise ValueError("`--psilora_metric_rank_multiplier` must be > 0 when provided.")
        if psilora_hparams.scaled_momentum_mode not in {"normal", "fista", "naive"}:
            raise ValueError("`--scaled_psilora_momentum_mode` must be one of: normal, fista, naive.")
        if psilora_hparams.precondition_frequency < 1:
            raise ValueError("`--psilora_precondition_frequency` must be >= 1.")
        if psilora_hparams.start_preconditioning_step < -1:
            raise ValueError("`--psilora_start_preconditioning_step` must be >= -1.")
        if psilora_hparams.metric_comm_mode not in {"auto", "all_reduce", "reduce_scatter"}:
            raise ValueError("`--psilora_metric_comm_mode` must be one of: auto, all_reduce, reduce_scatter.")

    if adapter_config.optimizer == "f3_psilora":
        _validate_f3_psilora_fixed_path(training_args, psilora_hparams)
        if psilora_hparams.metric_power != PSILORA_HPARAM_DEFAULTS["psilora_metric_power"]:
            raise ValueError("`--adapter_optimizer f3_psilora` hardcodes the square-root Fisher path.")

    if adapter_config.optimizer in {"scaled_psilora", "scaled_psilora_async"} and not (
        0.0 <= psilora_hparams.metric_power <= 1.0
    ):
        raise ValueError("`--psilora_metric_power` must be between 0 and 1 for scaled PSI-LoRA.")
    if adapter_config.optimizer in {"scaled_psilora", "scaled_psilora_async"}:
        if psilora_hparams.metric_type not in {"diagonal", "dense", "lowrank"}:
            raise ValueError("`--psilora_metric_type` must be one of: diagonal, dense, lowrank.")
        if psilora_hparams.lowrank_diag_scale < 0.0:
            raise ValueError("`--psilora_lowrank_diag_scale` must be >= 0.")
        if psilora_hparams.lowrank_power_mode not in {"whitened", "additive"}:
            raise ValueError("`--psilora_lowrank_power_mode` must be one of: whitened, additive.")
        if psilora_hparams.metric_type == "lowrank" and not psilora_hparams.kfac_metric:
            raise ValueError("`--psilora_metric_type lowrank` requires `--psilora_kfac_metric true`.")
        if (
            psilora_hparams.metric_type == "lowrank"
            and psilora_hparams.damping <= 0.0
            and psilora_hparams.metric_power > 0.0
        ):
            raise ValueError("`--psilora_metric_type lowrank` requires positive `--psilora_damping`.")
    if adapter_config.optimizer == "scaled_psilora_async":
        if psilora_hparams.metric_type != "diagonal":
            raise ValueError(
                "`--adapter_optimizer scaled_psilora_async` currently requires `--psilora_metric_type diagonal`."
            )
        if not psilora_hparams.kfac_metric:
            raise ValueError(
                "`--adapter_optimizer scaled_psilora_async` currently requires `--psilora_kfac_metric true`."
            )
        if psilora_hparams.scaled_momentum_mode != "normal":
            raise ValueError(
                "`--adapter_optimizer scaled_psilora_async` currently requires "
                "`--scaled_psilora_momentum_mode normal`."
            )

    if psilora_hparams.compile_projection:
        if adapter_config.optimizer != "scaled_psilora":
            raise ValueError("`--psilora_compile_projection` requires `--adapter_optimizer scaled_psilora`.")
        if psilora_hparams.metric_type != "diagonal":
            raise ValueError("`--psilora_compile_projection` requires `--psilora_metric_type diagonal`.")
        if psilora_hparams.beta1 != 0.0:
            raise ValueError("`--psilora_compile_projection` requires `--psilora_beta1 0`.")
        if psilora_hparams.scaled_momentum_mode != "normal":
            raise ValueError("`--psilora_compile_projection` requires `--scaled_psilora_momentum_mode normal`.")
        if psilora_hparams.lookahead_iters not in {0, 1}:
            raise ValueError("`--psilora_compile_projection` requires zero or one lookahead iteration.")

    if (
        psilora_hparams.clip_norm_mode != "fp32"
        and adapter_config.optimizer not in {"psilora", "scaled_psilora"}
    ):
        raise ValueError(
            f"`--psilora_clip_norm_mode {psilora_hparams.clip_norm_mode}` currently requires "
            "`--adapter_optimizer psilora` or `scaled_psilora`."
        )
    if (
        bool(getattr(training_args, "psilora_no_lora_autograd_grads", False))
        and adapter_config.optimizer != "scaled_psilora"
    ):
        raise ValueError(
            "`--psilora_no_lora_autograd_grads true` requires "
            "`--adapter_optimizer scaled_psilora`."
        )

    if adapter_config.method == "svdlora":
        if not (0.0 <= svdlora_hparams.singular_value_power <= 1.0):
            raise ValueError("`--svdlora_singular_value_power` must be between 0 and 1.")
        if svdlora_hparams.randomized_oversample < 0:
            raise ValueError("`--svdlora_randomized_oversample` must be >= 0.")
        if svdlora_hparams.randomized_niter < 0:
            raise ValueError("`--svdlora_randomized_niter` must be >= 0.")
        if svdlora_hparams.lanczos_maxiter <= 0:
            raise ValueError("`--svdlora_lanczos_maxiter` must be > 0.")
        if svdlora_hparams.lanczos_tol <= 0.0:
            raise ValueError("`--svdlora_lanczos_tol` must be > 0.")

    if training_args.profile_warmup_steps < 0:
        raise ValueError("`--profile_warmup_steps` must be >= 0.")
    if training_args.profile_trace_steps < 0:
        raise ValueError("`--profile_trace_steps` must be >= 0.")


@dataclass
class PSILoRATrainingArguments(TrainingArguments):
    overwrite_output_dir: bool = field(
        default=False,
        metadata={
            "help": (
                "Whether to overwrite the content of the output directory. "
                "Compatibility flag kept for scripts that still pass `--overwrite_output_dir`."
            )
        },
    )
    lora_rank: int = field(
        default=8,
        metadata={"help": "LoRA rank r"}
    )
    lora_alpha: float = field(
        default=16,
        metadata={"help": "LoRA alpha parameter"}
    )
    lora_dropout: float = field(
        default=0.1, metadata={"help": "dropout rate for LoRA modules"}
    )
    galore_rank: int = field(
        default=128, metadata={"help": "GaLore gradient projection rank"}
    )
    galore_update_proj_gap: int = field(
        default=200, metadata={"help": "optimizer steps between GaLore projection refreshes"}
    )
    galore_scale: float = field(
        default=0.25, metadata={"help": "GaLore projected-gradient scale"}
    )
    galore_proj_type: str = field(
        default="std",
        metadata={
            "help": "GaLore projection type: `std`, `reverse_std`, `left`, `right`, or `full`.",
            "choices": ("std", "reverse_std", "left", "right", "full"),
        },
    )
    target_modules: Optional[str] = field(
        default=None, metadata={"help": "which modules to add LoRA layer to"}
    )
    adapter_method: str = field(
        default="full",
        metadata={
            "help": "Adapter method to train: `full`, `lora`, `dora`, or `svdlora`.",
            "choices": ADAPTER_METHOD_CHOICES,
        },
    )
    adapter_optimizer: str = field(
        default="default",
        metadata={
            "help": (
                "Adapter optimizer variant: `default`, `galore`, `lora_one`, `lora_pro`, `precond_lora`, "
                "`psilora`, `psilora_async`, `psilora_proj`, `psilora_fista`, "
                "`scaled_psilora`, `scaled_psilora_async`, `f3_psilora`, or `svdlora_fista`."
            ),
            "choices": ADAPTER_OPTIMIZER_CHOICES,
        },
    )
    svdlora_projection_backend: str = field(
        default=SVDLORA_HPARAM_DEFAULTS["svdlora_projection_backend"],
        metadata={
            "help": "SVDLoRA projection backend: `full`, `randomized`, or `lanczos`.",
            "choices": ("full", "randomized", "lanczos"),
        },
    )
    svdlora_singular_value_power: float = field(
        default=SVDLORA_HPARAM_DEFAULTS["svdlora_singular_value_power"],
        metadata={"help": "Split power for SVDLoRA factorization: B uses S^pow, A uses S^(1-pow)."},
    )
    svdlora_randomized_oversample: int = field(
        default=SVDLORA_HPARAM_DEFAULTS["svdlora_randomized_oversample"],
        metadata={"help": "Oversampling parameter used by randomized SVD projection."},
    )
    svdlora_randomized_niter: int = field(
        default=SVDLORA_HPARAM_DEFAULTS["svdlora_randomized_niter"],
        metadata={"help": "Power-iteration count used by randomized SVD projection."},
    )
    svdlora_lanczos_maxiter: int = field(
        default=SVDLORA_HPARAM_DEFAULTS["svdlora_lanczos_maxiter"],
        metadata={"help": "Maximum LOBPCG iterations for Lanczos-style SVD projection."},
    )
    svdlora_lanczos_tol: float = field(
        default=SVDLORA_HPARAM_DEFAULTS["svdlora_lanczos_tol"],
        metadata={"help": "Convergence tolerance for Lanczos-style SVD projection."},
    )
    svdlora_projection_fallback_to_full: bool = field(
        default=SVDLORA_HPARAM_DEFAULTS["svdlora_projection_fallback_to_full"],
        metadata={"help": "Fallback to exact full SVD when randomized/Lanczos projection fails."},
    )
    psilora_prox_reg: Optional[float] = field(
        default=None,
        metadata={"help": "Shared PSI-LoRA proximal regularization fallback (defaults to 1e-5 when omitted)."},
    )
    psilora_update_prox_reg: Optional[float] = field(
        default=PSILORA_HPARAM_DEFAULTS["psilora_update_prox_reg"],
        metadata={"help": "PSI-LoRA update projection proximal regularization. Defaults to `--psilora_prox_reg`."},
    )
    psilora_momentum_prox_reg: Optional[float] = field(
        default=PSILORA_HPARAM_DEFAULTS["psilora_momentum_prox_reg"],
        metadata={"help": "PSI-LoRA momentum projection proximal regularization. Defaults to `--psilora_prox_reg`."},
    )
    psilora_metric_prox_reg: Optional[float] = field(
        default=PSILORA_HPARAM_DEFAULTS["psilora_metric_prox_reg"],
        metadata={"help": "Scaled PSI-LoRA metric-factor proximal regularization. Defaults to `--psilora_prox_reg`."},
    )
    psilora_min_metric_prox_reg: float = field(
        default=PSILORA_HPARAM_DEFAULTS["psilora_min_metric_prox_reg"],
        metadata={"help": "Minimum proximal regularization used for scaled PSI-LoRA metric factor solves."},
    )
    psilora_min_momentum_prox_reg: float = field(
        default=PSILORA_HPARAM_DEFAULTS["psilora_min_momentum_prox_reg"],
        metadata={"help": "Minimum proximal regularization used for PSI-LoRA momentum projection solves."},
    )
    psilora_min_update_prox_reg: float = field(
        default=PSILORA_HPARAM_DEFAULTS["psilora_min_update_prox_reg"],
        metadata={"help": "Minimum proximal regularization used for scaled PSI-LoRA update projection solves."},
    )
    psilora_lookahead_iters: int = field(
        default=1, metadata={"help": "PSI-LoRA lookahead_iters (>= 0)"}
    )
    psilora_damping: float = field(
        default=PSILORA_HPARAM_DEFAULTS["psilora_damping"],
        metadata={"help": "PSI-LoRA damping factor for scaled PSI-LoRA"},
    )
    psilora_beta1: float = field(
        default=0.9, metadata={"help": "PSI-LoRA beta1 for scaled PSI-LoRA"}
    )
    psilora_beta2: float = field(
        default=0.999, metadata={"help": "PSI-LoRA beta2 for scaled PSI-LoRA"}
    )
    psilora_kfac_metric: bool = field(
        default=False, metadata={"help": "Whether to use KFAC metric for scaled PSI-LoRA"}
    )
    psilora_metric_type: str = field(
        default=PSILORA_HPARAM_DEFAULTS["psilora_metric_type"],
        metadata={
            "help": "Scaled PSI-LoRA metric representation: `diagonal`, `dense`, or `lowrank`.",
            "choices": ("diagonal", "dense", "lowrank"),
        },
    )
    psilora_lowrank_diag_scale: float = field(
        default=PSILORA_HPARAM_DEFAULTS["psilora_lowrank_diag_scale"],
        metadata={
            "help": (
                "Multiplier on the exact diagonal EMA floor for scaled PSI-LoRA low-rank metrics. "
                "Use 1.0 for the stable diagonal floor, or 0.0 for a damping-only ablation."
            )
        },
    )
    psilora_lowrank_power_mode: str = field(
        default=PSILORA_HPARAM_DEFAULTS["psilora_lowrank_power_mode"],
        metadata={
            "help": (
                "Low-rank metric fractional-power approximation: `whitened` uses the diagonal-whitened "
                "correction, while `additive` uses D^p + (C.T @ C)^p without whitening."
            ),
            "choices": ("whitened", "additive"),
        },
    )
    psilora_metric_power: float = field(
        default=0.5, metadata={"help": "Fractional power for scaled PSI-LoRA metric (0 to 1)"}
    )
    psilora_rank_multiplier: float = field(
        default=1.0,
        metadata={"help": "Shared multiplier used to derive low-rank momentum/metric buffers when dedicated multipliers are not set."},
    )
    psilora_momentum_rank_multiplier: Optional[float] = field(
        default=None,
        metadata={"help": "Dedicated multiplier for PSI-LoRA momentum low-rank buffer size."},
    )
    psilora_metric_rank_multiplier: Optional[float] = field(
        default=None,
        metadata={"help": "Dedicated multiplier for scaled PSI-LoRA low-rank metric size."},
    )
    psilora_scale_prox_reg_with_lr: bool = field(
        default=True,
        metadata={"help": "Scale PSI-LoRA proximal regularization by current learning rate when enabled."},
    )
    psilora_async_no_lora_autograd_grads: bool = field(
        default=True,
        metadata={
            "help": (
                "Enable async PSI-LoRA custom-module no-parameter-grad path. "
                "When enabled, async optimizers require custom LoRA modules with no-grad bridge support."
            )
        },
    )
    psilora_no_lora_autograd_grads: bool = field(
        default=False,
        metadata={
            "help": (
                "Disable LoRA parameter-gradient materialization for synchronous scaled PSI-LoRA. "
                "Requires bridge-capable custom LoRA modules."
            )
        },
    )
    scaled_psilora_momentum_mode: str = field(
        default="normal",
        metadata={
            "help": "Scaled PSI-LoRA momentum mode: `normal`, `fista`, or `naive`.",
            "choices": ("normal", "fista", "naive"),
        },
    )
    psilora_precondition_frequency: int = field(
        default=PSILORA_HPARAM_DEFAULTS["psilora_precondition_frequency"],
        metadata={"help": "Refresh cadence for expensive PSI-LoRA preconditioner computations."},
    )
    psilora_start_preconditioning_step: int = field(
        default=PSILORA_HPARAM_DEFAULTS["psilora_start_preconditioning_step"],
        metadata={"help": "Step index to start applying PSI-LoRA preconditioning (-1 uses precondition frequency)."},
    )
    psilora_metric_comm_mode: str = field(
        default=PSILORA_HPARAM_DEFAULTS["psilora_metric_comm_mode"],
        metadata={
            "help": "Distributed reduction mode for PSI-LoRA metric updates: `auto`, `all_reduce`, or `reduce_scatter`.",
            "choices": ("auto", "all_reduce", "reduce_scatter"),
        },
    )
    psilora_compile_projection: bool = field(
        default=PSILORA_HPARAM_DEFAULTS["psilora_compile_projection"],
        metadata={
            "help": (
                "Compile the single-process CUDA diagonal F-PSILoRA projection. "
                "The first eligible step incurs compilation overhead."
            )
        },
    )
    psilora_clip_norm_mode: str = field(
        default=PSILORA_HPARAM_DEFAULTS["psilora_clip_norm_mode"],
        metadata={
            "help": (
                "Clipping norm backend for synchronous PSI-LoRA: `fp32` is the dense FP32 reference; "
                "`bf16_output` uses BF16 tensor-core products; `factor_norm` uses the O(B(d_in+d_out)) "
                "Frobenius upper bound ||S||_F^2 ||X||_F^2; `lora_norm` uses the rank-r LoRA gradient norm."
            ),
            "choices": ("fp32", "bf16_output", "factor_norm", "lora_norm"),
        },
    )
    lora_pro_eps: float = field(
        default=1e-8,
        metadata={"help": "LoRA-Pro regularization epsilon used in stabilized solves."},
    )
    learning_rate_for_non_lora: float = field(
        default=5e-5, metadata={"help": "Learning rate for non-LoRA parameters (used with scaled PSI-LoRA)"}
    )
    profile_runtime: bool = field(
        default=False,
        metadata={"help": "Enable runtime profiling and emit profile artifacts."},
    )
    profile_output_file: Optional[str] = field(
        default=None,
        metadata={"help": "Path to output JSON profile file. Defaults to <output_dir>/profile.json when enabled."},
    )
    profile_csv_output_file: Optional[str] = field(
        default=None,
        metadata={"help": "Path to output CSV profile file. Defaults to <output_dir>/profile.csv when enabled."},
    )
    profile_warmup_steps: int = field(
        default=0,
        metadata={"help": "Number of initial training steps excluded from profile timing summary."},
    )
    profile_trace_steps: int = field(
        default=0,
        metadata={"help": "Number of active steps for optional Chrome trace emission (0 disables trace)."},
    )
    profile_trace_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Directory used for optional Chrome trace artifacts."},
    )
    momentum: float = field(
        default=0.9, metadata={"help": "SGD's momentum"}
    )
    lora_one_init_batch_size: int = field(
        default=1, metadata={"help": "micro-batch size used for LoRA-One gradient estimation"}
    )
    lora_one_init_iters: int = field(
        default=8, metadata={"help": "number of batches used for LoRA-One gradient estimation"}
    )
    lora_one_gamma: float = field(
        default=128.0, metadata={"help": "LoRA-One gamma scaling used in spectral initialization"}
    )


@dataclass
class PSILoRASeq2SeqTrainingArguments(Seq2SeqTrainingArguments, PSILoRATrainingArguments):
    pass
