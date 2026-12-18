from transformers import HfArgumentParser
import pytest

from src.psilora_training_args import (
    PSILoRASeq2SeqTrainingArguments,
    PSILoRATrainingArguments,
    reject_legacy_adapter_cli_flags,
    resolve_psilora_hyperparams,
    resolve_svdlora_hyperparams,
)


def test_psilora_training_args_accept_overwrite_output_dir_flag() -> None:
    parser = HfArgumentParser((PSILoRATrainingArguments,))
    (args,) = parser.parse_args_into_dataclasses(
        args=["--output_dir", "/tmp/psilora-test", "--overwrite_output_dir"]
    )

    assert args.overwrite_output_dir is True


def test_psilora_seq2seq_training_args_accept_overwrite_output_dir_flag() -> None:
    parser = HfArgumentParser((PSILoRASeq2SeqTrainingArguments,))
    (args,) = parser.parse_args_into_dataclasses(
        args=["--output_dir", "/tmp/psilora-test", "--overwrite_output_dir"]
    )

    assert args.overwrite_output_dir is True


def test_psilora_training_args_accept_new_runtime_knobs() -> None:
    parser = HfArgumentParser((PSILoRATrainingArguments,))
    (args,) = parser.parse_args_into_dataclasses(
        args=[
            "--output_dir",
            "/tmp/psilora-test",
            "--psilora_prox_reg",
            "2.5e-2",
            "--psilora_update_prox_reg",
            "3.5e-2",
            "--psilora_momentum_prox_reg",
            "4.5e-2",
            "--psilora_metric_prox_reg",
            "5.5e-2",
            "--psilora_min_momentum_prox_reg",
            "6.5e-2",
            "--psilora_rank_multiplier",
            "2.5",
            "--psilora_momentum_rank_multiplier",
            "3.5",
            "--psilora_metric_rank_multiplier",
            "4.5",
            "--psilora_metric_type",
            "lowrank",
            "--psilora_lowrank_diag_scale",
            "0.25",
            "--psilora_lowrank_power_mode",
            "additive",
            "--scaled_psilora_momentum_mode",
            "fista",
            "--psilora_scale_prox_reg_with_lr",
            "false",
            "--lora_pro_eps",
            "1e-7",
        ]
    )

    assert args.psilora_prox_reg == 2.5e-2
    assert args.psilora_update_prox_reg == 3.5e-2
    assert args.psilora_momentum_prox_reg == 4.5e-2
    assert args.psilora_metric_prox_reg == 5.5e-2
    assert args.psilora_min_momentum_prox_reg == 6.5e-2
    assert args.psilora_rank_multiplier == 2.5
    assert args.psilora_momentum_rank_multiplier == 3.5
    assert args.psilora_metric_rank_multiplier == 4.5
    assert args.psilora_metric_type == "lowrank"
    assert args.psilora_lowrank_diag_scale == 0.25
    assert args.psilora_lowrank_power_mode == "additive"
    assert args.scaled_psilora_momentum_mode == "fista"
    assert args.psilora_scale_prox_reg_with_lr is False
    assert args.lora_pro_eps == 1e-7


def test_psilora_training_args_async_no_grad_flag_defaults_to_true() -> None:
    parser = HfArgumentParser((PSILoRATrainingArguments,))
    (args,) = parser.parse_args_into_dataclasses(
        args=[
            "--output_dir",
            "/tmp/psilora-test",
        ]
    )
    assert args.psilora_async_no_lora_autograd_grads is True


def test_resolve_psilora_hyperparams_reads_canonical_prox_reg() -> None:
    parser = HfArgumentParser((PSILoRATrainingArguments,))
    (args,) = parser.parse_args_into_dataclasses(
        args=[
            "--output_dir",
            "/tmp/psilora-test",
            "--psilora_prox_reg",
            "4.0",
        ]
    )
    resolved = resolve_psilora_hyperparams(args)
    assert resolved.prox_reg == 4.0
    assert resolved.update_prox_reg == 4.0
    assert resolved.momentum_prox_reg == 4.0
    assert resolved.metric_prox_reg == 4.0
    assert resolved.min_momentum_prox_reg == 0.0


def test_resolve_psilora_hyperparams_uses_dedicated_prox_reg_overrides() -> None:
    parser = HfArgumentParser((PSILoRATrainingArguments,))
    (args,) = parser.parse_args_into_dataclasses(
        args=[
            "--output_dir",
            "/tmp/psilora-test",
            "--psilora_prox_reg",
            "4.0",
            "--psilora_update_prox_reg",
            "0.0",
            "--psilora_momentum_prox_reg",
            "5.0",
            "--psilora_metric_prox_reg",
            "6.0",
            "--psilora_min_momentum_prox_reg",
            "7.0",
        ]
    )
    resolved = resolve_psilora_hyperparams(args)
    assert resolved.prox_reg == 4.0
    assert resolved.update_prox_reg == 0.0
    assert resolved.momentum_prox_reg == 5.0
    assert resolved.metric_prox_reg == 6.0
    assert resolved.min_momentum_prox_reg == 7.0


def test_resolve_psilora_hyperparams_prefers_dedicated_rank_multiplier_overrides() -> None:
    parser = HfArgumentParser((PSILoRATrainingArguments,))
    (args,) = parser.parse_args_into_dataclasses(
        args=[
            "--output_dir",
            "/tmp/psilora-test",
            "--psilora_rank_multiplier",
            "2.0",
            "--psilora_momentum_rank_multiplier",
            "6.0",
            "--psilora_metric_rank_multiplier",
            "7.0",
            "--psilora_metric_type",
            "dense",
            "--psilora_lowrank_diag_scale",
            "0.5",
        ]
    )
    resolved = resolve_psilora_hyperparams(args)
    assert resolved.rank_multiplier == 2.0
    assert resolved.momentum_rank_multiplier == 6.0
    assert resolved.metric_rank_multiplier == 7.0
    assert resolved.metric_type == "dense"
    assert resolved.lowrank_diag_scale == 0.5
    assert resolved.lowrank_power_mode == "additive"


def test_psilora_training_args_reject_removed_prox_alias() -> None:
    parser = HfArgumentParser((PSILoRATrainingArguments,))
    removed_alias_flag = "--psilora_" + "lm" + "bd"
    with pytest.raises(ValueError, match="not used by the HfArgumentParser"):
        parser.parse_args_into_dataclasses(
            args=[
                "--output_dir",
                "/tmp/psilora-test",
                removed_alias_flag,
                "0.03",
            ]
        )


def test_psilora_training_args_reject_removed_rank_mult_alias() -> None:
    with pytest.raises(ValueError, match="psilora_rank_mult"):
        reject_legacy_adapter_cli_flags(["--psilora_rank_mult=3.0"])


def test_psilora_training_args_reject_removed_lowrank_metric_update_flag() -> None:
    with pytest.raises(ValueError, match="psilora_lowrank_metric_update"):
        reject_legacy_adapter_cli_flags(["--psilora_lowrank_metric_update=unused"])


def test_psilora_training_args_accept_svdlora_projection_runtime_knobs() -> None:
    parser = HfArgumentParser((PSILoRATrainingArguments,))
    (args,) = parser.parse_args_into_dataclasses(
        args=[
            "--output_dir",
            "/tmp/psilora-test",
            "--svdlora_projection_backend",
            "lanczos",
            "--svdlora_singular_value_power",
            "0.25",
            "--svdlora_randomized_oversample",
            "6",
            "--svdlora_randomized_niter",
            "3",
            "--svdlora_lanczos_maxiter",
            "30",
            "--svdlora_lanczos_tol",
            "1e-6",
            "--svdlora_projection_fallback_to_full",
            "false",
        ]
    )

    assert args.svdlora_projection_backend == "lanczos"
    assert args.svdlora_singular_value_power == 0.25
    assert args.svdlora_randomized_oversample == 6
    assert args.svdlora_randomized_niter == 3
    assert args.svdlora_lanczos_maxiter == 30
    assert args.svdlora_lanczos_tol == 1e-6
    assert args.svdlora_projection_fallback_to_full is False


def test_resolve_svdlora_hyperparams_uses_runtime_knobs() -> None:
    parser = HfArgumentParser((PSILoRATrainingArguments,))
    (args,) = parser.parse_args_into_dataclasses(
        args=[
            "--output_dir",
            "/tmp/psilora-test",
            "--svdlora_projection_backend",
            "randomized",
            "--svdlora_singular_value_power",
            "0.7",
            "--svdlora_randomized_oversample",
            "9",
            "--svdlora_randomized_niter",
            "4",
            "--svdlora_lanczos_maxiter",
            "25",
            "--svdlora_lanczos_tol",
            "1e-4",
            "--svdlora_projection_fallback_to_full",
            "true",
        ]
    )

    resolved = resolve_svdlora_hyperparams(args)
    assert resolved.projection_backend == "randomized"
    assert resolved.singular_value_power == 0.7
    assert resolved.randomized_oversample == 9
    assert resolved.randomized_niter == 4
    assert resolved.lanczos_maxiter == 25
    assert resolved.lanczos_tol == 1e-4
    assert resolved.projection_fallback_to_full is True
