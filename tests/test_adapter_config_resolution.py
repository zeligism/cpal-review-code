from types import SimpleNamespace

import pytest

pytest.importorskip("transformers")

from psilora_training_args import (
    reject_legacy_adapter_cli_flags,
    resolve_adapter_config,
    resolve_psilora_hyperparams,
    validate_adapter_flags,
)


def _make_training_args(**overrides):
    defaults = dict(
        optim="sgd",
        weight_decay=0.0,
        do_train=True,
        adapter_method="full",
        adapter_optimizer="default",
        svdlora_projection_backend="full",
        svdlora_singular_value_power=0.5,
        svdlora_randomized_oversample=8,
        svdlora_randomized_niter=2,
        svdlora_lanczos_maxiter=20,
        svdlora_lanczos_tol=1e-5,
        svdlora_projection_fallback_to_full=True,
        target_modules="q_proj,v_proj",
        lora_rank=8,
        lora_alpha=16.0,
        galore_rank=8,
        galore_update_proj_gap=200,
        galore_scale=0.25,
        galore_proj_type="std",
        psilora_prox_reg=1e-5,
        psilora_update_prox_reg=None,
        psilora_momentum_prox_reg=None,
        psilora_metric_prox_reg=None,
        psilora_min_metric_prox_reg=1e-8,
        psilora_min_momentum_prox_reg=0.0,
        psilora_min_update_prox_reg=1e-5,
        psilora_lookahead_iters=1,
        psilora_rank_multiplier=1.0,
        psilora_momentum_rank_multiplier=None,
        psilora_metric_rank_multiplier=None,
        psilora_scale_prox_reg_with_lr=True,
        scaled_psilora_momentum_mode="normal",
        lora_pro_eps=1e-8,
        learning_rate_for_non_lora=1e-4,
        psilora_metric_power=0.5,
        profile_warmup_steps=0,
        profile_trace_steps=0,
        lora_one_init_batch_size=1,
        lora_one_init_iters=8,
        lora_one_gamma=128.0,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


@pytest.mark.parametrize(
    ("overrides", "expected_method", "expected_family"),
    [
        ({"adapter_method": "lora"}, "lora", "lora"),
        ({"adapter_method": "lora", "adapter_optimizer": "lora_one"}, "lora", "lora"),
        ({"adapter_method": "dora"}, "dora", "dora"),
        ({"adapter_method": "svdlora"}, "svdlora", "svdlora"),
        ({"adapter_method": "svdlora", "adapter_optimizer": "svdlora_fista"}, "svdlora", "svdlora"),
        ({"adapter_method": "lora", "adapter_optimizer": "psilora"}, "lora", "psilora"),
        ({"adapter_method": "lora", "adapter_optimizer": "psilora_async"}, "lora", "psilora"),
        ({"adapter_method": "lora", "adapter_optimizer": "scaled_psilora"}, "lora", "psilora"),
        ({"adapter_method": "lora", "adapter_optimizer": "scaled_psilora_async"}, "lora", "psilora"),
        ({"adapter_method": "lora", "adapter_optimizer": "f3_psilora"}, "lora", "psilora"),
    ],
)
def test_resolve_adapter_config_maps_method_and_family(
    overrides: dict, expected_method: str, expected_family: str
) -> None:
    args = _make_training_args(**overrides)

    adapter_config = resolve_adapter_config(args)

    assert adapter_config.method == expected_method
    assert adapter_config.family == expected_family
    assert adapter_config.enabled is True


def test_resolve_adapter_config_maps_galore_to_full_parameter_training() -> None:
    adapter_config = resolve_adapter_config(
        _make_training_args(adapter_method="full", adapter_optimizer="galore")
    )

    assert adapter_config.method == "full"
    assert adapter_config.family is None
    assert adapter_config.optimizer_mode == "galore"
    assert adapter_config.enabled is False


def test_resolve_adapter_config_rejects_full_with_non_default_optimizer() -> None:
    args = _make_training_args(adapter_method="full", adapter_optimizer="psilora")

    with pytest.raises(
        ValueError,
        match="requires `--adapter_optimizer default`",
    ):
        resolve_adapter_config(args)


def test_validate_adapter_flags_rejects_invalid_galore_configuration() -> None:
    with pytest.raises(ValueError, match="galore_rank"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="full",
                adapter_optimizer="galore",
                optim="adamw_torch",
                galore_rank=0,
            )
        )

    with pytest.raises(ValueError, match="requires an AdamW"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="full",
                adapter_optimizer="galore",
                optim="sgd",
            )
        )


def test_resolve_adapter_config_rejects_incompatible_method_optimizer_pair() -> None:
    args = _make_training_args(adapter_method="lora", adapter_optimizer="svdlora_fista")

    with pytest.raises(ValueError, match="requires `--adapter_method svdlora`"):
        resolve_adapter_config(args)


def test_resolve_adapter_config_rejects_custom_optimizer_for_dora() -> None:
    args = _make_training_args(adapter_method="dora", adapter_optimizer="lora_pro")

    with pytest.raises(ValueError, match="requires `--adapter_optimizer default`"):
        resolve_adapter_config(args)


def test_validate_adapter_flags_rejects_lora_only_optimizer_for_svdlora_method() -> None:
    args = _make_training_args(adapter_method="svdlora", adapter_optimizer="psilora_proj")

    with pytest.raises(ValueError, match="requires `--adapter_method lora`"):
        validate_adapter_flags(args)


def test_validate_adapter_flags_rejects_svdlora_only_optimizer_for_lora_method() -> None:
    args = _make_training_args(adapter_method="lora", adapter_optimizer="svdlora_fista")

    with pytest.raises(ValueError, match="requires `--adapter_method svdlora`"):
        validate_adapter_flags(args)


def test_validate_adapter_flags_requires_target_modules_for_adapter() -> None:
    args = _make_training_args(adapter_method="lora", target_modules="  ")

    with pytest.raises(ValueError, match="Adapter methods require `--target_modules`"):
        validate_adapter_flags(args)


def test_reject_legacy_adapter_cli_flags_allows_new_interface() -> None:
    reject_legacy_adapter_cli_flags(
        ["--adapter_method", "lora", "--adapter_optimizer", "scaled_psilora"]
    )


def test_resolve_psilora_hyperparams_uses_canonical_fields_only() -> None:
    args = _make_training_args(
        psilora_prox_reg=3e-2,
        psilora_update_prox_reg=4e-2,
        psilora_momentum_prox_reg=5e-2,
        psilora_metric_prox_reg=6e-2,
        psilora_min_momentum_prox_reg=7e-2,
        psilora_lookahead_iters=4,
        psilora_metric_power=0.25,
    )
    resolved = resolve_psilora_hyperparams(args)
    assert resolved.prox_reg == pytest.approx(3e-2)
    assert resolved.update_prox_reg == pytest.approx(4e-2)
    assert resolved.momentum_prox_reg == pytest.approx(5e-2)
    assert resolved.metric_prox_reg == pytest.approx(6e-2)
    assert resolved.min_momentum_prox_reg == pytest.approx(7e-2)
    assert resolved.lookahead_iters == 4
    assert resolved.metric_power == pytest.approx(0.25)


def test_resolve_psilora_hyperparams_falls_back_to_shared_prox_reg() -> None:
    args = _make_training_args(psilora_prox_reg=3e-2)
    resolved = resolve_psilora_hyperparams(args)
    assert resolved.update_prox_reg == pytest.approx(3e-2)
    assert resolved.momentum_prox_reg == pytest.approx(3e-2)
    assert resolved.metric_prox_reg == pytest.approx(3e-2)
    assert resolved.min_momentum_prox_reg == pytest.approx(0.0)


def test_resolve_psilora_hyperparams_maps_rank_and_new_runtime_knobs() -> None:
    args = _make_training_args(
        psilora_rank_multiplier=2.0,
        psilora_scale_prox_reg_with_lr=False,
        scaled_psilora_momentum_mode="FISTA",
        lora_pro_eps=1e-6,
    )
    resolved = resolve_psilora_hyperparams(args)
    assert resolved.rank_multiplier == pytest.approx(2.0)
    assert resolved.momentum_rank_multiplier == pytest.approx(2.0)
    assert resolved.metric_rank_multiplier == pytest.approx(2.0)
    assert resolved.scale_prox_reg_with_lr is False
    assert resolved.scaled_momentum_mode == "fista"
    assert resolved.lora_pro_eps == pytest.approx(1e-6)


def test_resolve_psilora_hyperparams_allows_dedicated_rank_multiplier_overrides() -> None:
    args = _make_training_args(
        psilora_rank_multiplier=2.0,
        psilora_momentum_rank_multiplier=6.0,
        psilora_metric_rank_multiplier=7.0,
    )
    resolved = resolve_psilora_hyperparams(args)
    assert resolved.rank_multiplier == pytest.approx(2.0)
    assert resolved.momentum_rank_multiplier == pytest.approx(6.0)
    assert resolved.metric_rank_multiplier == pytest.approx(7.0)


def test_validate_adapter_flags_rejects_invalid_runtime_knobs() -> None:
    with pytest.raises(ValueError, match="psilora_rank_multiplier"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="lora",
                adapter_optimizer="psilora",
                psilora_rank_multiplier=0.0,
            )
        )

    with pytest.raises(ValueError, match="scaled_psilora_momentum_mode"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="lora",
                adapter_optimizer="psilora",
                scaled_psilora_momentum_mode="bad_mode",
            )
        )
    with pytest.raises(ValueError, match="psilora_momentum_rank_multiplier"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="lora",
                adapter_optimizer="psilora",
                psilora_momentum_rank_multiplier=0.0,
            )
        )
    with pytest.raises(ValueError, match="psilora_metric_rank_multiplier"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="lora",
                adapter_optimizer="psilora",
                psilora_metric_rank_multiplier=0.0,
            )
        )
    with pytest.raises(ValueError, match="psilora_metric_prox_reg"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="lora",
                adapter_optimizer="scaled_psilora",
                psilora_metric_prox_reg=-1e-3,
            )
        )
    with pytest.raises(ValueError, match="psilora_min_momentum_prox_reg"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="lora",
                adapter_optimizer="scaled_psilora",
                psilora_min_momentum_prox_reg=-1e-3,
            )
        )

def test_validate_adapter_flags_rejects_non_positive_lora_pro_eps() -> None:
    with pytest.raises(ValueError, match="lora_pro_eps"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="lora",
                adapter_optimizer="lora_pro",
                lora_pro_eps=0.0,
            )
        )


def test_validate_adapter_flags_enforces_scaled_psilora_async_runtime_constraints() -> None:
    with pytest.raises(ValueError, match="psilora_kfac_metric"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="lora",
                adapter_optimizer="scaled_psilora_async",
                psilora_kfac_metric=False,
            )
        )

    with pytest.raises(ValueError, match="scaled_psilora_momentum_mode"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="lora",
                adapter_optimizer="scaled_psilora_async",
                psilora_kfac_metric=True,
                scaled_psilora_momentum_mode="fista",
            )
        )

    validate_adapter_flags(
        _make_training_args(
            adapter_method="lora",
            adapter_optimizer="scaled_psilora_async",
            psilora_kfac_metric=True,
            psilora_metric_comm_mode="reduce_scatter",
        )
    )


def test_validate_adapter_flags_enforces_compiled_projection_constraints() -> None:
    validate_adapter_flags(
        _make_training_args(
            adapter_method="lora",
            adapter_optimizer="scaled_psilora",
            psilora_beta1=0.0,
            psilora_compile_projection=True,
        )
    )

    with pytest.raises(ValueError, match="psilora_beta1 0"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="lora",
                adapter_optimizer="scaled_psilora",
                psilora_compile_projection=True,
            )
        )

    with pytest.raises(ValueError, match="adapter_optimizer scaled_psilora"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="lora",
                adapter_optimizer="scaled_psilora_async",
                psilora_kfac_metric=True,
                psilora_beta1=0.0,
                psilora_compile_projection=True,
            )
        )


def test_validate_adapter_flags_enforces_f3_psilora_fixed_interface() -> None:
    validate_adapter_flags(
        _make_training_args(
            adapter_method="lora",
            adapter_optimizer="f3_psilora",
        )
    )

    with pytest.raises(ValueError, match="psilora_lookahead_iters"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="lora",
                adapter_optimizer="f3_psilora",
                psilora_lookahead_iters=3,
            )
        )


def test_sync_no_grad_flag_requires_scaled_psilora() -> None:
    with pytest.raises(ValueError, match="psilora_no_lora_autograd_grads"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="lora",
                adapter_optimizer="psilora",
                psilora_no_lora_autograd_grads=True,
            )
        )

    with pytest.raises(ValueError, match="psilora_rank_multiplier"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="lora",
                adapter_optimizer="f3_psilora",
                psilora_rank_multiplier=2.0,
            )
        )


def test_validate_adapter_flags_rejects_invalid_svdlora_runtime_knobs() -> None:
    with pytest.raises(ValueError, match="svdlora_singular_value_power"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="svdlora",
                svdlora_singular_value_power=1.1,
            )
        )
    with pytest.raises(ValueError, match="svdlora_randomized_oversample"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="svdlora",
                svdlora_randomized_oversample=-1,
            )
        )
    with pytest.raises(ValueError, match="svdlora_randomized_niter"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="svdlora",
                svdlora_randomized_niter=-1,
            )
        )
    with pytest.raises(ValueError, match="svdlora_lanczos_maxiter"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="svdlora",
                svdlora_lanczos_maxiter=0,
            )
        )
    with pytest.raises(ValueError, match="svdlora_lanczos_tol"):
        validate_adapter_flags(
            _make_training_args(
                adapter_method="svdlora",
                svdlora_lanczos_tol=0.0,
            )
        )


def test_reject_legacy_adapter_cli_flags_reports_removed_runtime_flags() -> None:
    with pytest.raises(ValueError) as err:
        reject_legacy_adapter_cli_flags(
            [
                "--psilora_inv_free",
                "--psilora_momentum_rank=8",
                "--psilora_rank_mult=2.0",
                "--psilora_factor_accumulation",
                "packet",
            ]
        )

    message = str(err.value)
    assert "Removed runtime flags detected" in message
    assert "--psilora_inv_free" in message
    assert "--psilora_momentum_rank" in message
    assert "--psilora_rank_mult" in message
    assert "--psilora_factor_accumulation" in message
