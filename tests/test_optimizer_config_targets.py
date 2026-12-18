import importlib
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_svdlora_fista_config_uses_supported_target():
    config_path = REPO_ROOT / "src/conf/optimizer/svdlora_fista.yaml"
    config_text = config_path.read_text(encoding="utf-8")
    assert "_target_: src.psilora.svdlora_optimizers.SVDLoRAFISTA" in config_text


def test_legacy_svdlora_configs_removed():
    assert not (REPO_ROOT / "src/conf/optimizer/svdlora_apgd.yaml").exists()
    assert not (REPO_ROOT / "src/conf/optimizer/svdlora_new.yaml").exists()


def test_optimizer_config_targets_use_split_optimizer_modules():
    expected_targets = {
        "psilora.yaml": "_target_: src.psilora.optimizers.psilora_family.PSILoraOptimizer",
        "psilora_async.yaml": "_target_: src.psilora.optimizers.async_family.PSILoraAsyncOptimizer",
        "psilora_proj.yaml": "_target_: src.psilora.optimizers.psilora_family.PSILoraOptimizerProj",
        "scaled_psilora.yaml": "_target_: src.psilora.optimizers.scaled.ScaledPSILoraOptimizer",
        "scaled_psilora_async.yaml": "_target_: src.psilora.optimizers.async_family.ScaledPSILoraAsyncOptimizer",
        "f3_psilora.yaml": "_target_: src.psilora.optimizers.f3.F3PSILoraOptimizer",
        "psilora_fista.yaml": "_target_: src.psilora.optimizers.experimental.PSILoraOptimizerFISTA",
        "psilora_vr.yaml": "_target_: src.psilora.optimizers.experimental.PSILoraOptimizerVR",
        "sgd_precond_lora.yaml": "_target_: src.psilora.optimizers.preconditioned.SGDWithPreconditionedLora",
        "adamw_precond_lora.yaml": "_target_: src.psilora.optimizers.preconditioned.AdamWWithPreconditionedLora",
    }

    for filename, expected_target in expected_targets.items():
        config_path = REPO_ROOT / "src/conf/optimizer" / filename
        config_text = config_path.read_text(encoding="utf-8")
        assert expected_target in config_text


def test_optimizer_module_hard_break_and_new_paths():
    split_pkg = importlib.import_module("src.psilora.optimizers")
    assert hasattr(split_pkg, "PSILoraOptimizer")
    assert hasattr(split_pkg, "PSILoraAsyncOptimizer")
    assert hasattr(split_pkg, "ScaledPSILoraOptimizer")
    assert hasattr(split_pkg, "ScaledPSILoraAsyncOptimizer")
    assert hasattr(split_pkg, "F3PSILoraOptimizer")
    assert not hasattr(split_pkg, "OPLoraOptimizer")
    assert not hasattr(split_pkg, "ScaledOPLoraOptimizer")

    importlib.import_module("src.psilora.optimizers.psilora_family")
    importlib.import_module("src.psilora.optimizers.async_family")
    importlib.import_module("src.psilora.optimizers.scaled")
    importlib.import_module("src.psilora.optimizers.f3")
    importlib.import_module("src.psilora.optimizers.lora_pro")
    importlib.import_module("src.psilora.optimizers.preconditioned")
    importlib.import_module("src.psilora.optimizers.experimental")

    importlib.import_module("psilora.optimizers")

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("src.psilora.optimizer")
