
import sys
from pathlib import Path

import pytest
import torch

import scripts.check_hf_refactor_parity as parity


def _asset_bundle(tmp_path: Path) -> parity.AssetBundle:
    root = tmp_path / "assets"
    return parity.AssetBundle(
        glue_model_dir=root / "models" / "tiny_roberta_seqcls",
        clm_model_dir=root / "models" / "tiny_gpt2_clm",
        seq2seq_model_dir=root / "models" / "tiny_t5_seq2seq",
        glue_train_file=root / "datasets" / "glue_train.csv",
        glue_validation_file=root / "datasets" / "glue_validation.csv",
        clm_train_file=root / "datasets" / "clm_train.txt",
        clm_validation_file=root / "datasets" / "clm_validation.txt",
        seq2seq_train_file=root / "datasets" / "seq2seq_train.json",
        seq2seq_validation_file=root / "datasets" / "seq2seq_validation.json",
    )


def _save_weight(path: Path, value: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"adapter.weight": torch.tensor([value], dtype=torch.float32)}, path)


def test_parse_case_selection_defaults_and_csv() -> None:
    assert parity.parse_case_selection(None) == list(parity.CASE_SPECS.keys())

    selected = parity.parse_case_selection(
        ["glue_lora_adamw,clm_lora_pro_adamw", "seq2seq_psilora_sgd"]
    )
    assert selected == ["glue_lora_adamw", "clm_lora_pro_adamw", "seq2seq_psilora_sgd"]


def test_parse_case_selection_rejects_unknown_case() -> None:
    with pytest.raises(SystemExit, match="Unknown cases: does_not_exist"):
        parity.parse_case_selection(["does_not_exist"])


def test_build_runner_env_sets_deterministic_defaults() -> None:
    env = parity.build_runner_env()
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["TOKENIZERS_PARALLELISM"] == "false"
    assert env["OMP_NUM_THREADS"] == "1"
    assert env["MKL_NUM_THREADS"] == "1"
    assert env["PYTHONHASHSEED"] == str(parity.DEFAULT_SEED)


def test_build_runner_env_accepts_cli_seed_override() -> None:
    env = parity.build_runner_env(seed=321)
    assert env["PYTHONHASHSEED"] == "321"


def test_escape_csv_cell_quotes_special_characters() -> None:
    assert parity.escape_csv_cell("plain-text") == "plain-text"
    assert parity.escape_csv_cell('has "quotes"') == '"has ""quotes"""'
    assert parity.escape_csv_cell("has,comma") == '"has,comma"'


def test_prepare_assets_writes_datasets_and_uses_model_creator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called_with: dict[str, Path] = {}

    def fake_create_tiny_model_assets(models_dir: Path) -> None:
        called_with["models_dir"] = models_dir
        for model_name in ("tiny_roberta_seqcls", "tiny_gpt2_clm", "tiny_t5_seq2seq"):
            (models_dir / model_name).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(parity, "create_tiny_model_assets", fake_create_tiny_model_assets)

    assets = parity.prepare_assets(tmp_path)

    assert called_with["models_dir"] == tmp_path / "assets" / "models"
    assert assets.glue_train_file.exists()
    assert assets.clm_train_file.exists()
    assert assets.seq2seq_train_file.exists()
    assert "sentence,label" in assets.glue_train_file.read_text(encoding="utf-8")
    assert "Small language modeling corpora" in assets.clm_train_file.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("runner", "expected_script"),
    [
        ("glue", "src/run_glue.py"),
        ("clm", "src/run_clm.py"),
        ("seq2seq", "src/run_seq2seq_qa.py"),
    ],
)
def test_build_case_command_uses_expected_runner(
    tmp_path: Path, runner: str, expected_script: str
) -> None:
    spec = parity.CaseSpec(name="case", runner=runner, extra_args=("--optim", "sgd"))
    command = parity.build_case_command(spec, tmp_path / "out", _asset_bundle(tmp_path))

    assert command[0] == sys.executable
    assert command[1] == expected_script
    assert command[-2:] == ["--optim", "sgd"]


def test_build_case_command_rejects_unknown_runner(tmp_path: Path) -> None:
    spec = parity.CaseSpec(name="case", runner="unsupported", extra_args=())
    with pytest.raises(ValueError, match="Unsupported runner 'unsupported'"):
        parity.build_case_command(spec, tmp_path / "out", _asset_bundle(tmp_path))


def test_build_case_command_propagates_seed_override(tmp_path: Path) -> None:
    spec = parity.CaseSpec(name="case", runner="glue", extra_args=())
    command = parity.build_case_command(spec, tmp_path / "out", _asset_bundle(tmp_path), seed=777)
    assert "--seed" in command
    seed_idx = command.index("--seed")
    assert command[seed_idx + 1] == "777"


def test_clean_runtime_metrics_and_project_trainer_state() -> None:
    payload = {
        "train_runtime": 1.5,
        "eval_runtime": 2.5,
        "train_steps_per_second": 4.2,
        "loss": 0.125,
    }
    cleaned = parity.clean_runtime_metrics(payload)
    assert cleaned == {"loss": 0.125}

    state = {
        "global_step": 2,
        "epoch": 1.0,
        "log_history": [{"loss": 0.5, "train_runtime": 0.7}],
        "ignored": "value",
    }
    projected = parity.project_trainer_state(state)
    assert projected == {"global_step": 2, "epoch": 1.0, "log_history": [{"loss": 0.5}]}


def test_compare_structures_tolerance_and_path_reporting() -> None:
    differences: list[str] = []
    left = {"a": [1.0, {"b": 2, "c": [3]}]}
    right = {"a": [1.0 + 1e-8, {"b": 3, "c": [3, 4]}]}

    parity.compare_structures(left, right, differences, "root", rtol=1e-6, atol=1e-7)

    assert "root.a[1].b: 2 != 3" in differences
    assert "root.a[1].c: list length differs (1 != 2)." in differences


def test_compare_json_with_tolerance_missing_file_and_value_checks(tmp_path: Path) -> None:
    left = tmp_path / "left.json"
    right = tmp_path / "right.json"
    parity.write_json(left, {"loss": 1.0})

    missing_differences: list[str] = []
    parity.compare_json_with_tolerance(
        left_path=left,
        right_path=right,
        differences=missing_differences,
        prefix="payload",
        left_transform=lambda x: x,
        right_transform=lambda x: x,
        rtol=1e-6,
        atol=1e-7,
    )
    assert missing_differences == ["payload: missing current file 'right.json'."]

    parity.write_json(right, {"loss": 1.0 + 1e-8, "train_runtime": 999})
    parity.write_json(left, {"loss": 1.0, "train_runtime": 1})
    differences: list[str] = []
    parity.compare_json_with_tolerance(
        left_path=left,
        right_path=right,
        differences=differences,
        prefix="payload",
        left_transform=parity.clean_runtime_metrics,
        right_transform=parity.clean_runtime_metrics,
        rtol=1e-6,
        atol=1e-7,
    )
    assert differences == []


def test_compare_config_files_detects_missing_and_mismatch(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline"
    current = tmp_path / "current"
    baseline.mkdir()
    current.mkdir()

    parity.write_json(baseline / "config.json", {"model_type": "test"})
    differences: list[str] = []
    parity.compare_config_files(baseline, current, differences)
    assert "config:config.json: missing current file." in differences

    parity.write_json(current / "config.json", {"model_type": "other"})
    differences = []
    parity.compare_config_files(baseline, current, differences)
    assert "config:config.json: JSON content differs." in differences


def test_compare_weight_files_and_state_dict_comparison(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline"
    current = tmp_path / "current"
    baseline.mkdir()
    current.mkdir()

    differences: list[str] = []
    parity.compare_weight_files(baseline, current, differences, rtol=1e-6, atol=1e-7)
    assert differences == ["weights: no model or adapter weight file found in either output directory."]

    _save_weight(baseline / "adapter_model.bin", 1.0)
    _save_weight(current / "adapter_model.bin", 1.0)
    differences = []
    parity.compare_weight_files(baseline, current, differences, rtol=1e-6, atol=1e-7)
    assert differences == []

    _save_weight(current / "adapter_model.bin", 2.0)
    differences = []
    parity.compare_weight_files(baseline, current, differences, rtol=1e-6, atol=1e-7)
    assert any(item.startswith("weights:adapter_model.bin:adapter.weight:") for item in differences)


def test_compare_case_outputs_runtime_tolerance_and_true_mismatch(tmp_path: Path) -> None:
    baseline = tmp_path / "baseline"
    current = tmp_path / "current"
    baseline.mkdir()
    current.mkdir()

    parity.write_json(baseline / "train_results.json", {"train_loss": 0.1, "train_runtime": 1.0})
    parity.write_json(current / "train_results.json", {"train_loss": 0.1, "train_runtime": 999.0})
    parity.write_json(
        baseline / "trainer_state.json",
        {"global_step": 1, "epoch": 1.0, "log_history": [{"loss": 0.1, "train_runtime": 2.0}]},
    )
    parity.write_json(
        current / "trainer_state.json",
        {"global_step": 1, "epoch": 1.0, "log_history": [{"loss": 0.1, "train_runtime": 3.0}]},
    )
    parity.write_json(baseline / "config.json", {"model_type": "tiny"})
    parity.write_json(current / "config.json", {"model_type": "tiny"})
    _save_weight(baseline / "adapter_model.bin", 1.0)
    _save_weight(current / "adapter_model.bin", 1.0)

    differences = parity.compare_case_outputs(
        baseline_output_dir=baseline,
        current_output_dir=current,
        rtol=1e-6,
        atol=1e-7,
    )
    assert differences == []

    parity.write_json(current / "train_results.json", {"train_loss": 0.25, "train_runtime": 999.0})
    differences = parity.compare_case_outputs(
        baseline_output_dir=baseline,
        current_output_dir=current,
        rtol=1e-6,
        atol=1e-7,
    )
    assert "train_results.train_loss: 0.1 != 0.25" in differences


def test_run_and_compare_case_marks_failed_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {"count": 0}

    def fake_execute_case(repo_root, command, output_dir, env):  # noqa: ANN001
        calls["count"] += 1
        return parity.RunResult(
            returncode=1 if calls["count"] == 1 else 0,
            command=command,
            stdout_path=output_dir / "stdout.log",
            stderr_path=output_dir / "stderr.log",
        )

    monkeypatch.setattr(parity, "execute_case", fake_execute_case)

    report = parity.run_and_compare_case(
        spec=parity.CaseSpec(name="unit_case", runner="glue", extra_args=()),
        current_repo=tmp_path,
        baseline_repo=tmp_path,
        assets=_asset_bundle(tmp_path),
        runs_dir=tmp_path / "runs",
        env={},
        seed=123,
        rtol=1e-6,
        atol=1e-7,
    )
    assert report["status"] == "run_failed"
    assert "Baseline run failed with return code 1." in report["differences"]
    assert report["current_returncode"] == 0


def test_finalize_report_counts_statuses() -> None:
    report = {
        "cases": [
            {"status": "matched"},
            {"status": "mismatch"},
            {"status": "run_failed"},
            {"status": "matched"},
        ]
    }
    finalized = parity.finalize_report(report)
    assert finalized["summary"] == {"total": 4, "matched": 2, "mismatched": 1, "failed": 1}
