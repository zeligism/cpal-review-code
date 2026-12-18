
import json
import math

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.basic_trainer import BasicTrainer
from src.utils import Metrics


def _make_toy_dataset() -> TensorDataset:
    inputs = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [2.0, -1.0],
        ],
        dtype=torch.float32,
    )
    target_weight = torch.tensor(
        [
            [2.0, -1.0],
            [-3.0, 0.5],
        ],
        dtype=torch.float32,
    )
    targets = inputs @ target_weight
    return TensorDataset(inputs, targets)


def _make_trainer(
    *,
    batch_size: int,
    grad_accumulation_steps: int,
    metrics_filename: str = "metrics.json",
    model_filename: str = "model.pth",
) -> BasicTrainer:
    model = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.zero_()

    dataset = _make_toy_dataset()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    return BasicTrainer(
        model=model,
        train_loader=loader,
        train_criterion=torch.nn.MSELoss(reduction="mean"),
        test_loader=loader,
        test_criterion=torch.nn.MSELoss(reduction="mean"),
        optimizer=optimizer,
        grad_accumulation_steps=grad_accumulation_steps,
        metrics_filename=metrics_filename,
        model_filename=model_filename,
    )


def test_grad_accumulation_matches_larger_batch_update() -> None:
    trainer_large_batch = _make_trainer(batch_size=2, grad_accumulation_steps=1)
    trainer_micro_batch = _make_trainer(batch_size=1, grad_accumulation_steps=2)

    trainer_large_batch.train()
    trainer_micro_batch.train()

    for p_large, p_micro in zip(
        trainer_large_batch.model.parameters(),
        trainer_micro_batch.model.parameters(),
    ):
        assert torch.allclose(p_large, p_micro, atol=1e-8, rtol=0.0)


def test_resume_checkpoint_and_latest_metric_lookup_are_stable(tmp_path) -> None:
    output_dir = tmp_path / "resume_case"
    output_dir.mkdir(parents=True, exist_ok=True)
    target_metric = "test/loss"

    trainer_epoch1 = _make_trainer(batch_size=2, grad_accumulation_steps=1)
    metric_after_epoch1 = trainer_epoch1.run(
        num_epochs=1,
        output_dir=output_dir,
        continue_training=False,
        target_metric=target_metric,
    )
    assert math.isfinite(metric_after_epoch1)

    trainer_resume = _make_trainer(batch_size=2, grad_accumulation_steps=1)
    metric_after_resume = trainer_resume.run(
        num_epochs=2,
        output_dir=output_dir,
        continue_training=True,
        target_metric=target_metric,
    )
    assert math.isfinite(metric_after_resume)

    metrics_path = output_dir / trainer_resume.metrics_filename
    metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    epoch_keys = set(map(int, metrics_payload[target_metric].keys()))
    assert epoch_keys == {1, 2}

    trainer_noop_resume = _make_trainer(batch_size=2, grad_accumulation_steps=1)
    metric_after_noop_resume = trainer_noop_resume.run(
        num_epochs=2,
        output_dir=output_dir,
        continue_training=True,
        target_metric=target_metric,
    )
    assert metric_after_noop_resume == pytest.approx(metric_after_resume)
    assert json.loads(metrics_path.read_text(encoding="utf-8")) == metrics_payload


def test_metrics_load_normalizes_epoch_indices_to_int(tmp_path) -> None:
    metrics_path = tmp_path / "metrics.json"
    metric_name = "test/loss"

    metrics = Metrics()
    metrics.update(1, {metric_name: 1.0})
    metrics.save(metrics_path)

    loaded_metrics = Metrics()
    loaded_metrics.load(metrics_path)
    loaded_metrics.update(2, {metric_name: 0.5})

    assert loaded_metrics.get_last_index(metric_name) == 2
    assert loaded_metrics.get(-1, metric_name) == pytest.approx(0.5)
    assert loaded_metrics.get_last_metric(metric_name) == pytest.approx(0.5)


def test_trainer_respects_custom_artifact_filenames(tmp_path) -> None:
    output_dir = tmp_path / "custom_artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)

    trainer = _make_trainer(
        batch_size=2,
        grad_accumulation_steps=1,
        metrics_filename="my_metrics.json",
        model_filename="my_model.pth",
    )
    trainer.run(
        num_epochs=1,
        output_dir=output_dir,
        continue_training=False,
        target_metric="test/loss",
    )

    assert (output_dir / "my_metrics.json").exists()
    assert (output_dir / "my_model.pth").exists()
    assert not (output_dir / "metrics.json").exists()
    assert not (output_dir / "model.pth").exists()
