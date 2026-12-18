
from functools import partial

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.basic_trainer import BasicTrainer


def _build_loader(batch_size: int = 1) -> DataLoader:
    inputs = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ],
        dtype=torch.float32,
    )
    targets = torch.tensor(
        [
            [1.0, -1.0],
            [0.5, 2.0],
            [1.5, 1.0],
        ],
        dtype=torch.float32,
    )
    return DataLoader(TensorDataset(inputs, targets), batch_size=batch_size, shuffle=False)


def _build_trainer(model: torch.nn.Module, optimizer) -> BasicTrainer:
    loader = _build_loader()
    return BasicTrainer(
        model=model,
        train_loader=loader,
        train_criterion=torch.nn.MSELoss(reduction="mean"),
        test_loader=loader,
        test_criterion=torch.nn.MSELoss(reduction="mean"),
        optimizer=optimizer,
        grad_accumulation_steps=1,
    )


class ParamsAndModelSGD(torch.optim.SGD):
    def __init__(self, params, *, model_context, lr: float):
        self.model_context = model_context
        super().__init__(params, lr=lr)


class PostStepLinear(torch.nn.Linear):
    def __init__(self):
        super().__init__(2, 2, bias=False)
        self.post_optimizer_step_calls = 0

    def post_optimizer_step(self):
        self.post_optimizer_step_calls += 1


class LegacyProjectLinear(torch.nn.Linear):
    def __init__(self):
        super().__init__(2, 2, bias=False)
        self.project_back_calls = 0

    def project_back(self):
        self.project_back_calls += 1


class BothHooksLinear(torch.nn.Linear):
    def __init__(self):
        super().__init__(2, 2, bias=False)
        self.post_optimizer_step_calls = 0
        self.project_back_calls = 0

    def post_optimizer_step(self):
        self.post_optimizer_step_calls += 1

    def project_back(self):
        self.project_back_calls += 1


def test_optimizer_factory_prefers_params_plus_model_context() -> None:
    trainer = _build_trainer(
        model=torch.nn.Linear(2, 2, bias=False),
        optimizer=partial(ParamsAndModelSGD, lr=0.1),
    )

    assert isinstance(trainer.optimizer, ParamsAndModelSGD)
    assert trainer.optimizer.model_context is trainer.model


def test_optimizer_factory_falls_back_to_params_only() -> None:
    trainer = _build_trainer(
        model=torch.nn.Linear(2, 2, bias=False),
        optimizer=partial(torch.optim.SGD, lr=0.1),
    )

    assert isinstance(trainer.optimizer, torch.optim.SGD)
    trainer.train()


def test_optimizer_instance_path_is_unchanged() -> None:
    model = torch.nn.Linear(2, 2, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    trainer = _build_trainer(model=model, optimizer=optimizer)

    assert trainer.optimizer is optimizer


def test_post_optimizer_step_hook_runs_once_per_optimizer_step() -> None:
    model = PostStepLinear()
    trainer = _build_trainer(model=model, optimizer=partial(torch.optim.SGD, lr=0.1))

    trainer.train()

    assert model.post_optimizer_step_calls == len(trainer.train_loader)


def test_legacy_project_back_only_module_is_not_called_implicitly() -> None:
    model = LegacyProjectLinear()
    trainer = _build_trainer(model=model, optimizer=partial(torch.optim.SGD, lr=0.1))

    trainer.train()

    assert model.project_back_calls == 0


def test_post_optimizer_step_takes_precedence_over_project_back() -> None:
    model = BothHooksLinear()
    trainer = _build_trainer(model=model, optimizer=partial(torch.optim.SGD, lr=0.1))

    trainer.train()

    assert model.post_optimizer_step_calls == len(trainer.train_loader)
    assert model.project_back_calls == 0
