import logging
from pathlib import Path
import time
from typing import Callable

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .utils import AverageMeters, Metrics, ExcessMSELoss
from .linear_dataset import LinearSyntheticDataset
from .post_step_hooks import run_post_optimizer_step_hooks
from .runtime_profiler import RuntimeProfiler

logger = logging.getLogger(__name__)

LossFn   = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
MetricFn = Callable[[torch.Tensor, torch.Tensor], float]


class BasicTrainer:
    def __init__(self,
                 model: torch.nn.Module,
                 train_loader: DataLoader,
                 train_criterion: LossFn,
                 test_loader: DataLoader,
                 test_criterion: LossFn,
                 optimizer: torch.optim.Optimizer | Callable[..., torch.optim.Optimizer],
                 lr_scheduler: torch.optim.lr_scheduler.LRScheduler = None,
                 device: torch.device = torch.device("cpu"),
                 seed: int = 0,
                 metric_fns: dict[str, MetricFn] | None = None,
                 grad_accumulation_steps: int = 1,
                 profile: dict | None = None,
                 metrics_filename: str = "metrics.json",
                 model_filename: str = "model.pth",
                 ) -> None:

        self.model = model.to(device)
        self.train_loader = train_loader
        self.train_criterion = train_criterion.to(device)
        self.test_loader = test_loader
        self.test_criterion = test_criterion.to(device)

        self.device = device
        self.seed = seed
        self.metric_fns = metric_fns or {}
        self.grad_accumulation_steps = grad_accumulation_steps
        self.profile_config = profile or {}
        self.runtime_profiler: RuntimeProfiler | None = None
        self.metrics_filename = metrics_filename
        self.model_filename = model_filename

        logger.info(f"Using device: {device}")

        if callable(optimizer):
            optimizer = self._build_optimizer_from_factory(optimizer)
        self.optimizer = optimizer

        if lr_scheduler is not None:
            lr_scheduler = lr_scheduler(self.optimizer)
        self.lr_scheduler = lr_scheduler

        # Use excess-loss objective when a synthetic linear dataset provides the optimal loss.
        if isinstance(self.train_loader.dataset, LinearSyntheticDataset):
            min_loss = self.train_loader.dataset.fopt
            logger.info(f"Using min_loss = {min_loss} from linear dataset")
            loss_fn = ExcessMSELoss(reduction="sum", min_loss=min_loss).to(device)
            self.train_criterion = loss_fn
            self.test_criterion = loss_fn

        self.loss_reduction = "mean"
        if hasattr(self.train_criterion, "reduction"):
            self.loss_reduction = self.train_criterion.reduction
        self._sync_optimizer_loss_reduction()

        if self.profile_config.get("enabled", False):
            self.runtime_profiler = RuntimeProfiler.from_dict(
                self.profile_config,
                profile_name="toy",
            )

    def _build_optimizer_from_factory(self, optimizer_factory):
        # Preferred constructor style for hook-aware optimizers.
        try:
            return optimizer_factory(self.model.parameters(), model_context=self.model)
        except TypeError:
            pass
        except ValueError as err:
            if "model_context" not in str(err) and "requires `params`" not in str(err):
                raise

        # Standard torch optimizer constructor style.
        try:
            return optimizer_factory(self.model.parameters())
        except Exception as err:
            raise TypeError(f"Failed to build optimizer from factory: {optimizer_factory!r}") from err

    def _sync_optimizer_loss_reduction(self) -> None:
        set_loss_reduction = getattr(self.optimizer, "set_loss_reduction", None)
        if callable(set_loss_reduction):
            set_loss_reduction(self.loss_reduction)
            return
        if hasattr(self.optimizer, "loss_reduction"):
            self.optimizer.loss_reduction = self.loss_reduction

    def train(self) -> dict[str, float]:
        self.model.train()
        avg_meters = AverageMeters()
        should_zero_grad = True
        accum_batch_size = 0
        train_iterator = tqdm(self.train_loader, desc="Training", leave=False)
        profiler = self.runtime_profiler

        for i, (inputs, labels) in enumerate(train_iterator):
            inputs, labels = inputs.to(self.device), labels.to(self.device)

            if profiler is not None:
                profiler.start_step(global_step=len(profiler.step_records))

            start_time = time.perf_counter()
            is_last_batch = (i + 1) == len(self.train_loader)
            should_accumulate = (i + 1) % self.grad_accumulation_steps != 0
            should_step = not should_accumulate or is_last_batch
            should_rescale_grad = self.loss_reduction == "mean" and self.grad_accumulation_steps > 1

            if should_zero_grad:
                self.optimizer.zero_grad()
                should_zero_grad = False

            forward_start = time.perf_counter()
            outputs = self.model(inputs)
            loss = self.train_criterion(outputs, labels)
            if profiler is not None:
                profiler.record_phase_time("forward", time.perf_counter() - forward_start)

            backward_start = time.perf_counter()
            if should_rescale_grad:
                (loss * inputs.size(0)).backward()  # scale up to sum for grad accumulation
            else:
                loss.backward()
            if profiler is not None:
                profiler.record_phase_time("backward", time.perf_counter() - backward_start)
            accum_batch_size += inputs.size(0)

            if should_step:
                optimizer_start = time.perf_counter()
                if should_rescale_grad:
                    for param in self.model.parameters():
                        if param.grad is not None:
                            param.grad /= accum_batch_size

                self.optimizer.step()
                run_post_optimizer_step_hooks(self.model)
                if profiler is not None:
                    profiler.record_phase_time("optimizer", time.perf_counter() - optimizer_start)

                should_zero_grad = True
                accum_batch_size = 0

            step_time = time.perf_counter() - start_time

            if profiler is not None:
                get_metrics = getattr(self.optimizer, "get_runtime_metrics", None)
                if callable(get_metrics):
                    profiler.record_step_metrics(get_metrics())
                profiler.end_step()

            # Metrics
            avg_meters.update({"loss": loss.item()})
            for metric_key, metric_fn in self.metric_fns.items():
                metric_val = metric_fn(outputs, labels)
                avg_meters.update({metric_key: metric_val})
            avg_meters.update({"step_time": step_time})

        return avg_meters.asdict(prefix="train/")

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        self.model.eval()
        avg_meters = AverageMeters()
        for inputs, labels in tqdm(self.test_loader, desc="Testing", leave=False):
            inputs, labels = inputs.to(self.device), labels.to(self.device)

            start_time = time.time()
            outputs = self.model(inputs)
            loss = self.test_criterion(outputs, labels)
            step_time = time.time() - start_time

            avg_meters.update({"loss": loss.item()})
            for metric_key, metric_fn in self.metric_fns.items():
                metric_val = metric_fn(outputs, labels)
                avg_meters.update({metric_key: metric_val})
            avg_meters.update({"step_time": step_time})

        return avg_meters.asdict(prefix="test/")

    def scheduler_step(self):
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

    def run(self,
            num_epochs: int,
            output_dir: Path,
            continue_training: bool = False,
            target_metric: str = "test_loss",
            save_model_every_epoch: bool = True
            ) -> float:
        # Load metrics and model
        metrics = Metrics()
        metrics_path = output_dir / self.metrics_filename
        model_path = output_dir / self.model_filename
        epochs_done = 0

        if continue_training:
            # Load recorded metrics and check last epoch
            if metrics_path.exists():
                metrics.load(metrics_path)
                epochs_done = metrics.get_last_index()
            if num_epochs <= epochs_done:
                logger.info("Run already done.")  # this helps skip run during sweeps
                return metrics.get(-1, target_metric)

            # Load model
            if model_path.exists():
                logger.info(f"Loading model from: {model_path}")
                self.model.load_state_dict(torch.load(model_path, weights_only=True))
                logger.info(f"Continue training from epoch {epochs_done + 1}")
            else:
                logger.warning("continue_training was set to true but no model was found.")
                logger.info("Training from scratch.")
                metrics = Metrics()
                epochs_done = 0

        if self.runtime_profiler is not None:
            self.runtime_profiler.with_output_defaults(output_dir)
            self.runtime_profiler.start()

        # Training loop
        for epoch in range(epochs_done + 1, num_epochs + 1):
            train_metrics = self.train()
            test_metrics = self.evaluate()
            self.scheduler_step()
            metrics.update(epoch, {**train_metrics, **test_metrics})
            metrics.save(metrics_path)
            logger.info(f"Train | Epoch {epoch}/{num_epochs} | " +\
                        '\t'.join([f"{key}: {val:.4f}" for key, val in train_metrics.items()]))
            logger.info(f"Test  | Epoch {epoch}/{num_epochs} | " +\
                        '\t'.join([f"{key}: {val:.4f}" for key, val in test_metrics.items()]))
            if save_model_every_epoch:
                torch.save(self.model.state_dict(), model_path)

        if self.runtime_profiler is not None:
            self.runtime_profiler.finalize()

        try:
            return metrics.get(-1, target_metric)
        except (KeyError, ValueError):
            logger.warning(
                "Unable to resolve target metric '%s' from recorded metrics; returning NaN.",
                target_metric,
            )
            return float('nan')


class TrainerWithClosure(BasicTrainer):
    def train(self) -> dict[str, float]:
        self.model.train()
        avg_meters = AverageMeters()
        for inputs, labels in tqdm(self.train_loader, desc="Training", leave=False):
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            cached_outputs = {}

            def closure():
                self.optimizer.zero_grad()
                outputs = self.model(inputs)
                cached_outputs["outputs"] = outputs.detach() if torch.is_tensor(outputs) else outputs
                loss = self.train_criterion(outputs, labels)
                loss.backward()
                return loss

            start_time = time.time()

            # Some closure-based optimizers only return loss from `step`.
            loss = self.optimizer.step(closure)
            outputs = cached_outputs.get("outputs")
            if outputs is None:
                with torch.no_grad():
                    outputs = self.model(inputs)
            run_post_optimizer_step_hooks(self.model)
            step_time = time.time() - start_time

            # Metrics
            avg_meters.update({"loss": loss.item()})
            for metric_key, metric_fn in self.metric_fns.items():
                metric_val = metric_fn(outputs, labels)
                avg_meters.update({metric_key: metric_val})
            avg_meters.update({"step_time": step_time})

        return avg_meters.asdict(prefix="train/")
