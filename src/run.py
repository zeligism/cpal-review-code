# Example: python -m src.run task=linear method=lora optimizer=psilora num_epochs=100 lr=0.1 momentum=0.7

import logging
import os
from pathlib import Path

from omegaconf import OmegaConf, DictConfig
import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate

from src.basic_trainer import BasicTrainer
from src.utils import Metrics, init_seed

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

logger = logging.getLogger(__name__)


def run(cfg: DictConfig, output_dir: Path) -> float:

    # Save config
    OmegaConf.save(cfg, output_dir / "config.yaml", resolve=True)

    psi_optimizer_names = {
        "psilora",
        "psilora_async",
        "psilora_proj",
        "psilora_fista",
        "scaled_psilora",
        "scaled_psilora_async",
        "f3_psilora",
    }
    if cfg.optimizer.name in psi_optimizer_names and cfg.method.name != "lora":
        raise AssertionError(f"Optimizer '{cfg.optimizer.name}' requires method 'lora'.")

    if cfg.continue_training:
        metrics_filename = cfg.trainer.get("metrics_filename", "metrics.json")
        metrics_path = output_dir / metrics_filename
        if metrics_path.exists():
            metrics = Metrics()
            metrics.load(metrics_path)
            if cfg.num_epochs <= metrics.get_last_index():
                logger.info("Run already completed. Skipping trainer instantiation.")
                return metrics.get(-1, cfg.target_metric)

    trainer: BasicTrainer = instantiate(cfg.trainer)

    return trainer.run(
        num_epochs=cfg.num_epochs,
        continue_training=cfg.continue_training,
        output_dir=output_dir,
        target_metric=cfg.target_metric,
        save_model_every_epoch=cfg.save_model_every_epoch
    )


@hydra.main(version_base=None, config_path="conf", config_name="base")
def main(cfg):
    hydra_cfg = HydraConfig.get()
    output_dir = Path(hydra_cfg.runtime.output_dir)
    logger.info(f"seed: {cfg.seed}")

    init_seed(cfg.seed)

    return run(cfg, output_dir)


if __name__ == '__main__':
    main()
