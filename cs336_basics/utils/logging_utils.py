import os
import logging
import sys
from pathlib import Path
from typing import Any
import wandb

from cs336_basics.config import LoggingConfig, TrainingConfig

# def setup_logging(config: TrainingConfig) -> None:
#     # Setup logging configuration
#     os.makedirs(os.path.dirname(config.log_path), exist_ok=True)
#     logging.basicConfig(
#         level=logging.INFO,
#         format="%(asctime)s [%(levelname)s] %(message)s",
#         handlers=[
#             logging.FileHandler(config.log_path),
#             logging.StreamHandler()
#         ]
#     )
#     logging.info("Logging is set up.")

# def setup_wandb(config: TrainingConfig) -> wandb.Run:
#     run = wandb.init(project=config.project,
#                      entity=config.entity,
#                      name=config.run_name,
#                      config=config.model_dump(),
#     )
#     run.define_metric("train/step")
#     run.define_metric("train/loss", step_metric="train/step")
#     run.define_metric("train/perplexity", step_metric="train/step")
#     run.define_metric("train/grad_norm", step_metric="train/step")
#     run.define_metric("train/learning_rate", step_metric="train/step")
#     run.define_metric("val/loss", step_metric="train/step")
#     run.define_metric("val/perplexity", step_metric="train/step")
#     return run

def get_logger(
        name: str,
        path: str = "logs/training.log",
        level: int = logging.DEBUG
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    # Create file handler
    fh = logging.FileHandler(path)
    fh.setLevel(level)

    # Create console handler
    ch = logging.StreamHandler()
    ch.setLevel(level)

    # Create formatter and add it to the handlers
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)

    # Add the handlers to the logger
    logger.addHandler(fh)
    logger.addHandler(ch)

    return logger



class TrainingLogger:
    def __init__(self, config: TrainingConfig):
        cfg = config.logging
        self.use_wandb = cfg.use_wandb
        self.logger = get_logger(
            name=cfg.name,
            path=cfg.log_path,
        )
        self.run = None

        if self.use_wandb:
            self.run = wandb.init(
                project=cfg.project,
                name=cfg.name,
                entity=cfg.entity,
                config=config.model_dump() if config is not None else None,
            )

            self.logger.info(
                f"W&B run initialized: {self.run.name}"
            )

    def log_train(self, metrics: dict[str, Any], step: int) -> None:
        self.logger.info(f"Step {step}: Training Loss: {metrics['loss']:.4f}, Perplexity: {metrics['perplexity']:.4f}, Grad Norm: {metrics['grad_norm']:.4f}, LR: {metrics['learning_rate']:.6f}")

        if self.use_wandb:
            self.run.log({f"train/{k}": v for k, v in metrics.items()}, step=step)

    def log_val(self, metrics: dict[str, Any], step: int) -> None:
        self.logger.info(f"Step {step}: Validation Loss: {metrics['loss']:.4f}, Perplexity: {metrics['perplexity']:.4f}")
        if self.use_wandb:
            self.run.log({f"val/{k}": v for k, v in metrics.items()}, step=step)

    # def log_metrics(
    #     self,
    #     metrics: dict[str, Any],
    #     step: int,
    # ) -> None:
    #     """Log general metrics without train/eval prefixes."""

    #     if self.use_wandb:
    #         wandb.log(metrics, step=step)

    def log_artifact(
        self,
        path: str | Path,
        name: str,
        artifact_type: str = "checkpoint",
        metadata: dict | None = None,
        aliases: list[str] | None = None,
    ) -> None:
        """Upload a file or directory as a W&B artifact."""

        if not self.use_wandb:
            return

        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(path)

        artifact = wandb.Artifact(
            name=name,
            type=artifact_type,
            metadata=metadata,
        )

        if path.is_dir():
            artifact.add_dir(str(path))
        else:
            artifact.add_file(str(path))

        self.run.log_artifact(
            artifact,
            aliases=aliases or [],
        )

        self.logger.info(f"Artifact uploaded: {name}")

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()
        self.logger.info("Training run finished.")
