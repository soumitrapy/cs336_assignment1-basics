import logging
import wandb
import os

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
        log_path: str = "logs/training.log",
        level: int = logging.DEBUG
):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Create file handler
    fh = logging.FileHandler(log_path)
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