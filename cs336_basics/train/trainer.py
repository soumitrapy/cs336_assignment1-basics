# import numpy as np
# import os

# import torch
# from torch import Tensor
# from torch.nn import Module
# from torch.optim import Optimizer

from fire import Fire
# import numpy as np
# from collections.abc import Iterator, Iterable
# import os
# import yaml
from tqdm import tqdm
# import random
# import wandb

import torch
from torch import Tensor
from torch.nn import Module
from torch.optim import Optimizer

from cs336_basics.utils.config_utils import load_config
from cs336_basics.config import TrainingConfig
# from cs336_basics.utils.data import get_batch
# from cs336_basics.models.transformer import TransformerLM
# from cs336_basics.train.utils import AdamW, cross_entropy_loss, cosine_annealing_lr
# from cs336_basics.train.utils import cross_entropy_loss
# from cs336_basics.utils.checkpointing import save_checkpoint, load_checkpoint
# from cs336_basics.nn.utils.clip_grad import gradient_clipping

# from cs336_basics.utils.seed_utils import setup_seed
# from cs336_basics.utils.logging_utils import setup_logging, get_logger, setup_wandb

from cs336_basics.train.utils import setup_training, load_data, load_model_optimizer_scheduler, get_batch, setup_seed, cross_entropy_loss, gradient_clipping
from cs336_basics.train.utils import CosineAnnealingScheduler
from cs336_basics.utils.logging_utils import TrainingLogger

def train_step(x: Tensor,
               y: Tensor,
               model: Module,
               optimizer: Optimizer,
               scheduler: CosineAnnealingScheduler,
               ) -> tuple[Tensor, Tensor]:
    model.train()
    optimizer.zero_grad()
    logits = model(x)
    loss = cross_entropy_loss(logits, y)
    loss.backward()
    grad_norm = gradient_clipping(model.parameters(), max_norm=1.0)
    optimizer.step()
    scheduler.step()
    return loss, grad_norm

# def validation(valds: np.memmap,
#                model: Module,
#                config: dict,
#                n_steps: int = 100,
#                ) -> Tensor:
#     was_training = model.training
#     model.eval()
#     total_loss = torch.tensor(0.0, device=config.device)
#     with torch.no_grad():
#         for _ in range(n_steps):
#             x, y = get_batch(valds, config.batch_size, config.context_len, device=config.device)
#             logits = model(x)
#             loss = cross_entropy_loss(logits, y)
#             total_loss += loss
#     model.train(was_training)
#     avg_loss = total_loss / n_steps
#     return avg_loss

def training(**kwargs):
    if "config_path" in kwargs:
        config_path = kwargs.pop("config_path")
        config = load_config(config_path, kwargs)
    else:
        config = kwargs
    if config["device"] == "cuda":
        assert torch.cuda.is_available(), "CUDA is not available"

    config = TrainingConfig(**config)
    setup_seed(config.seed)
    train_logger = TrainingLogger(config)
    #-------------- Data Loading --------------#
    trainds, valds = load_data(config.dataset)
    
    #-------------- Model Initialization --------------#
    model, optimizer, scheduler, iteration = load_model_optimizer_scheduler(config)

    #-------------- Training Loop --------------#
    model.train()
    total_tokens_seen = 0
    previous_path = None
    pbar = tqdm(range(iteration+1, iteration+1+config.n_steps), desc="Training")
    for i in pbar:
        x, y = get_batch(trainds, config.batch_size, config.model.context_len, device=config.device)
        loss, grad_norm = train_step(x, y, model, optimizer, scheduler)
        total_tokens_seen += x.numel()

        metrics = {
            "loss": loss.item(),
            "perplexity": torch.exp(loss).item(),
            "grad_norm": grad_norm.item(),
            "learning_rate": scheduler.get_last_lr()[0],
            "total_tokens_seen": total_tokens_seen,
        }
        train_logger.log_train(metrics, i)
        metrics['iteration'] = i
        pbar.set_postfix(metrics)


        # if (i+1) % config.val_interval == 0 or (i+1) == (iteration + 1 + config.n_steps):
        #     val_loss = validation(valds, model, config, n_steps=config.val_steps)
        #     logger.info(f"Step {i}: Validation Loss: {val_loss:.4f}, perplexity: {torch.exp(val_loss).item():.4f}")
        #     metrics.update({
        #         "val/loss": val_loss.item(),
        #         "val/perplexity": torch.exp(val_loss).item(),
        #     })
        # run.log(metrics)


        # if (i+1) % config.checkpoint_interval == 0 or (i+1) == (iteration + 1 + config.n_steps):
        #     checkpoint = {
        #         "iteration": i,
        #         "model": model.state_dict(),
        #         "optimizer": optimizer.state_dict(),
        #         "scheduler": scheduler.state_dict(),
        #         "config": config.model_dump(),
        #         "rng_state": {
        #             "python": random.getstate(),
        #             "numpy": np.random.get_state(),
        #             "torch": torch.get_rng_state(),
        #             "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        #         }
        #     }
        #     checkpoint_path = os.path.join(config.checkpoint_dir, f"checkpoint_{i}.pt")
        #     os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
        #     torch.save(checkpoint, checkpoint_path)
        #     #save_checkpoint(model=model, optimizer=optimizer, iteration=iteration, out = checkpoint_path)
        #     artifact = wandb.Artifact(name = f"{config.run_name}_checkpoints",type = "model")
        #     artifact.add_file(checkpoint_path, name=f"checkpoint_{i}.pt")
        #     run.log_artifact(artifact,
        #                      aliases=[f"checkpoint_{i}", "latest"])
        #     logger.info(f"Checkpoint saved at step {i} to {checkpoint_path}")

        #     # for kaggle disk limit
        #     if config.kaggle:
        #         if previous_path is not None and os.path.exists(previous_path):
        #             os.remove(previous_path)
        #         previous_path = checkpoint_path

    train_logger.finish()

        

if __name__ == "__main__":
    Fire(training)
