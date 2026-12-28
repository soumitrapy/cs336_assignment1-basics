# import numpy as np
import os
import time
from fire import Fire
import numpy as np
from tqdm import tqdm
import random

import torch
from torch import Tensor
from torch.nn import Module
from torch.optim import Optimizer

from cs336_basics.utils.config_utils import load_config, update_config
from cs336_basics.config import TrainingConfig
from cs336_basics.train.utils import (
    load_data,
    load_model_optimizer_scheduler,
    get_batch,
    get_dataloader,
    setup_seed,
    cross_entropy_loss,
    gradient_clipping,
    CosineAnnealingScheduler,
    TrainingLogger
) 

#from cs336_basics.train.utils import CosineAnnealingScheduler, TrainingLogger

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

def validation(
        valds: np.memmap,
        model: Module,
        batch_size: int,
        seq_len: int,
        val_size: int | None=None,
        device: str = "cpu",
        shuffle: bool = True,
        ) -> Tensor:
    was_training = model.training
    model.eval()
    total_loss = torch.tensor(0.0, device=device)
    dl = get_dataloader(
        valds, 
        batch_size=batch_size, 
        seq_len=seq_len,
        device=device,
        total_size=val_size,
        shuffle=shuffle,
    )
    with torch.no_grad():
        cnt = 0
        for x, y in dl:
            logits = model(x)
            loss = cross_entropy_loss(logits, y)
            total_loss += loss
            cnt += 1
    model.train(was_training)
    avg_loss = total_loss / cnt
    return avg_loss


def training(**kwargs):
    if "config_path" in kwargs:
        config_path = kwargs.pop("config_path")
        config = load_config(config_path)
    else:
        config = {}
    config = update_config(config, kwargs)
    config = TrainingConfig(**config)
    if config.device == "cuda":
            assert torch.cuda.is_available(), "CUDA is not available"
    setup_seed(config.seed)
    train_logger = TrainingLogger(config = config, name = __name__)
    train_logger.info(f"Training configuration: {config.model_dump()}")

    #-------------- Data Loading --------------#
    train_logger.info("Loading data...")
    trainds, valds = load_data(config.dataset)
    train_logger.info(f"Data loaded. Training dataset size: {len(trainds)}, Validation dataset size: {len(valds)}, Actual Validatiion size: {config.val_size if config.val_size is not None else len(valds)}")

    #-------------- Model Initialization --------------#
    model, optimizer, scheduler, iteration = load_model_optimizer_scheduler(config)
    train_logger.info(f"Model loaded from checkpoint. last iteration: {iteration}..." if iteration>-1 else "Model initialized...")

    #-------------- Training Loop --------------#
    train_logger.info("Starting training...")
    model.train()
    start_time = time.time()
    total_tokens_seen = 0
    prev_val_loss, checkpoints = float('inf'), []
    first_iteration, last_iteration = iteration + 1, iteration + config.steps
    pbar = tqdm(range(first_iteration, last_iteration + 1), desc="Training")
    for i in pbar:
        x, y = get_batch(
            x = trainds, 
            batch_size = config.batch_size, 
            seq_len = config.model.context_len, 
            device = config.device
        )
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

        if (i+1-first_iteration) % config.val_interval == 0 or i == last_iteration:
            train_logger.logger.info("Running validation...")
            val_loss = validation(
                valds=valds,
                model=model,
                batch_size=config.batch_size,
                seq_len=config.model.context_len,
                val_size=config.val_size,
                device=config.device,
                shuffle=True,
                )
            metrics = {
                "loss": val_loss.item(),
                "perplexity": torch.exp(val_loss).item(),
                }
            train_logger.log_eval(metrics, i)

            # checking better val loss for checkpointing
            aliases = ["latest"]
            if val_loss < prev_val_loss:
                prev_val_loss = val_loss
                aliases.append("best")

            # checkpointing
            if (i+1-first_iteration) % config.checkpoint_interval == 0 or i == last_iteration:
                checkpoint = {
                    "iteration": i,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": config.model_dump(),
                    "rng_state": {
                        "python": random.getstate(),
                        "numpy": np.random.get_state(),
                        "torch": torch.get_rng_state(),
                        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                    }
                }
                if config.max_checkpoints is not None:
                    checkpoints.append(config.checkpoint.checkpoint_dir + f"/checkpoint_{i}.pt")
                    if len(checkpoints) > config.max_checkpoints:
                        removed_checkpoint = checkpoints.pop(0)
                        os.remove(removed_checkpoint)
                train_logger.log_checkpoint(checkpoint=checkpoint, step=i, aliases=aliases)

    end_time = time.time()
    elapsed_time = end_time - start_time
    train_logger.logger.info(f"Training completed in {elapsed_time/3600:.2f} hours.")
    
    if config.val_size is not None and config.full_validation_end:
        train_logger.logger.info("Running Full validation after training...")
        val_loss = validation(
            valds=valds,
            model=model,
            batch_size=config.batch_size,
            seq_len=config.model.context_len,
            val_size=None,
            device=config.device,
            shuffle=True,
            )
        metrics = {
            "loss": val_loss.item(),
            "perplexity": torch.exp(val_loss).item(),
            }
        train_logger.logger.info(f"Final Model, Full Validation: Loss: {metrics['loss']:.4f}, Perplexity: {metrics['perplexity']:.4f}")            
                
    train_logger.finish()
    
if __name__ == "__main__":
    Fire(training)
