import math
import numpy as np
from typing import Optional, Callable, Any
from jaxtyping import Float, Int
from collections.abc import Iterable

import torch
from torch import Tensor
from torch.optim import Optimizer
from torch.nn import Parameter, Module

from cs336_basics.utils.logging_utils import get_logger
from cs336_basics.config import TrainingConfig
from cs336_basics.models.transformer import TransformerLM
from cs336_basics.config import TrainingConfig, DatasetConfig

import wandb
from numpy.typing import NDArray
import typing
import os

def log_softmax(x: Float[Tensor, "..."],
                dim: int = -1) -> Float[Tensor, "..."]:
    y = x-x.max(dim=dim, keepdim=True).values
    exp = torch.exp(y)
    return y - torch.log(torch.sum(exp, dim=dim, keepdim=True))

def logsumexp(x: Float[Tensor, "..."],
              dim: int = -1,
              keepdim: bool = False) -> Float[Tensor, "..."]:
    y = x-x.max(dim=dim, keepdim=True).values
    exp = torch.exp(y)
    return torch.log(torch.sum(exp, dim=dim, keepdim=keepdim)) + x.max(dim=dim, keepdim=keepdim).values

def cross_entropy_loss(logits: Float[Tensor, "... num_classes"],
                       targets: Int[Tensor, "..."],
                       reduction: str = "mean",
)-> Tensor:
    targets_logits = logits.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1) # shape (...), logits of the target class
    loss = -targets_logits + logsumexp(logits, dim=-1) # shape (...), cross entropy loss for each sample
    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    else:
        Warning(f"Invalid reduction type: {reduction}. Returning unreduced loss.")
        return loss

class SGD(Optimizer):
    def __init__(self, params, lr: float = 1e-3):
        defaults = dict(lr=lr)
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue        

                state = self.state[p]
                t = state.get('step', 0)
                d_p = p.grad.data
                p.data.add_(-group['lr'], d_p)
                state['step'] = t + 1
        return loss

class AdamW(Optimizer):
    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        defaults = dict(lr=lr, betas=betas, eps=eps, lamda=weight_decay)
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            alpha = group['lr']
            for p in group['params']:
                if p.grad is None:
                    continue

                state = self.state[p]
                t = state.get('step', 0)
                beta1, beta2 = group['betas']
                eps = group['eps']
                lamda = group['lamda']

                # Update biased first moment estimate
                m = state.get('m', torch.zeros_like(p.data))
                m.mul_(beta1).add_(p.grad.data, alpha=1 - beta1)
                state['m'] = m 

                # Update biased second raw moment estimate
                v = state.get('v', torch.zeros_like(p.data))
                v.mul_(beta2).addcmul_(p.grad.data, p.grad.data, value=1 - beta2)
                state['v'] = v

                # Compute bias-corrected first and second moment estimates
                m_hat = m / (1 - beta1 ** (t + 1))
                v_hat = v / (1 - beta2 ** (t + 1))

                # U pdate parameters
                p.data -= alpha * (m_hat / (torch.sqrt(v_hat) + eps) + lamda * p.data)

                state['step'] = t + 1
        return loss

def cosine_annealing_schedule(t: int,
                              alpha_max: float,
                              alpha_min: float,
                              T_w: int,
                              T_c: int,
                              ) -> float:
    if t < T_w:
        return alpha_max * t / T_w
    elif t > T_c:
        return alpha_min
    else:
        return alpha_min + 0.5 * (alpha_max - alpha_min) * (1 + math.cos(math.pi * (t - T_w) / (T_c-T_w)))

class CosineAnnealingScheduler:
    def __init__(self, 
                 optimizer: Optimizer, 
                 alpha_max: float, 
                 alpha_min: float, 
                 T_w: int, 
                 T_c: int):
        self.optimizer = optimizer
        self.alpha_max = alpha_max
        self.alpha_min = alpha_min
        self.T_w = T_w
        self.T_c = T_c
        self.t = 0

    def step(self):
        lr = cosine_annealing_schedule(
            self.t+1,
            self.alpha_max,
            self.alpha_min,
            self.T_w,
            self.T_c
        )

        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

        self.t += 1

    def get_last_lr(self):
        return [pg["lr"] for pg in self.optimizer.param_groups]

def gradient_clipping(parameters: Iterable[Parameter],
                      max_norm: float,
                      eps: float = 1e-6) -> Tensor:

    with torch.no_grad():
        total_norm = sum(
            p.grad.detach().pow(2).sum() for p in parameters if p.grad is not None
        ).sqrt()
        if total_norm > max_norm:
            clip_coef = max_norm / (total_norm + eps)
            for p in parameters:
                if p.grad is not None:
                    p.grad.data.mul_(clip_coef)
    
    return total_norm

def get_batch(
        x: NDArray,
        batch_size: int,
        seq_len: int,
        device: str = "cpu",
        indices: list[int] | None = None,
        ) -> tuple[Tensor, Tensor]:
    if indices is None:
        indices = np.random.randint(0, len(x) - seq_len, size=batch_size)
    x_batch = np.stack([x[i:i+seq_len] for i in indices])
    y_batch = np.stack([x[i+1:i+1+seq_len] for i in indices])
    return torch.tensor(x_batch, dtype=torch.long, device=device), torch.tensor(y_batch, dtype=torch.long, device=device)

def get_dataloader(
        x: NDArray,
        batch_size: int,
        seq_len: int,
        device: str = "cpu",
        total_size: int | None = None,
        shuffle: bool = True,
) -> Iterable[tuple[Tensor, Tensor]]:
    if total_size is None:
        total_size = len(x) - seq_len + 1
    else:
        assert total_size<= len(x)-seq_len+1, f"dataset size {len(x)} is too small for the given sequence length {seq_len} and total_size {total_size}"

    indices = np.arange(len(x) - seq_len + 1)
    if shuffle:
        np.random.shuffle(indices)
    
    for i in range(0, len(indices), batch_size):
        batch_indices = indices[i:i+batch_size]
        yield get_batch(x, batch_size, seq_len, indices=batch_indices, device=device)
        if i+batch_size >= total_size:
            break

def save_checkpoint(model: Module,
                    optimizer: Optimizer,
                    iteration: int,
                    out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
                    ) -> None:
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration
    }, out)

def load_checkpoint(src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
                    model: Module,
                    optimizer: Optimizer,
                    device: str = "cpu"
                    ) -> int:
    checkpoint = torch.load(src, weights_only=False, map_location=device)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["iteration"]

def setup_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_data(config: DatasetConfig) -> tuple[np.memmap, np.memmap]:
    trainds = np.memmap(config.train_path, dtype=np.uint16, mode='r')
    valds = np.memmap(config.valid_path, dtype=np.uint16, mode='r')
    return trainds, valds

def load_model_optimizer_scheduler(config: TrainingConfig) -> tuple[Module, Optimizer, CosineAnnealingScheduler, int]:
    iteration = -1
    mconfig = config.model
    oconfig = config.optimizer
    sconfig = config.lr_scheduler
    model = TransformerLM(vocab_size=mconfig.vocab_size,
                          context_len=mconfig.context_len,
                          num_layers=mconfig.num_layers,
                          d_model=mconfig.d_model,
                          num_heads=mconfig.num_heads,
                          d_ff=mconfig.d_ff,
                          rope_theta=mconfig.rope_theta,
                          ).to(config.device)
    
    optimizer = AdamW(model.parameters(),
                      lr = oconfig.lr,
                      betas = (oconfig.beta1, oconfig.beta2),
                      eps = oconfig.eps,
                      weight_decay = oconfig.weight_decay,
                      )
    scheduler = CosineAnnealingScheduler(optimizer,
                                  alpha_max=oconfig.lr,
                                  alpha_min=sconfig.alpha_min,
                                  T_w=sconfig.T_w,
                                  T_c=sconfig.T_c,
                                  )
    if config.checkpoint.initial_checkpoint is not None:
        iteration = load_checkpoint(config.checkpoint.initial_checkpoint, model, optimizer, device=config.device)
    return model, optimizer, scheduler, iteration

class TrainingLogger:
    def __init__(self, 
                 config: TrainingConfig,
                 name: str | None = None):
        self.config = config
        self.logging_config = config.logging
        self.wandb_config = config.wandb
        self.checkpoint_config = config.checkpoint

        self.log_wandb = config.logging.log_wandb
        self.upload_wandb = config.checkpoint.upload_wandb

        self.logger = get_logger(
            name = name if name is not None else "TrainingLogger",
            path= self.logging_config.log_path,
        )

        self.run = None
        if self.log_wandb:
            self.run = wandb.init(
                project=self.wandb_config.project,
                name=self.wandb_config.run_name,
                entity=self.wandb_config.entity,
                config=self.config.model_dump(),
            )

            self.logger.info(
                f"W&B run initialized: {self.run.name}"
            )

    def info(self, message: str) -> None:
        self.logger.info(message)
        if self.log_wandb:
            self.run.log({"info": message})
    
    def log_train(self, metrics: dict[str, Any], step: int) -> None:
        self.logger.info(f"Step {step}: Training Loss: {metrics['loss']:.4f}, Perplexity: {metrics['perplexity']:.4f}, Grad Norm: {metrics['grad_norm']:.4f}, LR: {metrics['learning_rate']:.6f}")

        if self.log_wandb:
            self.run.log({f"train/{k}": v for k, v in metrics.items()}, step=step)

    def log_eval(self, metrics: dict[str, Any], step: int) -> None:
        self.logger.info(f"Step {step}: Validation Loss: {metrics['loss']:.4f}, Perplexity: {metrics['perplexity']:.4f}")
        if self.log_wandb:
            self.run.log({f"val/{k}": v for k, v in metrics.items()}, step=step)

    def log_checkpoint(self,
                       checkpoint: dict[str, Any],
                       step: int,
                       aliases: list[str] | None = None) -> None:
        os.makedirs(self.checkpoint_config.checkpoint_dir, exist_ok=True)
        filename = self.checkpoint_config.checkpoint_dir + f"/checkpoint_{step}.pt"
        torch.save(checkpoint, filename)
        self.logger.info(f"Checkpoint saved at step {step} to {filename}")
        if self.upload_wandb:
            artifact = wandb.Artifact(name = f"{self.wandb_config.run_name}_checkpoints",type = "checkpoint")
            artifact.add_file(filename, name=f"checkpoint_{step}.pt")
            self.run.log_artifact(artifact, aliases=aliases)
            self.logger.info(f"Checkpoint uploaded to W&B at step {step} as artifact: {artifact.name}") 

    def finish(self) -> None:
        if self.run is not None:
            self.run.finish()
        self.logger.info("Training run finished.")
