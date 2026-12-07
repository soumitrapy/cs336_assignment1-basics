import math
from typing import Optional, Callable
from jaxtyping import Float, Bool, Int
from collections.abc import Iterable

import torch
from torch import Tensor
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.nn import Parameter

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

def cosine_annealing_schedule(step: int,
                              max_lr: float,
                              min_lr: float,
                              warmup_step: int,
                              final_step: int,
                              ):
    if step < warmup_step:
        return max_lr * step / warmup_step
    elif step > final_step:
        return min_lr
    else:
        return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * (step - warmup_step) / (final_step - warmup_step)))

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