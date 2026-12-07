import numpy as np
from numpy.typing import NDArray

import os
import typing

import torch
from torch import Tensor
from torch.nn import Module
from torch.optim import Optimizer


def get_batch(x: NDArray,
              batch_size: int,
              seq_len: int,
              device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    indices = np.random.randint(0, len(x) - seq_len, size=batch_size)
    x_batch = np.stack([x[i:i+seq_len] for i in indices])
    y_batch = np.stack([x[i+1:i+1+seq_len] for i in indices])
    return torch.tensor(x_batch, dtype=torch.long, device=device), torch.tensor(y_batch, dtype=torch.long, device=device)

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
                    ) -> int:
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["iteration"]

