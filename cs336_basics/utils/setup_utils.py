import numpy as np
import torch

import logging
import os

from cs336_basics.utils.logging_utils import get_logger

def setup_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)



def setup_training(config: dict) -> logging.Logger:
    setup_seed(config.get("seed", 42))
    logger = get_logger(name = "training", 
                        log_path = config.get("log_path", "logs/training.log"),
                        level = logging.DEBUG)

    return logger