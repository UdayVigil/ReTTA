"""Miscellaneous utilities: logging, seeding, result saving."""

import os
import json
import logging
import random
import numpy as np
import torch


def set_seed(seed: int):
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logger(log_dir: str, name: str = 'retta') -> logging.Logger:
    """Configure a logger that writes to both console and a log file."""
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f'{name}.log')

    fmt = '%(asctime)s | %(levelname)s | %(message)s'
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(log_path)
        ]
    )
    return logging.getLogger(name)


def save_results(results: dict, save_dir: str, filename: str = 'results.json'):
    """Save results dictionary to JSON."""
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, filename)
    with open(path, 'w') as f:
        json.dump(results, f, indent=2)
    logging.getLogger('retta').info(f"Results saved to {path}")
