from __future__ import annotations

from typing import Tuple
import numpy as np
import random
import os


def encode_state(state: Tuple[int, int, int, int], width: int, height: int) -> np.ndarray:
    x, y, weather, at_obj = state
    x_norm = x / max(1, width - 1)
    y_norm = y / max(1, height - 1)
    w_onehot = np.zeros(3, dtype=np.float32)
    if 0 <= weather < 3:
        w_onehot[weather] = 1.0
    vec = np.array([x_norm, y_norm, float(at_obj)], dtype=np.float32)
    return np.concatenate([vec, w_onehot], axis=0)


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and environment for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
