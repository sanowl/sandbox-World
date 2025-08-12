from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .nn import MLP, MLPConfig


@dataclass
class RunningNorm:
    mean: float = 0.0
    var: float = 1.0
    momentum: float = 0.99

    def update(self, x: float) -> None:
        # Unbiased Welford-like EMA
        self.mean = self.momentum * self.mean + (1 - self.momentum) * x
        diff = x - self.mean
        self.var = self.momentum * self.var + (1 - self.momentum) * (diff * diff)

    def normalize(self, x: float, eps: float = 1e-8) -> float:
        return (x - self.mean) / max(np.sqrt(self.var), eps)


class RND:
    def __init__(self, input_dim: int, hidden: int = 32, lr: float = 1e-3) -> None:
        self.target = MLP(MLPConfig([input_dim, hidden, hidden]))
        self.predictor = MLP(MLPConfig([input_dim, hidden, hidden], learning_rate=lr))
        # Freeze target by not training it
        self.running = RunningNorm()

    def compute_bonus(self, x: np.ndarray, train: bool = True) -> float:
        # x: shape [input_dim]
        x = x.astype(np.float32, copy=False)[None, :]
        with np.errstate(all='ignore'):
            t = self.target.predict(x)
            p = self.predictor.predict(x)
            err = t - p
            mse = float(np.mean(err * err))
        if train:
            self.predictor.train_mse(x, t)
        self.running.update(mse)
        return self.running.normalize(mse)
