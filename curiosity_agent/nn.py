from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple
import numpy as np


@dataclass
class MLPConfig:
    layer_sizes: List[int]
    learning_rate: float = 1e-3


class MLP:
    def __init__(self, config: MLPConfig) -> None:
        self.config = config
        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []
        rng = np.random.default_rng()
        for in_size, out_size in zip(config.layer_sizes[:-1], config.layer_sizes[1:]):
            limit = np.sqrt(6.0 / (in_size + out_size))
            w = rng.uniform(-limit, limit, size=(in_size, out_size)).astype(np.float32)
            b = np.zeros((out_size,), dtype=np.float32)
            self.weights.append(w)
            self.biases.append(b)

    def _relu(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, x)

    def _relu_grad(self, x: np.ndarray) -> np.ndarray:
        return (x > 0).astype(np.float32)

    def forward(self, x: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        # Ensure float32 throughout to avoid upcasting
        a = x.astype(np.float32, copy=False)
        preacts: List[np.ndarray] = []
        activs: List[np.ndarray] = [a]
        for i in range(len(self.weights)):
            z = a @ self.weights[i] + self.biases[i]
            preacts.append(z)
            if i < len(self.weights) - 1:
                a = self._relu(z)
            else:
                a = z
            activs.append(a)
        return preacts, activs

    def predict(self, x: np.ndarray) -> np.ndarray:
        _, activs = self.forward(x.astype(np.float32, copy=False))
        return activs[-1].astype(np.float32, copy=False)

    def train_mse(self, x: np.ndarray, y: np.ndarray) -> float:
        # x: [B, in], y: [B, out]
        x = x.astype(np.float32, copy=False)
        y = y.astype(np.float32, copy=False)
        pre, acts = self.forward(x)
        pred = acts[-1]
        err = pred - y
        loss = float(np.mean(err * err))
        # Backprop
        grad = (2.0 / x.shape[0]) * err
        for i in reversed(range(len(self.weights))):
            a_prev = acts[i]
            dz = grad
            if i < len(self.weights) - 1:
                dz = dz * self._relu_grad(pre[i])
            dw = a_prev.T @ dz
            db = np.sum(dz, axis=0)
            grad = dz @ self.weights[i].T
            # SGD
            self.weights[i] -= self.config.learning_rate * dw
            self.biases[i] -= self.config.learning_rate * db
        return loss
