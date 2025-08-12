from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .nn import MLP, MLPConfig


@dataclass
class DIAYNConfig:
    num_skills: int = 4
    learning_rate: float = 1e-3
    bonus_scale: float = 1.0


class DIAYNDiscriminator:
    def __init__(self, input_dim: int, config: DIAYNConfig) -> None:
        self.config = config
        self.net = MLP(MLPConfig([input_dim, 64, config.num_skills], learning_rate=config.learning_rate))
        # Running normalization for the bonus
        self.mean = 0.0
        self.var = 1.0
        self.momentum = 0.99

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        logits = logits.astype(np.float32, copy=False)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits, dtype=np.float32)
        denom = np.clip(exp.sum(axis=1, keepdims=True), 1e-9, None)
        return exp / denom

    def _update_running(self, x: float) -> None:
        self.mean = self.momentum * self.mean + (1 - self.momentum) * x
        diff = x - self.mean
        self.var = self.momentum * self.var + (1 - self.momentum) * (diff * diff)

    def bonus_and_train(self, state_vec: np.ndarray, skill_id: int) -> float:
        x = state_vec.astype(np.float32)[None, :]
        logits = self.net.predict(x)
        probs = self._softmax(logits)
        # Intrinsic bonus is log p(skill | state) - log(1/num_skills)
        p = float(np.clip(probs[0, skill_id], 1e-8, 1.0))
        logp = float(np.log(p))
        baseline = -np.log(self.config.num_skills)
        raw_bonus = logp - baseline

        # Train discriminator with cross-entropy target (approx via MSE on probs)
        target = np.zeros((1, self.config.num_skills), dtype=np.float32)
        target[0, skill_id] = 1.0
        self.net.train_mse(x, target)

        # Normalize
        self._update_running(raw_bonus)
        norm = (raw_bonus - self.mean) / max(1e-6, np.sqrt(self.var))
        return self.config.bonus_scale * float(norm)
