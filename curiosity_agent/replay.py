from __future__ import annotations

from dataclasses import dataclass, field
from typing import Deque, List, Tuple
from collections import deque
import random
import numpy as np

Transition = Tuple[tuple, int, float, tuple]


@dataclass
class PrioritizedReplay:
    capacity: int
    alpha: float = 0.6
    beta: float = 0.4
    beta_increment: float = 1e-4
    epsilon: float = 1e-5
    buffer: List[Transition] = field(default_factory=list)
    priorities: List[float] = field(default_factory=list)
    position: int = 0

    def add(self, transition: Transition, priority: float = None) -> None:
        max_prio = max(self.priorities, default=1.0)
        if priority is None:
            priority = max_prio
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
            self.priorities.append(priority)
        else:
            self.buffer[self.position] = transition
            self.priorities[self.position] = priority
            self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size: int) -> Tuple[List[Transition], np.ndarray, List[int]]:
        if len(self.buffer) == 0:
            return [], np.array([]), []
        prios = np.array(self.priorities, dtype=np.float32)
        probs = prios ** self.alpha
        total = probs.sum()
        if not np.isfinite(total) or total <= 0:
            # Fallback to uniform probabilities
            probs = np.ones_like(probs, dtype=np.float32)
            total = float(len(probs))
        probs = probs / total
        indices = np.random.choice(len(self.buffer), size=min(batch_size, len(self.buffer)), p=probs, replace=False)
        samples = [self.buffer[i] for i in indices]
        # Importance-sampling weights
        self.beta = min(1.0, self.beta + self.beta_increment)
        weights = (len(self.buffer) * probs[indices]) ** (-self.beta)
        weights = weights / weights.max()
        return samples, weights.astype(np.float32), indices.tolist()

    def update_priorities(self, indices: List[int], prios: np.ndarray) -> None:
        for idx, prio in zip(indices, prios):
            self.priorities[idx] = float(abs(prio) + self.epsilon)
