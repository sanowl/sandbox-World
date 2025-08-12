from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple, Hashable, List, Optional
import math
import random

StateKey = Tuple[Hashable, ...]
Action = int


@dataclass
class TabularPredictiveModel:
    """
    Simple frequency-based next-state predictor P(s'|s,a).
    Tracks counts and produces a categorical distribution; surprise is 1 - p(observed).
    """
    transition_counts: Dict[Tuple[StateKey, Action, StateKey], int] = field(default_factory=dict)
    sa_counts: Dict[Tuple[StateKey, Action], int] = field(default_factory=dict)

    def _state_to_key(self, state: Tuple[int, int, int, int]) -> StateKey:
        return state

    def predict_prob(self, state: Tuple[int, int, int, int], action: Action, next_state: Tuple[int, int, int, int]) -> float:
        s_key = self._state_to_key(state)
        sp_key = self._state_to_key(next_state)
        count = self.transition_counts.get((s_key, action, sp_key), 0)
        total = self.sa_counts.get((s_key, action), 0)
        if total == 0:
            # No knowledge yet; return tiny probability to avoid zero
            return 1e-9
        return max(1e-9, count / float(total))

    def update(self, state: Tuple[int, int, int, int], action: Action, next_state: Tuple[int, int, int, int]) -> float:
        s_key = self._state_to_key(state)
        sp_key = self._state_to_key(next_state)
        # Surprise before update
        p_before = self.predict_prob(state, action, next_state)
        # Update counts
        self.transition_counts[(s_key, action, sp_key)] = self.transition_counts.get((s_key, action, sp_key), 0) + 1
        self.sa_counts[(s_key, action)] = self.sa_counts.get((s_key, action), 0) + 1
        p_after = self.predict_prob(state, action, next_state)
        # Surprise as negative log-prob with epsilon clamp
        eps = 1e-9
        surprise = -math.log(max(p_before, eps))
        # Learning progress: reduction in surprise after the update (pre vs post)
        progress = max(0.0, (-math.log(max(p_after, eps))) - (-math.log(max(p_before, eps))))
        return surprise, progress

    def distribution(self, state: Tuple[int, int, int, int], action: Action) -> Dict[StateKey, float]:
        s_key = self._state_to_key(state)
        total = self.sa_counts.get((s_key, action), 0)
        dist: Dict[StateKey, float] = {}
        if total == 0:
            return dist
        for (sk, a, sp), c in self.transition_counts.items():
            if sk == s_key and a == action and c > 0:
                dist[sp] = c / float(total)
        return dist

    def sample_next(self, state: Tuple[int, int, int, int], action: Action) -> Optional[Tuple[int, int, int, int]]:
        dist = self.distribution(state, action)
        if not dist:
            return None
        items = list(dist.items())
        states, probs = zip(*items)
        r = random.random()
        acc = 0.0
        for sp, p in zip(states, probs):
            acc += p
            if r <= acc:
                # type: ignore[return-value]
                return sp  # already a StateKey tuple
        # Fallback
        return states[-1]  # type: ignore[return-value]
