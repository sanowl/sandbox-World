from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import math

from .memory import KnowledgeMap
from .model import TabularPredictiveModel
from .rnd import RND


@dataclass
class CuriosityConfig:
    novelty_weight: float = 0.6
    frontier_weight: float = 0.4
    surprise_weight: float = 1.0
    learning_progress_weight: float = 0.5
    pattern_info_gain_weight: float = 0.3
    social_info_gain_weight: float = 0.2
    boredom_decay: float = 0.995  # how fast intrinsic reward decays with familiarity


class HierarchicalCuriosity:
    def __init__(self, config: CuriosityConfig):
        self.config = config
        self.running_boredom: float = 0.0
        # Weather transition counts for simple info gain
        self.weather_counts: Dict[Tuple[int, int], int] = {}
        self.weather_totals: Dict[int, int] = {}
        # Social (NPC) transition counts
        self.social_counts: Dict[Tuple[Tuple[int, int], Tuple[int, int]], int] = {}
        self.social_totals: Dict[Tuple[int, int], int] = {}
        # RND model for stronger novelty (state-based)
        # Input vector: [x_norm, y_norm, at_obj, weather_onehot(3)] = 6
        self.rnd = RND(input_dim=6, hidden=64, lr=1e-3)

    def _entropy(self, dist: Dict[int, float]) -> float:
        return -sum(p * math.log(max(p, 1e-9)) for p in dist.values() if p > 0)

    def _dist_from_counts(self, counts: Dict[int, int]) -> Dict[int, float]:
        total = sum(counts.values())
        if total == 0:
            return {k: 0.0 for k in counts.keys()}
        return {k: v / float(total) for k, v in counts.items()}

    def pattern_info_gain(self, prev_weather: int, weather: int) -> float:
        key = (prev_weather, weather)
        # Entropy before
        prev_row_counts = {w: c for (pw, w), c in self.weather_counts.items() if pw == prev_weather}
        prev_entropy = self._entropy(self._dist_from_counts(prev_row_counts)) if prev_row_counts else 0.0
        # Update
        self.weather_counts[key] = self.weather_counts.get(key, 0) + 1
        self.weather_totals[prev_weather] = self.weather_totals.get(prev_weather, 0) + 1
        # Entropy after
        new_row_counts = {w: c for (pw, w), c in self.weather_counts.items() if pw == prev_weather}
        new_entropy = self._entropy(self._dist_from_counts(new_row_counts))
        # Info gain is reduction in entropy
        return max(0.0, prev_entropy - new_entropy)

    def social_info_gain(self, prev_pos: Tuple[int, int], pos: Tuple[int, int]) -> float:
        key = (prev_pos, pos)
        prev_row_counts = {p: c for (pp, p), c in self.social_counts.items() if pp == prev_pos}
        prev_entropy = self._entropy(self._dist_from_counts(prev_row_counts)) if prev_row_counts else 0.0
        self.social_counts[key] = self.social_counts.get(key, 0) + 1
        
        self.social_totals[prev_pos] = self.social_totals.get(prev_pos, 0) + 1
        new_row_counts = {p: c for (pp, p), c in self.social_counts.items() if pp == prev_pos}
        new_entropy = self._entropy(self._dist_from_counts(new_row_counts))
        return max(0.0, prev_entropy - new_entropy)

    def compute(self,
                knowledge: KnowledgeMap,
                model: TabularPredictiveModel,
                state: Tuple[int, int, int, int],
                action: int,
                next_state: Tuple[int, int, int, int],
                prev_weather: int,
                npc_prev_positions: Tuple[Tuple[int, int], ...] | list[Tuple[int, int]]) -> Dict[str, float]:
        # Local curiosity: novelty
        novelty = knowledge.get_novelty((next_state[0], next_state[1]))
        # Frontier exploration bonus: encourage moving along edge of known/unknown
        frontier_bonus = 1.0 if (next_state[0], next_state[1]) in knowledge.frontier_cells() else 0.0
        # Surprise and learning progress from predictive model
        surprise, learning_progress = model.update(state, action, next_state)
        # Pattern curiosity: info gain from weather transitions
        info_gain_pattern = self.pattern_info_gain(prev_weather, next_state[2])
        # Social curiosity: aggregate info gain from all NPCs' last positions
        if isinstance(npc_prev_positions, tuple) and len(npc_prev_positions) == 2 and isinstance(npc_prev_positions[0], int):
            npc_list = [npc_prev_positions]  # backward-compat single tuple
        else:
            npc_list = list(npc_prev_positions)  # type: ignore[arg-type]
        if len(npc_list) == 0:
            info_gain_social = 0.0
        else:
            info_gain_social = sum(
                self.social_info_gain(prev_pos, (next_state[0], next_state[1])) for prev_pos in npc_list
            ) / float(len(npc_list))

        # RND intrinsic bonus (normalized prediction error)
        # Build normalized feature: x,y normalized by a notional width/height from KnowledgeMap
        width = knowledge.width
        height = knowledge.height
        x, y, w, at_obj = next_state
        x_norm = x / max(1, width - 1)
        y_norm = y / max(1, height - 1)
        w_onehot = [1.0 if i == w else 0.0 for i in range(3)]
        rnd_vec = [x_norm, y_norm, float(at_obj)] + w_onehot
        rnd_bonus = self.rnd.compute_bonus(__import__('numpy').array(rnd_vec, dtype=float), train=True)

        intrinsic = (
            self.config.novelty_weight * novelty +
            self.config.frontier_weight * frontier_bonus +
            self.config.surprise_weight * surprise +
            self.config.learning_progress_weight * learning_progress +
            self.config.pattern_info_gain_weight * info_gain_pattern +
            self.config.social_info_gain_weight * info_gain_social +
            0.5 * float(rnd_bonus)
        )

        # Boredom accumulates when intrinsic reward is low; otherwise decays
        self.running_boredom = (
            self.config.boredom_decay * self.running_boredom +
            (1.0 - self.config.boredom_decay) * max(0.0, 1.0 - intrinsic)
        )

        return {
            "novelty": novelty,
            "frontier": frontier_bonus,
            "surprise": surprise,
            "learning_progress": learning_progress,
            "pattern_info_gain": info_gain_pattern,
            "social_info_gain": info_gain_social,
            "rnd": float(rnd_bonus),
            "intrinsic": intrinsic,
            "boredom": self.running_boredom,
        }
