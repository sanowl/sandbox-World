from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple, Optional, List
import random

from .memory import KnowledgeMap
from .planner import plan_to_frontier
from .nn import MLP, MLPConfig
from .replay import PrioritizedReplay
from .utils import encode_state
from .diayn import DIAYNDiscriminator, DIAYNConfig
from .config import (
    MLP_HIDDEN_SIZES,
    Q_LEARNING_RATE,
    NUM_SKILLS,
    REPLAY_CAPACITY,
    BATCH_SIZE,
    AGENT_EPSILON,
    AGENT_EPSILON_MIN,
    AGENT_EPSILON_DECAY,
    AGENT_GAMMA,
)
from .types import State


@dataclass(slots=True)
class Agent:
    epsilon: float = AGENT_EPSILON  # Exploration probability
    alpha: float = 0.2    # Tabular learning rate (fallback)
    gamma: float = AGENT_GAMMA   # Discount factor
    use_planner: bool = True
    last_state: Optional[State] = None
    last_action: Optional[int] = None
    q_values: Dict[Tuple[Tuple[int, int, int, int], int], float] = field(default_factory=dict)
    planned_path: List[Tuple[int, int]] = field(default_factory=list)
    use_nn_q: bool = True
    replay_capacity: int = REPLAY_CAPACITY
    batch_size: int = BATCH_SIZE
    lr: float = Q_LEARNING_RATE
    num_skills: int = NUM_SKILLS

    def __post_init__(self) -> None:
        # NN input: [x_norm, y_norm, at_obj, weather_onehot(3)] => 6 dims
        input_dim = 6
        output_dim = 6  # 6 actions
        self.q_net = MLP(MLPConfig([input_dim, *MLP_HIDDEN_SIZES, output_dim], learning_rate=self.lr))
        self.replay = PrioritizedReplay(self.replay_capacity)
        self.step_count: int = 0
        self.epsilon_min: float = AGENT_EPSILON_MIN
        self.epsilon_decay: float = AGENT_EPSILON_DECAY  # per-step decay
        # DIAYN discriminator for skills
        self.skill_id: int = 0
        self.skill_disc = DIAYNDiscriminator(input_dim=input_dim, config=DIAYNConfig(num_skills=self.num_skills))

    def _q(self, state: Tuple[int, int, int, int], action: int) -> float:
        return self.q_values.get((state, action), 0.0)

    def _best_action(self, state: Tuple[int, int, int, int]) -> int:
        # Evaluate all 6 actions
        best_a, best_q = 0, -1e9
        for a in range(6):
            q = self._q(state, a)
            if q > best_q:
                best_q, best_a = q, a
        return best_a

    def select_action(
        self,
        knowledge: KnowledgeMap,
        position: Tuple[int, int],
        state: Tuple[int, int, int, int],
        width: int,
        height: int,
        walls: list[Tuple[int, int]],
    ) -> int:
        # Planner proposes a directed move to nearest frontier
        if self.use_planner and not self.planned_path:
            action_plan, path = plan_to_frontier(position, knowledge.known_cells, width, height, walls)
            if action_plan is not None and path:
                self.planned_path = path

        # Epsilon-greedy over Q, with planner hint when available
        if random.random() < self.epsilon:
            return random.randint(0, 5)
        if self.use_planner and self.planned_path:
            # Follow next step of the plan if it makes sense
            if len(self.planned_path) >= 2 and self.planned_path[0] == position:
                next_step = self.planned_path[1]
                # Convert to action
                ax, ay = position
                nx, ny = next_step
                if nx == ax and ny == ay - 1:
                    return 0
                if nx == ax and ny == ay + 1:
                    return 1
                if nx == ax - 1 and ny == ay:
                    return 2
                if nx == ax + 1 and ny == ay:
                    return 3
        # Otherwise exploit Q-values
        if self.use_nn_q:
            s_vec = encode_state(state, width, height)[None, :]
            q = self.q_net.predict(s_vec)
            return int(q.argmax(axis=1)[0])
        else:
            return self._best_action(state)

    def observe(self,
                prev_state: Tuple[int, int, int, int],
                action: int,
                intrinsic_reward: float,
                next_state: Tuple[int, int, int, int],
                width: int = 20,
                height: int = 14) -> None:
        # Add DIAYN skill bonus
        s_vec = encode_state(next_state, width, height)
        skill_bonus = self.skill_disc.bonus_and_train(s_vec, self.skill_id)
        total_reward = float(intrinsic_reward) + 0.1 * float(skill_bonus)

        # Store transition for NN Q-learning
        self.replay.add((prev_state, action, total_reward, next_state))
        self.step_count += 1
        # Epsilon scheduling
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        # Periodic training
        self._train_q_network(width, height)

        # If we deviated from plan or reached waypoint, trim plan
        if self.planned_path:
            pos = (next_state[0], next_state[1])
            if self.planned_path[0] != pos and len(self.planned_path) >= 2 and self.planned_path[1] == pos:
                self.planned_path = self.planned_path[1:]
            elif self.planned_path[0] != pos:
                # Lost the plan due to obstacle or randomness
                self.planned_path = []

        # Periodically switch skills to encourage diversity
        if self.step_count % 200 == 0:
            self.skill_id = (self.skill_id + 1) % self.num_skills

    def _train_q_network(self, width: int, height: int) -> None:
        samples, weights, indices = self.replay.sample(self.batch_size)
        if not samples:
            return
        import numpy as np
        states = np.stack([encode_state(s, width, height) for (s, _, _, _) in samples]).astype(np.float32)
        actions = np.array([a for (_, a, _, _) in samples], dtype=np.int64)
        rewards = np.array([r for (_, _, r, _) in samples], dtype=np.float32)
        next_states = np.stack([encode_state(sp, width, height) for (_, _, _, sp) in samples]).astype(np.float32)

        q_next = self.q_net.predict(next_states)
        target_values = rewards + self.gamma * q_next.max(axis=1)
        q_current = self.q_net.predict(states)
        td_errors = target_values - q_current[np.arange(q_current.shape[0]), actions]

        # Build supervised targets
        targets = q_current.copy()
        targets[np.arange(q_current.shape[0]), actions] = target_values

        loss = self.q_net.train_mse(states, targets)
        # Update priorities based on absolute TD error
        self.replay.update_priorities(indices, np.abs(td_errors))
