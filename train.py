from __future__ import annotations

import random
import time
from typing import Tuple

import numpy as np

from curiosity_agent.world import GridWorld
from curiosity_agent.memory import KnowledgeMap
from curiosity_agent.model import TabularPredictiveModel
from curiosity_agent.curiosity import HierarchicalCuriosity, CuriosityConfig
from curiosity_agent.agent import Agent
from curiosity_agent.utils import encode_state, seed_everything
from curiosity_agent.logging import CSVLogger


def run_demo(steps: int = 1000, seed: int = 42, log_path: str | None = None) -> None:
    seed_everything(seed)

    env = GridWorld(width=14, height=10)
    knowledge = KnowledgeMap(width=env.width, height=env.height)
    model = TabularPredictiveModel()
    curiosity = HierarchicalCuriosity(CuriosityConfig())
    agent = Agent(epsilon=0.05, alpha=0.2, gamma=0.95, use_planner=True)

    state = env.reset()
    knowledge.record_visit((state[0], state[1]))

    avg_intrinsic = 0.0
    logger = CSVLogger(log_path) if log_path else None

    for t in range(1, steps + 1):
        position = (state[0], state[1])
        action = agent.select_action(
            knowledge=knowledge,
            position=position,
            state=state,
            width=env.width,
            height=env.height,
            walls=env.walls,
        )
        next_state, info = env.step(action)

        metrics = curiosity.compute(
            knowledge=knowledge,
            model=model,
            state=state,
            action=action,
            next_state=next_state,
            prev_weather=info["prev_weather"],
            npc_prev_positions=info["npc_prev"],
        )
        knowledge.record_visit((next_state[0], next_state[1]))
        # Q-learning update with intrinsic reward
        agent.observe(prev_state=state, action=action, intrinsic_reward=metrics["intrinsic"], next_state=next_state,
                      width=env.width, height=env.height)
        state = next_state
        # Progressive complexity: when boredom is high and indoor coverage is high, open the door
        indoor_x1, indoor_y1, indoor_x2, indoor_y2 = env.indoor_region
        indoor_cells = (indoor_x2 - indoor_x1 + 1) * (indoor_y2 - indoor_y1 + 1)
        visited_indoors = sum(
            1 for (x, y) in knowledge.known_cells
            if indoor_x1 <= x <= indoor_x2 and indoor_y1 <= y <= indoor_y2
        )
        indoor_coverage = visited_indoors / float(indoor_cells)
        # Unlock next room progressively based on coverage and boredom
        if indoor_coverage > 0.7 and metrics["boredom"] > 0.5:
            env.unlock_next_area()

        # Track smoothed intrinsic reward
        avg_intrinsic = 0.98 * avg_intrinsic + 0.02 * metrics["intrinsic"]

        if logger:
            logger.write(
                t=t,
                x=state[0],
                y=state[1],
                weather=state[2],
                intrinsic=metrics['intrinsic'],
                avg_intrinsic=avg_intrinsic,
                novelty=metrics['novelty'],
                frontier=metrics['frontier'],
                surprise=metrics['surprise'],
                rnd=metrics.get('rnd', 0.0),
                boredom=metrics['boredom'],
                coverage=knowledge.coverage_ratio(),
            )

        if t % 50 == 0:
            print(
                f"t={t:4d} pos=({state[0]:2d},{state[1]:2d}) weather={state[2]} "
                f"intrinsic={metrics['intrinsic']:.3f} avg={avg_intrinsic:.3f} "
                f"novelty={metrics['novelty']:.3f} frontier={metrics['frontier']:.2f} "
                f"surprise={metrics['surprise']:.3f} RND={metrics.get('rnd',0):.3f} boredom={metrics['boredom']:.3f} "
                f"doors_unlocked={env.unlocked_doors}/{len(env.door_positions)} coverage={knowledge.coverage_ratio():.2f}"
            )

    print("\nDone. Final coverage:", knowledge.coverage_ratio())
    if logger:
        logger.close()


if __name__ == "__main__":
    run_demo(steps=600)
