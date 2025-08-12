from __future__ import annotations

import os
import random
import sys
from dataclasses import dataclass
from typing import Tuple

import pygame
import numpy as np

from curiosity_agent.world import GridWorld
from curiosity_agent.memory import KnowledgeMap
from curiosity_agent.model import TabularPredictiveModel
from curiosity_agent.curiosity import HierarchicalCuriosity, CuriosityConfig
from curiosity_agent.agent import Agent
from curiosity_agent.utils import seed_everything


@dataclass
class SimConfig:
    tile_size: int = 40
    margin: int = 8
    fps: int = 30
    step_per_second: float = 10.0


class PygameSim:
    def __init__(self, seed: int = 42) -> None:
        seed_everything(seed)

        self.env = GridWorld(width=20, height=14)
        self.knowledge = KnowledgeMap(width=self.env.width, height=self.env.height)
        self.model = TabularPredictiveModel()
        self.curiosity = HierarchicalCuriosity(CuriosityConfig())
        self.agent = Agent(epsilon=0.05, alpha=0.2, gamma=0.95, use_planner=True)

        self.state = self.env.reset()
        self.knowledge.record_visit((self.state[0], self.state[1]))

        self.config = SimConfig()
        self.running = True
        self.paused = False
        self.step_accumulator = 0.0
        self.avg_intrinsic = 0.0
        self.show_frontier = True

        pygame.init()
        pygame.display.set_caption("Curiosity Agent - Live Simulation")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("monospace", 16)
        self.small_font = pygame.font.SysFont("monospace", 14)

        width_px = self.env.width * self.config.tile_size + 2 * self.config.margin
        height_px = self.env.height * self.config.tile_size + 2 * self.config.margin + 140
        self.screen = pygame.display.set_mode((width_px, height_px))

    def reset(self) -> None:
        self.state = self.env.reset()
        self.knowledge = KnowledgeMap(width=self.env.width, height=self.env.height)
        self.model = TabularPredictiveModel()
        self.curiosity = HierarchicalCuriosity(CuriosityConfig())
        self.agent = Agent(epsilon=0.05, alpha=0.2, gamma=0.95, use_planner=True)
        self.avg_intrinsic = 0.0
        self.knowledge.record_visit((self.state[0], self.state[1]))

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key == pygame.K_SPACE:
                    self.paused = not self.paused
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS):
                    self.config.step_per_second = min(60.0, self.config.step_per_second + 1.0)
                elif event.key in (pygame.K_MINUS, pygame.K_UNDERSCORE):
                    self.config.step_per_second = max(0.5, self.config.step_per_second - 1.0)
                elif event.key == pygame.K_r:
                    self.reset()
                elif event.key == pygame.K_f:
                    self.show_frontier = not self.show_frontier
                elif event.key == pygame.K_RIGHT:
                    self._simulation_step()

    def _simulation_step(self) -> None:
        position = (self.state[0], self.state[1])
        action = self.agent.select_action(
            knowledge=self.knowledge,
            position=position,
            state=self.state,
            width=self.env.width,
            height=self.env.height,
            walls=self.env.walls,
        )
        next_state, info = self.env.step(action)
        metrics = self.curiosity.compute(
            knowledge=self.knowledge,
            model=self.model,
            state=self.state,
            action=action,
            next_state=next_state,
            prev_weather=info["prev_weather"],
            npc_prev_positions=info["npc_prev"],
        )
        self.knowledge.record_visit((next_state[0], next_state[1]))
        self.agent.observe(prev_state=self.state, action=action, intrinsic_reward=metrics["intrinsic"], next_state=next_state)
        self.state = next_state
        self.avg_intrinsic = 0.98 * self.avg_intrinsic + 0.02 * metrics["intrinsic"]

        # Progressive complexity trigger
        indoor_x1, indoor_y1, indoor_x2, indoor_y2 = self.env.indoor_region
        indoor_cells = (indoor_x2 - indoor_x1 + 1) * (indoor_y2 - indoor_y1 + 1)
        visited_indoors = sum(
            1 for (x, y) in self.knowledge.known_cells
            if indoor_x1 <= x <= indoor_x2 and indoor_y1 <= y <= indoor_y2
        )
        indoor_coverage = visited_indoors / float(indoor_cells)
        if indoor_coverage > 0.7 and metrics["boredom"] > 0.5:
            self.env.unlock_next_area()

        self._last_metrics = metrics

        # Keep last planned path for drawing
        self._last_plan = list(self.agent.planned_path)

    def draw(self) -> None:
        self.screen.fill((25, 25, 30))
        ts = self.config.tile_size
        m = self.config.margin

        # Grid background and known/unknown shading
        for y in range(self.env.height):
            for x in range(self.env.width):
                rect = pygame.Rect(m + x * ts, m + y * ts, ts - 1, ts - 1)
                base = (45, 45, 55)
                if (x, y) in self.knowledge.known_cells:
                    visits = self.knowledge.visit_counts.get((x, y), 0)
                    k = max(0, 200 - min(180, visits * 15))
                    color = (55 + k // 6, 55 + k // 6, 70 + k // 4)
                else:
                    color = base
                pygame.draw.rect(self.screen, color, rect)

        # Walls
        for (x, y) in self.env.walls:
            rect = pygame.Rect(m + x * ts, m + y * ts, ts - 1, ts - 1)
            pygame.draw.rect(self.screen, (100, 100, 110), rect)

        # Objects
        for (x, y), name in self.env.objects.items():
            rect = pygame.Rect(m + x * ts + 6, m + y * ts + 6, ts - 12, ts - 12)
            color = (230, 200, 60) if name == "switch" else (150, 120, 30)
            pygame.draw.rect(self.screen, color, rect, border_radius=6)

        # Frontier overlay
        if self.show_frontier:
            for (fx, fy) in self.knowledge.frontier_cells_cached():
                rect = pygame.Rect(m + fx * ts + 10, m + fy * ts + 10, ts - 20, ts - 20)
                pygame.draw.rect(self.screen, (80, 200, 255), rect, width=2, border_radius=4)

        # NPCs
        for npc in self.env.npcs:
            nx, ny = npc.position
            rect = pygame.Rect(m + nx * ts + 6, m + ny * ts + 6, ts - 12, ts - 12)
            pygame.draw.rect(self.screen, (255, 120, 120), rect, border_radius=8)

        # Planned path overlay
        if hasattr(self, "_last_plan") and len(self._last_plan) >= 2:
            for px, py in self._last_plan[1:]:
                r = pygame.Rect(m + px * ts + ts // 3, m + py * ts + ts // 3, ts // 3, ts // 3)
                pygame.draw.rect(self.screen, (80, 255, 150), r, width=2, border_radius=3)

        # Agent
        ax, ay = self.env.agent_pos
        agent_rect = pygame.Rect(m + ax * ts + 4, m + ay * ts + 4, ts - 8, ts - 8)
        pygame.draw.rect(self.screen, (120, 220, 120), agent_rect, border_radius=10)

        # Weather bar
        weather = self.state[2]
        wx = m
        wy = self.env.height * ts + m + 6
        bar_rect = pygame.Rect(wx, wy, self.env.width * ts, 16)
        pygame.draw.rect(self.screen, (35, 35, 45), bar_rect)
        colors = {0: (250, 220, 90), 1: (150, 180, 210), 2: (90, 120, 210)}
        pygame.draw.rect(self.screen, colors.get(weather, (200, 200, 200)), bar_rect)
        label = self.font.render(f"Weather: {weather}", True, (15, 15, 20))
        self.screen.blit(label, (wx + 6, wy - 18))

        # Metrics panel
        mx = m
        my = self.env.height * ts + m + 34
        lines = []
        if hasattr(self, "_last_metrics"):
            lm = self._last_metrics
            lines = [
                f"intrinsic={lm['intrinsic']:.3f} avg={self.avg_intrinsic:.3f}",
                f"novelty={lm['novelty']:.3f} frontier={lm['frontier']:.2f}",
                f"surprise={lm['surprise']:.3f} progress={lm['learning_progress']:.3f}",
                f"patternIG={lm['pattern_info_gain']:.3f} socialIG={lm['social_info_gain']:.3f} RND={lm.get('rnd',0):.3f}",
                f"boredom={lm['boredom']:.3f} doors={self.env.unlocked_doors}/{len(self.env.door_positions)}",
                f"coverage={self.knowledge.coverage_ratio():.2f}",
            ]
        else:
            lines = ["Press Space to start"]

        # Panel background
        panel_rect = pygame.Rect(mx, my - 6, self.env.width * ts, 110)
        pygame.draw.rect(self.screen, (32, 32, 40), panel_rect)
        pygame.draw.rect(self.screen, (70, 70, 90), panel_rect, width=1)

        for i, txt in enumerate(lines):
            surf = self.small_font.render(txt, True, (220, 220, 230))
            self.screen.blit(surf, (mx + 8, my + i * 18))

        # Help
        help_text = "[Space] pause | [->] step | [+/-] speed | [R] reset | [F] frontier | [ESC] quit"
        help_surf = self.small_font.render(help_text, True, (180, 180, 190))
        self.screen.blit(help_surf, (mx + 8, my + 92))

        pygame.display.flip()

    def run(self) -> None:
        while self.running:
            dt = self.clock.tick(self.config.fps) / 1000.0
            self.handle_events()

            if not self.paused:
                self.step_accumulator += self.config.step_per_second * dt
                steps_this_frame = 0
                while self.step_accumulator >= 1.0 and steps_this_frame < 5:
                    self._simulation_step()
                    self.step_accumulator -= 1.0
                    steps_this_frame += 1

            self.draw()

        pygame.quit()


if __name__ == "__main__":
    # Allow running without display on headless systems if needed
    if os.environ.get("SDL_VIDEODRIVER") == "dummy":
        print("Running with dummy video driver. No window will be shown.")
    PygameSim().run()
