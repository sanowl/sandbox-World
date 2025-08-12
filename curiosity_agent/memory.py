from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple, List, Optional, Set
import math

from .types import GridPos


@dataclass(slots=True)
class KnowledgeMap:
    width: int
    height: int
    visit_counts: Dict[GridPos, int] = field(default_factory=dict)
    known_cells: Set[GridPos] = field(default_factory=set)
    _frontier_cache: List[GridPos] = field(default_factory=list, init=False, repr=False)
    _frontier_stale: bool = field(default=True, init=False, repr=False)

    def record_visit(self, position: GridPos) -> None:
        self.visit_counts[position] = self.visit_counts.get(position, 0) + 1
        self.known_cells.add(position)
        self._frontier_stale = True

    def get_novelty(self, position: GridPos) -> float:
        visits = self.visit_counts.get(position, 0)
        # Novelty decays with visit count; 1 on first visit, ~0 thereafter
        return 1.0 / math.sqrt(1 + visits)

    def coverage_ratio(self) -> float:
        # How much of the map has been visited at least once
        return len(self.known_cells) / float(self.width * self.height)

    def frontier_cells(self) -> List[GridPos]:
        # Frontier are known cells adjacent to unknown cells
        frontier: List[GridPos] = []
        for x, y in self.known_cells:
            for nx, ny in ((x+1, y), (x-1, y), (x, y+1), (x, y-1)):
                if 0 <= nx < self.width and 0 <= ny < self.height:
                    if (nx, ny) not in self.known_cells:
                        frontier.append((x, y))
                        break
        return frontier

    def frontier_cells_cached(self) -> List[GridPos]:
        if self._frontier_stale:
            self._frontier_cache = self.frontier_cells()
            self._frontier_stale = False
        return self._frontier_cache

    def nearest_frontier_direction(self, position: GridPos) -> Optional[Tuple[int, int]]:
        # Greedy direction towards the nearest frontier cell using Manhattan distance
        frontier = self.frontier_cells()
        if not frontier:
            return None
        px, py = position
        # Choose the frontier cell with minimum L1 distance
        fx, fy = min(frontier, key=lambda c: abs(c[0]-px) + abs(c[1]-py))
        dx = 0 if fx == px else (1 if fx > px else -1)
        dy = 0 if fy == py else (1 if fy > py else -1)
        # Prefer the axis with larger absolute distance
        if abs(fx - px) >= abs(fy - py):
            return (dx, 0)
        else:
            return (0, dy)
