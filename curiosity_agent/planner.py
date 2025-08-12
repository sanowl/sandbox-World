from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Set, Tuple

from .types import GridPos


def get_neighbors(position: GridPos, width: int, height: int, walls: Set[GridPos]) -> List[GridPos]:
    x, y = position
    candidates = [(x, y - 1), (x, y + 1), (x - 1, y), (x + 1, y)]
    valid: List[GridPos] = []
    for nx, ny in candidates:
        if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in walls:
            valid.append((nx, ny))
    return valid


def bfs_shortest_path(
    start: GridPos,
    goals: Set[GridPos],
    width: int,
    height: int,
    walls: Set[GridPos],
) -> Optional[List[GridPos]]:
    if start in goals:
        return [start]
    frontier: deque[GridPos] = deque([start])
    came_from: Dict[GridPos, Optional[GridPos]] = {start: None}

    while frontier:
        current = frontier.popleft()
        for neighbor in get_neighbors(current, width, height, walls):
            if neighbor not in came_from:
                came_from[neighbor] = current
                if neighbor in goals:
                    # reconstruct path
                    path: List[GridPos] = [neighbor]
                    while path[-1] is not None and came_from[path[-1]] is not None:
                        path.append(came_from[path[-1]])
                    path.reverse()
                    return path
                frontier.append(neighbor)
    return None


def next_action_from_step(current: GridPos, next_step: GridPos) -> int:
    cx, cy = current
    nx, ny = next_step
    if nx == cx and ny == cy - 1:
        return 0  # up
    if nx == cx and ny == cy + 1:
        return 1  # down
    if nx == cx - 1 and ny == cy:
        return 2  # left
    if nx == cx + 1 and ny == cy:
        return 3  # right
    return 5  # wait as fallback


def plan_to_frontier(
    start: GridPos,
    known_cells: Set[GridPos],
    width: int,
    height: int,
    walls_list: List[GridPos],
) -> Tuple[Optional[int], List[GridPos]]:
    walls: Set[GridPos] = set(walls_list)
    # Frontier goals are known cells adjacent to unknown
    frontier_goals: Set[GridPos] = set()
    for x, y in known_cells:
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in known_cells and (nx, ny) not in walls:
                frontier_goals.add((x, y))

    if not frontier_goals:
        return None, []

    path = bfs_shortest_path(start, frontier_goals, width, height, walls)
    if not path or len(path) == 0:
        return None, []
    if path[0] == start and len(path) >= 2:
        action = next_action_from_step(start, path[1])
    elif path[0] != start:
        action = next_action_from_step(start, path[0])
    else:
        action = 5
    return action, path
