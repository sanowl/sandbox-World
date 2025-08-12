from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple, List, Dict, Optional, Set
import random

from .types import GridPos, Weather


@dataclass(slots=True)
class WeatherSystem:
    states: List[int] = field(default_factory=lambda: [int(Weather.SUNNY), int(Weather.CLOUDY), int(Weather.RAINY)])
    transition: Dict[int, List[float]] = field(default_factory=lambda: {
        int(Weather.SUNNY): [0.7, 0.2, 0.1],
        int(Weather.CLOUDY): [0.2, 0.6, 0.2],
        int(Weather.RAINY): [0.1, 0.3, 0.6],
    })
    current: int = int(Weather.SUNNY)

    def step(self) -> int:
        probs = self.transition[self.current]
        r = random.random()
        acc = 0.0
        for i, p in enumerate(probs):
            acc += p
            if r <= acc:
                self.current = self.states[i]
                break
        return self.current


@dataclass(slots=True)
class NPC:
    position: GridPos

    def step(self, width: int, height: int, walls: List[GridPos]) -> GridPos:
        # Simple random walk avoiding walls and map edges
        x, y = self.position
        candidates = [(x+1, y), (x-1, y), (x, y+1), (x, y-1), (x, y)]
        random.shuffle(candidates)
        for nx, ny in candidates:
            if 0 <= nx < width and 0 <= ny < height and (nx, ny) not in walls:
                self.position = (nx, ny)
                break
        return self.position


@dataclass(slots=True)
class GridWorld:
    width: int
    height: int
    agent_pos: GridPos = (1, 1)
    weather: WeatherSystem = field(default_factory=WeatherSystem)
    npcs: List[NPC] = field(default_factory=lambda: [NPC(position=(3, 3)), NPC(position=(5, 5))])
    walls: List[GridPos] = field(default_factory=list)
    rooms: List[Tuple[int, int, int, int]] = field(default_factory=list)  # list of rectangular rooms
    door_positions: List[GridPos] = field(default_factory=list)  # one door per room leading to next
    unlocked_doors: int = 0
    indoor_region: Tuple[int, int, int, int] = (0, 0, 6, 6)  # Backward-compat: first room
    objects: Dict[GridPos, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._build_multi_room_map()

    def _add_room_with_door(self, rect: Tuple[int, int, int, int], add_door: bool = True) -> None:
        x1, y1, x2, y2 = rect
        # Walls around room, leave right-wall door gap to be added as a closed door tile
        for x in range(x1, x2 + 1):
            for y in (y1, y2):
                self.walls.append((x, y))
        for y in range(y1, y2 + 1):
            for x in (x1, x2):
                self.walls.append((x, y))
        if add_door:
            door = (x2, (y1 + y2) // 2)
            # Door starts closed (i.e., treat as wall); we will remove it when unlocking
            if door in self.walls:
                self.walls.remove(door)
            self.door_positions.append(door)
            # Put a blocking door tile
            self.walls.append(door)

    def _build_multi_room_map(self) -> None:
        # Perimeter
        for x in range(self.width):
            self.walls.append((x, 0))
            self.walls.append((x, self.height - 1))
        for y in range(self.height):
            self.walls.append((0, y))
            self.walls.append((self.width - 1, y))

        # Define up to three rooms if space allows
        room_height = min(6, self.height - 4)
        y1, y2 = 1, 1 + room_height
        room_w = 6
        x_starts = [1, 9, 17]
        self.rooms = []
        for xi in x_starts:
            if xi + room_w < self.width - 1:
                rect = (xi, y1, xi + room_w, y2)
                self.rooms.append(rect)

        if not self.rooms:
            # Fallback single room
            self.rooms = [self.indoor_region]

        # Add rooms and doors between them
        self.door_positions = []
        for idx, rect in enumerate(self.rooms):
            self._add_room_with_door(rect, add_door=(idx < len(self.rooms) - 1))

        # Backward-compat: set indoor_region to first room
        self.indoor_region = self.rooms[0]

        # Place a couple of objects inside first room
        self.objects[(self.indoor_region[0] + 1, self.indoor_region[1] + 1)] = "switch"
        self.objects[(self.indoor_region[0] + 3, self.indoor_region[1] + 3)] = "switch"

    def unlock_next_area(self) -> None:
        if self.unlocked_doors < len(self.door_positions):
            door = self.door_positions[self.unlocked_doors]
            # Remove door from walls
            self.walls = [w for w in self.walls if w != door]
            self.unlocked_doors += 1

    def reset(self) -> Tuple[int, int, int, int]:
        self.agent_pos = (1, 1)
        self.weather.current = 0
        for i, npc in enumerate(self.npcs):
            npc.position = (3 + 2 * i, 3)
        return self._observation()

    def _observation(self) -> Tuple[int, int, int, int]:
        # Observation is (agent_x, agent_y, weather, at_object)
        at_obj = 1 if self.agent_pos in self.objects else 0
        return (self.agent_pos[0], self.agent_pos[1], self.weather.current, at_obj)

    def step(self, action: int) -> Tuple[Tuple[int, int, int, int], Dict[str, int]]:
        # Actions: 0=up,1=down,2=left,3=right,4=interact,5=wait
        x, y = self.agent_pos
        prev_weather = self.weather.current
        npc_prev_positions = [npc.position for npc in self.npcs]

        if action == 0:
            nx, ny = x, y - 1
        elif action == 1:
            nx, ny = x, y + 1
        elif action == 2:
            nx, ny = x - 1, y
        elif action == 3:
            nx, ny = x + 1, y
        elif action == 4:
            nx, ny = x, y  # interact does not move
        else:
            nx, ny = x, y

        # Prevent walking into walls
        if (nx, ny) not in self.walls and 0 <= nx < self.width and 0 <= ny < self.height:
            self.agent_pos = (nx, ny)

        # Interact toggles a switch if present
        if action == 4 and self.agent_pos in self.objects and self.objects[self.agent_pos] == "switch":
            # Toggle between switch and used_switch to simulate change
            self.objects[self.agent_pos] = "used_switch" if random.random() < 0.5 else "switch"

        # Environment dynamics
        new_weather = self.weather.step()
        for npc in self.npcs:
            npc.step(self.width, self.height, self.walls)

        obs = self._observation()
        info = {
            "prev_weather": prev_weather,
            "npc_prev": npc_prev_positions,
            "weather": new_weather,
        }
        return obs, info
