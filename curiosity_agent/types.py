from __future__ import annotations

from enum import IntEnum
from typing import Tuple, TypeAlias
from numpy.typing import NDArray
import numpy as np

GridPos: TypeAlias = Tuple[int, int]
State: TypeAlias = Tuple[int, int, int, int]
StateVec: TypeAlias = NDArray[np.float32]


class Action(IntEnum):
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3
    INTERACT = 4
    WAIT = 5


class Weather(IntEnum):
    SUNNY = 0
    CLOUDY = 1
    RAINY = 2
