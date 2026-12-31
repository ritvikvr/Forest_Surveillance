"""Module 2b: Robot State, Safety Margins, and Coverage Tracking."""

from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np


@dataclass
class RobotState:
    """Tracks robot pose, mode, battery, safety margins, and coverage."""
    x: int
    y: int
    energy_j: float
    max_energy_j: float
    mode: str = "GROUND"
    lockout_s: float = 0.0
    gnss_err_x: float = 0.0
    gnss_err_y: float = 0.0
    known_free: np.ndarray = None
    known_blocked: np.ndarray = None
    sensed_cells: np.ndarray = None
    visited: np.ndarray = None
    hops_chosen: int = 0
    failed_landings: int = 0
    rivers_crossed: int = 0
    distance_m: float = 0.0
    time_in_air_s: float = 0.0
    total_time_s: float = 0.0
    recharges: int = 0
    stranded: bool = False
    returned_safely: bool = False
    min_battery_margin_j: float = float("inf")
    path_history: List[Tuple[int, int, str]] = field(default_factory=list)

    @classmethod
    def init(cls, start_x: int, start_y: int, n: int, max_energy_j: float) -> "RobotState":
        state = cls(
            x=start_x,
            y=start_y,
            energy_j=max_energy_j,
            max_energy_j=max_energy_j,
            known_free=np.zeros((n, n), dtype=bool),
            known_blocked=np.zeros((n, n), dtype=bool),
            sensed_cells=np.zeros((n, n), dtype=bool),
            visited=np.zeros((n, n), dtype=bool),
        )
        state.known_free[start_y, start_x] = True
        state.sensed_cells[start_y, start_x] = True
        state.visited[start_y, start_x] = True
        state.path_history.append((start_x, start_y, "GROUND"))
        return state
