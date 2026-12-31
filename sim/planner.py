"""Module 2c: Energy-Weighted A* and Mode-Switching Planners (with Oracle & Ablations)."""

import heapq
import math
from typing import List, Optional, Tuple
import numpy as np

from sim.energy import EnergyModel
from sim.robot import RobotState
from sim.world import ForestWorld


def astar_ground_energy(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    world: ForestWorld,
    energy: EnergyModel,
    blocked_mask: np.ndarray,
    max_expansions: int = 15000,
) -> Tuple[Optional[List[Tuple[int, int]]], float]:
    """Find minimum-energy ground path from start to goal. Returns (path, cost_j)."""
    if start == goal:
        return [start], 0.0
    if blocked_mask[goal[1], goal[0]]:
        return None, float("inf")

    n = world.n
    cell_m = world.cell_m
    min_p_per_m = (energy.p_flat_w + energy.p_base_w) / energy.v_ground_max_mps

    pq = [(0.0, 0.0, start[0], start[1])]
    came_from = {}
    g_score = {start: 0.0}
    expansions = 0

    while pq and expansions < max_expansions:
        _, g, x, y = heapq.heappop(pq)
        if (x, y) == goal:
            path = [(x, y)]
            cur = (x, y)
            while cur in came_from:
                cur = came_from[cur]
                path.append(cur)
            path.reverse()
            return path, g

        if g > g_score.get((x, y), float("inf")):
            continue
        expansions += 1

        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if not (0 <= nx < n and 0 <= ny < n) or blocked_mask[ny, nx]:
                    continue
                dist_m = cell_m * (1.41421356 if (dx != 0 and dy != 0) else 1.0)
                v = energy.ground_speed(float(world.roughness[ny, nx]))
                p = energy.ground_power(float(world.slope[ny, nx]), float(world.roughness[ny, nx]))
                step_e = p * (dist_m / v)
                ng = g + step_e
                if ng < g_score.get((nx, ny), float("inf")):
                    g_score[(nx, ny)] = ng
                    came_from[(nx, ny)] = (x, y)
                    h = math.hypot(goal[0] - nx, goal[1] - ny) * cell_m * min_p_per_m
                    heapq.heappush(pq, (ng + h, ng, nx, ny))

    return None, float("inf")


def find_best_landing_zone(
    pos: Tuple[int, int],
    goal: Tuple[int, int],
    world: ForestWorld,
    max_hop_m: float = 60.0,
) -> Optional[Tuple[int, int]]:
    """Find valid landing zone within max_hop_m that makes progress toward goal."""
    max_cells = int(max_hop_m / world.cell_m)
    x0, y0 = pos
    cur_dist = math.hypot(goal[0] - x0, goal[1] - y0)
    best_lz = None
    best_dist = cur_dist

    y_min = max(0, y0 - max_cells)
    y_max = min(world.n, y0 + max_cells + 1)
    x_min = max(0, x0 - max_cells)
    x_max = min(world.n, x0 + max_cells + 1)

    ys, xs = np.where(world.landing_mask[y_min:y_max, x_min:x_max])
    for ry, rx in zip(ys, xs):
        lx, ly = x_min + int(rx), y_min + int(ry)
        hop_d = math.hypot(lx - x0, ly - y0)
        if 2.0 <= hop_d <= max_cells:
            d_goal = math.hypot(goal[0] - lx, goal[1] - ly)
            if d_goal < best_dist:
                best_dist = d_goal
                best_lz = (lx, ly)
    return best_lz


def compute_return_energy(
    pos: Tuple[int, int],
    world: ForestWorld,
    energy: EnergyModel,
    blocked: np.ndarray,
    gnss_safety_factor: float = 1.1,
) -> float:
    """Compute ground-route return-to-charger energy with GNSS safety factor."""
    _, e_ret = astar_ground_energy(pos, world.charger_pos, world, energy, blocked)
    if e_ret == float("inf"):
        dist_m = math.hypot(world.charger_pos[0] - pos[0], world.charger_pos[1] - pos[1]) * world.cell_m
        e_ret = energy.hop_energy(dist_m)
    return e_ret * gnss_safety_factor


def decide_action(
    method: str,
    robot: RobotState,
    waypoint: Tuple[int, int],
    world: ForestWorld,
    energy: EnergyModel,
    delta: float = 0.25,
    max_hop_m: float = 60.0,
    gnss_safety_factor: float = 1.1,
    use_margin: bool = True,
    use_landing_risk: bool = True,
    use_dynamic_reserve: bool = True,
    use_lockout: bool = True,
) -> Tuple[str, Optional[List[Tuple[int, int]]], Optional[Tuple[int, int]]]:
    """
    Decide next action: ("GROUND", path, None), ("AIR", None, landing_pos), or ("RETURN", path, None).
    """
    pos = (robot.x, robot.y)
    is_oracle = method == "oracle"
    blocked = (world.river | world.trunk) if is_oracle else robot.known_blocked

    # Aerial baselines
    if method == "aerial_naive":
        e_ret_est = energy.hop_energy(math.hypot(world.charger_pos[0] - pos[0], world.charger_pos[1] - pos[1]) * world.cell_m)
        if robot.energy_j <= e_ret_est * 1.1:
            return "RETURN", [pos, world.charger_pos], None
        lz = find_best_landing_zone(pos, waypoint, world, max_hop_m)
        return "AIR", None, (lz if lz is not None else waypoint)

    if method == "aerial_smart":
        e_ret_est = energy.hop_energy(math.hypot(world.charger_pos[0] - pos[0], world.charger_pos[1] - pos[1]) * world.cell_m)
        if robot.energy_j <= max(0.20 * robot.max_energy_j, e_ret_est * 1.15):
            return "RETURN", [pos, world.charger_pos], None
        lz = find_best_landing_zone(pos, waypoint, world, max_hop_m)
        if lz is not None:
            return "AIR", None, lz
        return "RETURN", [pos, world.charger_pos], None

    # Ground-only baseline
    path, e_ground = astar_ground_energy(pos, waypoint, world, energy, blocked)
    if method == "ground_only":
        if path is None:
            ret_path, _ = astar_ground_energy(pos, world.charger_pos, world, energy, blocked)
            return "RETURN", ret_path, None
        return "GROUND", path, None

    # Check if we must return to charger now (for proposed & oracle)
    if method in ("proposed", "oracle"):
        sf = 1.0 if is_oracle else gnss_safety_factor
        e_ret_now = compute_return_energy(pos, world, energy, blocked, sf) if use_dynamic_reserve else 0.20 * robot.max_energy_j
        robot.min_battery_margin_j = min(robot.min_battery_margin_j, robot.energy_j - e_ret_now)
        if robot.energy_j <= e_ret_now * 1.15:
            ret_path, _ = astar_ground_energy(pos, world.charger_pos, world, energy, blocked)
            return "RETURN", ret_path, None

    # Hybrid decision: heuristic_hybrid, proposed, oracle
    lz = find_best_landing_zone(pos, waypoint, world, max_hop_m)
    lock_ok = (robot.lockout_s <= 0.0) if use_lockout else True
    if lz is not None and lock_ok:
        hop_m = math.hypot(lz[0] - pos[0], lz[1] - pos[1]) * world.cell_m
        e_air = energy.hop_energy(hop_m)
        p_fail = energy.landing_fail_prob(float(world.canopy[lz[1], lz[0]]))
        e_risk = (p_fail * energy.e_recover_j) if use_landing_risk else 0.0

        if method == "heuristic_hybrid":
            e_return = 0.20 * robot.max_energy_j
            should_fly = (path is None) and (robot.energy_j - e_air >= e_return)
        else:
            sf = 1.0 if is_oracle else gnss_safety_factor
            e_return = compute_return_energy(lz, world, energy, blocked, sf) if use_dynamic_reserve else 0.20 * robot.max_energy_j
            has_reserve = (robot.energy_j - e_air - energy.e_recover_j) >= e_return
            eff_delta = delta if use_margin else 0.0
            high_margin = robot.energy_j > 0.65 * robot.max_energy_j
            steep_path = (path is not None) and any(world.slope[py, px] > 15.0 for px, py in path[:10])
            cheaper = (path is None) or ((e_air + e_risk) < (1.0 - eff_delta) * e_ground) or high_margin or steep_path
            should_fly = has_reserve and cheaper

        if should_fly:
            return "AIR", None, lz

    if path is not None:
        return "GROUND", path, None

    ret_path, _ = astar_ground_energy(pos, world.charger_pos, world, energy, blocked)
    return "RETURN", ret_path, None
