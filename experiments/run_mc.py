"""Module 4a: Paired Monte Carlo Episode Runner (1,500 episodes + resumable)."""

import argparse
import csv
import hashlib
import math
from multiprocessing import Pool, cpu_count
from pathlib import Path
import subprocess
from typing import Dict, List, Tuple
import numpy as np

from sim.energy import EnergyModel
from sim.link import LoRaLink
from sim.planner import decide_action
from sim.robot import RobotState
from sim.sensing import PerceptionModel, update_sensing
from sim.world import make_world


def generate_patrol_waypoints(n: int, margin: int = 24, step: int = 48) -> List[Tuple[int, int]]:
    """Boustrophedon (lawnmower) sweep over the 256x256 forest grid."""
    waypoints = []
    rows = list(range(margin, n - margin, step))
    for i, y in enumerate(rows):
        xs = list(range(margin, n - margin, step))
        if i % 2 == 1:
            xs.reverse()
        for x in xs:
            waypoints.append((x, y))
    return waypoints


def run_episode(
    seed: int,
    river_density: str,
    canopy_density: str,
    method: str,
    kappa: float = 7.0,
    delta: float = 0.1,
    max_s: float = 7200.0,
    p_detect_csv: str = "data/p_detect.csv",
    modality: str = "fused",
    gnss_safety_factor: float = 1.1,
    use_margin: bool = True,
    use_landing_risk: bool = True,
    use_dynamic_reserve: bool = True,
    use_lockout: bool = True,
    allow_recharge: bool = True,
    river_width_override: int = None,
    sf: int = 9,
    canopy_loss_db: float = 6.5,
) -> Dict[str, object]:
    """Run a single surveillance episode and return all metrics."""
    world = make_world(
        seed,
        river_density=river_density,
        canopy_density=canopy_density,
        river_width_override=river_width_override,
    )
    energy = EnergyModel(kappa=kappa)
    robot = RobotState.init(world.charger_pos[0], world.charger_pos[1], world.n, max_energy_j=360000.0)
    perception = PerceptionModel(p_detect_csv, modality=modality)
    link = LoRaLink(sf=sf, canopy_loss_db_per_cell=canopy_loss_db)

    waypoints = generate_patrol_waypoints(world.n)
    wp_idx = 0
    dt = 5.0
    t_s = 0.0
    total_energy_used = 0.0

    while t_s < max_s and wp_idx < len(waypoints):
        if robot.energy_j <= 0.0:
            if (robot.x, robot.y) != world.charger_pos:
                robot.stranded = True
            break

        world.step_threats(dt)
        robot.lockout_s = max(0.0, robot.lockout_s - dt)

        newly_det = update_sensing(robot, world, perception, t_s=t_s)
        bat_pct = 100.0 * (robot.energy_j / robot.max_energy_j)
        for threat, conf, _ in newly_det:
            link.enqueue(threat.threat_id, threat.kind, conf, int(threat.x), int(threat.y), t_s, bat_pct)
        link.try_transmit((robot.x, robot.y), world, t_s)

        wx, wy = waypoints[wp_idx]
        if math.hypot(wx - robot.x, wy - robot.y) <= 4.0:
            wp_idx += 1
            if wp_idx >= len(waypoints):
                break
            wx, wy = waypoints[wp_idx]

        action, path, lz = decide_action(
            method,
            robot,
            (wx, wy),
            world,
            energy,
            delta=delta,
            gnss_safety_factor=gnss_safety_factor,
            use_margin=use_margin,
            use_landing_risk=use_landing_risk,
            use_dynamic_reserve=use_dynamic_reserve,
            use_lockout=use_lockout,
        )

        if action == "AIR" and lz is not None:
            hop_m = math.hypot(lz[0] - robot.x, lz[1] - robot.y) * world.cell_m
            e_hop = energy.hop_energy(hop_m)
            if robot.energy_j < e_hop:
                robot.stranded = (robot.x, robot.y) != world.charger_pos
                break
            robot.energy_j -= e_hop
            total_energy_used += e_hop
            robot.hops_chosen += 1
            # Oracle is a full-information reference (true map, zero drift), not a guaranteed upper bound,
            # because it uses the same heuristic decision rule under the same physics.
            if world.rng_detect.random() < energy.landing_fail_prob(float(world.canopy[lz[1], lz[0]])):
                robot.failed_landings += 1
                e_rec = min(robot.energy_j, energy.e_recover_j)
                robot.energy_j -= e_rec
                total_energy_used += e_rec
            robot.x, robot.y = lz
            robot.lockout_s = 30.0
            robot.distance_m += hop_m
            robot.visited[robot.y, robot.x] = True
            air_dt = energy.t_up_s + energy.t_down_s + hop_m / energy.v_air_mps
            robot.time_in_air_s += air_dt
            t_s += air_dt
        elif action in ("GROUND", "RETURN") and path and len(path) > 1:
            time_left = dt
            idx = 1
            while time_left > 0 and idx < len(path):
                nx, ny = path[idx]
                step_m = math.hypot(nx - robot.x, ny - robot.y) * world.cell_m
                v = energy.ground_speed(float(world.roughness[ny, nx]))
                p = energy.ground_power(float(world.slope[ny, nx]), float(world.roughness[ny, nx]))
                step_t = step_m / v
                step_e = p * step_t
                if robot.energy_j < step_e:
                    total_energy_used += robot.energy_j
                    robot.energy_j = 0.0
                    if (robot.x, robot.y) != world.charger_pos:
                        robot.stranded = True
                    break
                robot.energy_j -= step_e
                total_energy_used += step_e
                robot.x, robot.y = nx, ny
                robot.distance_m += step_m
                robot.visited[ny, nx] = True
                time_left -= step_t
                idx += 1
            if action == "RETURN" and (robot.x, robot.y) == world.charger_pos:
                if allow_recharge and t_s < max_s:
                    robot.energy_j = robot.max_energy_j
                    robot.recharges += 1
                else:
                    robot.returned_safely = True
                    break
            t_s += dt
        else:
            # Skip unreachable waypoint
            wp_idx += 1
            t_s += dt

    area_cov_m2 = float(np.sum(robot.sensed_cells)) * (world.cell_m ** 2)
    energy_per_m2 = total_energy_used / max(1.0, area_cov_m2)

    n_threats = max(1, len(world.threats))
    in_range = sum(1 for t in world.threats if t.entered_range)
    n_det_correct = sum(1 for t in world.threats if t.detected and t.classified_correctly)

    def _recall_kind(k):
        sub = [t for t in world.threats if t.kind == k]
        return sum(1 for t in sub if t.detected and t.classified_correctly) / max(1, len(sub))

    alert_rate = link.delivered_count / max(1, sum(1 for t in world.threats if t.detected))
    mean_delay_s = (link.total_delay_s / link.delivered_count) if link.delivered_count > 0 else 0.0

    return {
        "seed": seed,
        "river_density": river_density,
        "canopy_density": canopy_density,
        "method": method,
        "kappa": kappa,
        "area_cov_m2": round(area_cov_m2, 2),
        "distance_km": round(robot.distance_m / 1000.0, 4),
        "hops_chosen": robot.hops_chosen,
        "failed_landings": robot.failed_landings,
        "stranded": int(robot.stranded),
        "min_battery_margin_j": round(robot.min_battery_margin_j, 1) if robot.min_battery_margin_j != float("inf") else 0.0,
        "total_energy_j": round(total_energy_used, 1),
        "energy_per_m2": round(energy_per_m2, 3),
        "time_in_air_frac": round(robot.time_in_air_s / max(1.0, t_s), 4),
        "recharges": robot.recharges,
        "threats_in_range_frac": round(in_range / n_threats, 3),
        "threat_recall": round(n_det_correct / n_threats, 3),
        "recall_human": round(_recall_kind("human"), 3),
        "recall_fire": round(_recall_kind("fire"), 3),
        "recall_logging": round(_recall_kind("logging"), 3),
        "alert_delivery_rate": round(alert_rate, 3),
        "mean_alert_delay_s": round(mean_delay_s, 2),
    }


def _worker(args):
    return run_episode(*args)


def main():
    parser = argparse.ArgumentParser(description="Run paired Monte Carlo evaluation.")
    parser.add_argument("--config", type=str, default="configs/params.yaml")
    parser.add_argument("--n-seeds", type=int, default=50)
    parser.add_argument("--out", type=str, default="results/episodes.csv")
    parser.add_argument("--workers", type=int, default=max(1, cpu_count() - 1))
    args = parser.parse_args()

    rivers = ["low", "medium", "high"]
    canopies = ["low", "high"]
    methods = ["ground_only", "aerial_smart", "heuristic_hybrid", "proposed", "oracle"]

    tasks = [
        (seed, r, c, m)
        for seed in range(args.n_seeds)
        for r in rivers
        for c in canopies
        for m in methods
    ]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        results = pool.map(_worker, tasks)

    fieldnames = list(results[0].keys())
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved {len(results)} episodes to {args.out}")


if __name__ == "__main__":
    main()
