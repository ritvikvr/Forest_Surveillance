"""Module 3a: Line-of-Sight Map Reveal, Aerial/Ground Sensing, and Interpolated p_detect."""

import csv
import math
from typing import Dict, List, Tuple
import numpy as np

from sim.robot import RobotState
from sim.world import ForestWorld, Threat


class PerceptionModel:
    """Lookup-based perception model with linear interpolation across occlusion bins."""

    def __init__(self, csv_path: str, modality: str = "fused"):
        self.modality = modality
        self.table: Dict[Tuple[str, str, int, str], Tuple[float, float]] = {}
        with open(csv_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = (
                    row["modality"],
                    row["mode"],
                    int(row["occlusion_pct"]),
                    row["threat_class"],
                )
                self.table[key] = (float(row["recall"]), float(row["human_animal_fp"]))

    def lookup(self, mode: str, canopy_val: float, threat_class: str) -> Tuple[float, float]:
        """Interpolate (recall, human_animal_fp) across occlusion bins. Fails loudly if missing."""
        if threat_class == "logging":
            key = ("assumed", mode, 0, "logging")
            if key not in self.table:
                raise KeyError(f"Missing p_detect entry for {key}")
            return self.table[key]

        # For fire/logging if not explicitly in rgb/thermal, fall back to fused for fire only if present
        mod = self.modality
        if threat_class == "fire" and (mod, mode, 0, "fire") not in self.table:
            mod = "fused"
        # RGB has no AIR entry in table; use GROUND if aerial RGB requested
        eff_mode = "GROUND" if (mod == "rgb" and mode == "AIR") else mode

        occ_pct = min(75.0, max(0.0, canopy_val * 100.0))
        bins = [0, 25, 50, 75]
        lo = max([b for b in bins if b <= occ_pct])
        hi = min([b for b in bins if b >= occ_pct])

        k_lo = (mod, eff_mode, lo, threat_class)
        k_hi = (mod, eff_mode, hi, threat_class)
        if k_lo not in self.table or k_hi not in self.table:
            raise KeyError(f"Missing p_detect entry for {k_lo} or {k_hi}")

        r_lo, fp_lo = self.table[k_lo]
        r_hi, fp_hi = self.table[k_hi]
        if lo == hi:
            return r_lo, fp_lo
        alpha = (occ_pct - lo) / (hi - lo)
        return r_lo + alpha * (r_hi - r_lo), fp_lo + alpha * (fp_hi - fp_lo)


def update_sensing(
    robot: RobotState,
    world: ForestWorld,
    perception: PerceptionModel,
    t_s: float = 0.0,
    ground_range_m: float = 20.0,
    air_range_m: float = 40.0,
    gnss_open_thresh: float = 0.3,
) -> List[Tuple[Threat, float, bool]]:
    """
    Reveal LOS cells, mark robot.sensed_cells (for area coverage), and detect threats.
    Returns list of (Threat, confidence, classified_correctly).
    """
    is_air = robot.mode == "AIR"
    sensor_range_m = air_range_m if is_air else ground_range_m
    radius_cells = int(sensor_range_m / world.cell_m)
    visible = world.bresenham_los(robot.x, robot.y, radius_cells, aerial=is_air)

    for cx, cy in visible:
        robot.sensed_cells[cy, cx] = True
        if world.river[cy, cx] or world.trunk[cy, cx]:
            robot.known_blocked[cy, cx] = True
        else:
            robot.known_free[cy, cx] = True

    # GNSS drift
    if world.canopy[robot.y, robot.x] < gnss_open_thresh:
        robot.gnss_err_x = 0.0
        robot.gnss_err_y = 0.0
    else:
        sigma = 0.2 * float(world.canopy[robot.y, robot.x])
        robot.gnss_err_x += float(world.rng_detect.normal(0.0, sigma))
        robot.gnss_err_y += float(world.rng_detect.normal(0.0, sigma))

    newly_detected: List[Tuple[Threat, float, bool]] = []
    for t in world.threats:
        dist_m = math.hypot(t.x - robot.x, t.y - robot.y) * world.cell_m
        if dist_m <= sensor_range_m:
            t.entered_range = True
            if not t.detected:
                p_det, p_fp = perception.lookup(robot.mode, float(world.canopy[int(t.y), int(t.x)]), t.kind)
                if world.rng_detect.random() < p_det:
                    t.detected = True
                    t.detected_time_s = t_s
                    correct = bool(world.rng_detect.random() >= p_fp)
                    t.classified_correctly = correct
                    newly_detected.append((t, p_det, correct))

    return newly_detected
