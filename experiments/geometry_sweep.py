"""Geometry & Physics-Based Height Gain Sweep (ITU-R P.833-10).

Equations & Validity Limits:
- ITU-R P.833-10, Section 2.1 (Terrestrial paths - Exponential decay model, Eq. 1):
    L_veg(d_v) = A_m * (1 - exp(-d_v * gamma / A_m))
  Parameters used: A_m = 25.0 dB, gamma = 0.45 dB/m (868 MHz woodland starting range).
- ITU-R P.833-10, Section 2.2 (Slant paths, Eq. 3):
    Applies to Earth-space / elevated-terminal slant paths at elevation angles theta >= 5 deg
    and frequencies 1-60 GHz. Note: 868 MHz and low grazing angles (< 1 deg over 0.5-10 km)
    are outside the stated Eq. (3) frequency and elevation-angle limits.
"""

import csv
from pathlib import Path
import numpy as np

from experiments.physics_height_gain import eval_case
from experiments.sensitivity import paired_ci


def main():
    seeds = list(range(200, 300))
    rows = []

    # 1. h_base = 8-12 m boundary check on h_canopy = 10 m
    for hb in (8.0, 9.0, 10.0, 11.0, 12.0):
        for hr in (2.0, 10.0, 20.0, 30.0, 50.0):
            gd, _, _ = eval_case(seeds, hr, hb, 10.0, 0.0, "ground_sf")
            rd, _, g_mean = eval_case(seeds, hr, hb, 10.0, 0.0, "rehop")
            md, lo, hi = paired_ci(rd, gd, n_boot=1000)
            rows.append({
                "sweep": "boundary_10m", "h_canopy_m": 10.0, "h_base_m": hb, "h_robot_m": hr,
                "G_db": round(g_mean, 2), "gnd_deliv": round(float(np.mean(gd)), 3),
                "rehop_deliv": round(float(np.mean(rd)), 3), "gain": round(md, 3),
                "ci": f"[{lo:+.3f}, {hi:+.3f}]",
            })

    # 2. Full physics-based G sweep: h_base in (2, 10), h_canopy in (10, 20, 30), h_robot in (2, 10, 20, 30, 50)
    for hb in (2.0, 10.0):
        for hc in (10.0, 20.0, 30.0):
            for hr in (2.0, 10.0, 20.0, 30.0, 50.0):
                gd, _, _ = eval_case(seeds, hr, hb, hc, 0.0, "ground_sf")
                rd, _, g_mean = eval_case(seeds, hr, hb, hc, 0.0, "rehop")
                md, lo, hi = paired_ci(rd, gd, n_boot=1000)
                rows.append({
                    "sweep": "full_grid", "h_canopy_m": hc, "h_base_m": hb, "h_robot_m": hr,
                    "G_db": round(g_mean, 2), "gnd_deliv": round(float(np.mean(gd)), 3),
                    "rehop_deliv": round(float(np.mean(rd)), 3), "gain": round(md, 3),
                    "ci": f"[{lo:+.3f}, {hi:+.3f}]",
                })

    Path("results").mkdir(exist_ok=True)
    with open("results/geometry_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to results/geometry_sweep.csv")


if __name__ == "__main__":
    main()
