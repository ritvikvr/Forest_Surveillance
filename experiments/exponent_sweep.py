"""Path-loss exponent sweep (n = 2.2, 2.34, 2.5, 2.7, 2.9) on seeds 200-299."""

import csv
import math
from pathlib import Path
import numpy as np

from sim.link import SF_SENSITIVITY_DBM
from experiments.sensitivity import link_shadow, paired_ci


def main():
    seeds = list(range(200, 300))
    dists_m = np.linspace(500.0, 10000.0, 10)
    sens = SF_SENSITIVITY_DBM[9]
    exponents = [2.2, 2.34, 2.5, 2.7, 2.9]

    rows = []
    for n_exp in exponents:
        g_rates, s_rates = [], []
        for seed in seeds:
            g_ok, s_ok = 0, 0
            for i, d_m in enumerate(dists_m):
                pl = 40.0 + 10.0 * n_exp * math.log10(float(d_m))
                p_rx_gnd = 14.0 - pl - 25.0
                # ground_sf
                t_cur, attempt = 0.0, 0
                while t_cur <= 300.0:
                    if (p_rx_gnd - link_shadow(seed, i, attempt)) >= sens:
                        g_ok += 1
                        break
                    attempt += 1
                    t_cur += 60.0
                # selective (takeoff_if_poor)
                is_air = p_rx_gnd < sens
                t_cur = 20.0 if is_air else 0.0
                g_app = 9.0 if is_air else 0.0
                attempt = 0
                while t_cur <= 300.0:
                    if (p_rx_gnd + g_app - link_shadow(seed, i, attempt)) >= sens:
                        s_ok += 1
                        break
                    attempt += 1
                    t_cur += 60.0
            g_rates.append(g_ok / 10.0)
            s_rates.append(s_ok / 10.0)
        md, lo, hi = paired_ci(s_rates, g_rates, n_boot=2000)
        rows.append({
            "path_loss_exp": n_exp,
            "ground_deliv": round(float(np.mean(g_rates)), 3),
            "selective_deliv": round(float(np.mean(s_rates)), 3),
            "gain": round(md, 3),
            "ci": f"[{lo:+.3f}, {hi:+.3f}]",
        })
        print(f"n={n_exp:.2f} | gnd={rows[-1]['ground_deliv']:.3f} | sel={rows[-1]['selective_deliv']:.3f} | gain={md:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    Path("results").mkdir(exist_ok=True)
    with open("results/exponent_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("Saved results/exponent_sweep.csv")


if __name__ == "__main__":
    main()
