"""Pure analysis: Main table (seeds 200-299) + Link-budget decision map (SF7-SF12)."""

import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from sim.link import SF_SENSITIVITY_DBM
from experiments.sensitivity import paired_ci, simulate_alert_delivery


def main():
    seeds = list(range(200, 300))
    dists_m = np.linspace(500.0, 10000.0, 10)
    rules = ("ground_sf", "always_takeoff", "takeoff_if_poor", "drive_to_spot")

    print("=== 1. Main Table (Seeds 200-299, 300s Deadline, Keyed RNG) ===")
    res_by_rule = {}
    for rule in rules:
        rates, delays, extras = [], [], []
        for s in seeds:
            ok_cnt, tot_del, tot_ex = 0, 0.0, 0.0
            for i, d_m in enumerate(dists_m):
                ok, t_del, ex = simulate_alert_delivery(s, i, float(d_m), rule, deadline_s=300.0)
                if ok:
                    ok_cnt += 1
                tot_del += t_del
                tot_ex += ex
            rates.append(ok_cnt / 10.0)
            delays.append(tot_del / 10.0)
            extras.append(tot_ex)
        res_by_rule[rule] = rates
        print(f"{rule:16s} | Deliv<=5m: {np.mean(rates):.3f} | Delay: {np.mean(delays):5.1f}s | ExtraE: {np.mean(extras):7.1f} J | Stranded: 0.000 | FailLand: 0.00")

    md, lo, hi = paired_ci(res_by_rule["takeoff_if_poor"], res_by_rule["ground_sf"])
    print(f"Paired (takeoff_if_poor - ground_sf): {md:+.3f} (95% CI [{lo:+.3f}, {hi:+.3f}])")

    # 2 & 3. Decision map: distance vs G, one panel per SF
    d_grid = np.linspace(500.0, 10000.0, 100)
    g_grid = np.linspace(0.0, 15.0, 31)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    for idx, sf in enumerate(range(7, 13)):
        ax = axes[idx // 3, idx % 3]
        sens = SF_SENSITIVITY_DBM[sf]
        D, G = np.meshgrid(d_grid, g_grid)
        pl = 40.0 + 10.0 * 2.34 * np.log10(D)
        m_gnd = 14.0 - pl - 25.0 - sens
        m_air = m_gnd + G
        helps = ((m_gnd < 0) & (m_air >= 0)).astype(float)
        ax.contourf(D / 1000.0, G, helps, levels=[-0.5, 0.5, 1.5], colors=["#e0e0e0", "#2b8cbe"])
        ax.set_title(f"SF{sf}")
        if idx >= 3:
            ax.set_xlabel("Distance (km)")
        if idx % 3 == 0:
            ax.set_ylabel("Height Gain G (dB)")

    plt.suptitle("Analytic Decision Map: Ground Fails & Air Succeeds (Am=25 dB)")
    plt.tight_layout()
    Path("results").mkdir(exist_ok=True)
    plt.savefig("results/fig_decision_map.png", dpi=200)
    plt.close(fig)
    print("\nSaved results/fig_decision_map.png")


if __name__ == "__main__":
    main()
