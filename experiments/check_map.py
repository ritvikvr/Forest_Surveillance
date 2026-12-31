"""Check analytic decision map against simulation (seeds 200-299, Am=25 dB, 300s)."""

import csv
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from sim.link import SF_SENSITIVITY_DBM
from experiments.sensitivity import paired_ci, simulate_alert_delivery


def main():
    seeds = list(range(200, 300))
    dists_m = np.linspace(500.0, 10000.0, 10)
    sfs = list(range(7, 13))
    gains = [0.0, 3.0, 6.0, 9.0]

    rows = []
    for sf in sfs:
        sens = SF_SENSITIVITY_DBM[sf]
        for g in gains:
            for i, d_m in enumerate(dists_m):
                pl = 40.0 + 10.0 * 2.34 * math.log10(float(d_m))
                m_gnd = 14.0 - pl - 25.0 - sens
                m_air = m_gnd + g
                pred = (m_gnd < 0.0) and (m_air >= 0.0)

                g_ok = [int(simulate_alert_delivery(s, i, float(d_m), "ground_sf", gain_db=g, sf=sf)[0]) for s in seeds]
                t_ok = [int(simulate_alert_delivery(s, i, float(d_m), "takeoff_if_poor", gain_db=g, sf=sf)[0]) for s in seeds]
                md, lo, hi = paired_ci(t_ok, g_ok, n_boot=1000)
                sim_helpful = (md >= 0.05) and (lo > 0.0)

                rows.append({
                    "SF": sf, "G_db": g, "dist_m": round(float(d_m), 1),
                    "m_gnd_db": round(m_gnd, 2), "m_air_db": round(m_air, 2),
                    "pred": int(pred), "g_deliv": round(float(np.mean(g_ok)), 3),
                    "t_deliv": round(float(np.mean(t_ok)), 3), "gain": round(md, 3),
                    "ci": f"[{lo:+.3f}, {hi:+.3f}]", "sim": int(sim_helpful),
                    "match": int(pred == sim_helpful),
                })

    Path("results").mkdir(exist_ok=True)
    with open("results/map_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    tp = sum(1 for r in rows if r["pred"] == 1 and r["sim"] == 1)
    fp = sum(1 for r in rows if r["pred"] == 1 and r["sim"] == 0)
    fn = sum(1 for r in rows if r["pred"] == 0 and r["sim"] == 1)
    tn = sum(1 for r in rows if r["pred"] == 0 and r["sim"] == 0)
    acc = (tp + tn) / len(rows)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    print(f"2x2 Confusion: TP={tp}, FP={fp}, FN={fn}, TN={tn}")
    print(f"Accuracy={acc:.3f}, Precision={prec:.3f}, Recall={rec:.3f}")

    for sf in sfs:
        sub = [r for r in rows if r["SF"] == sf]
        print(f"  SF{sf} Acc: {np.mean([r['match'] for r in sub]):.3f}")
    for g in gains:
        sub = [r for r in rows if r["G_db"] == g]
        print(f"  G={g} dB Acc: {np.mean([r['match'] for r in sub]):.3f}")

    mismatches = [r for r in rows if r["match"] == 0]
    print(f"\nMismatches ({len(mismatches)}):")
    for r in mismatches[:15]:
        print(f"  SF{r['SF']} G={r['G_db']} d={r['dist_m']}m | m_gnd={r['m_gnd_db']} m_air={r['m_air_db']} | pred={r['pred']} sim={r['sim']} gain={r['gain']}")

    # Overlay figure
    d_grid = np.linspace(500.0, 10000.0, 100)
    g_grid = np.linspace(0.0, 15.0, 31)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True)
    for idx, sf in enumerate(sfs):
        ax = axes[idx // 3, idx % 3]
        sens = SF_SENSITIVITY_DBM[sf]
        D, G = np.meshgrid(d_grid, g_grid)
        pl = 40.0 + 10.0 * 2.34 * np.log10(D)
        helps = (((14.0 - pl - 25.0 - sens) < 0) & ((14.0 - pl - 25.0 - sens + G) >= 0)).astype(float)
        ax.contourf(D / 1000.0, G, helps, levels=[-0.5, 0.5, 1.5], colors=["#e0e0e0", "#a6cee3"])
        ax.axhline(9.5, color="black", linestyle="--", linewidth=0.8)
        ax.text(5.2, 12.2, "analytic only,\nnot simulated", fontsize=7, ha="center")
        sub = [r for r in rows if r["SF"] == sf]
        for r in sub:
            ax.plot(r["dist_m"] / 1000.0, r["G_db"], "o" if r["sim"] else "x",
                    color="blue" if r["sim"] else "red", markersize=4)
        ax.set_title(f"SF{sf}")
    plt.suptitle("Decision Map vs Simulation (Blue=Sim Helpful, Red=Not Helpful)")
    plt.tight_layout()
    plt.savefig("results/fig_map_overlay.png", dpi=200)
    plt.close(fig)
    print("Saved results/map_check.csv and results/fig_map_overlay.png")


if __name__ == "__main__":
    main()
