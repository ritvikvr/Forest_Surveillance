"""Run kappa-sweep (3, 5, 7, 10, 15) and planner ablations on high-river maps."""

import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from experiments.run_mc import run_episode


def main():
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    kappas = [3.0, 5.0, 7.0, 10.0, 15.0]
    seeds = list(range(10))
    rows = []

    for k in kappas:
        for s in seeds:
            for m in ("ground_only", "heuristic_hybrid", "proposed"):
                res = run_episode(s, "high", "low", m, kappa=k)
                rows.append(res)

    csv_path = out_dir / "kappa_sweep.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Plot break-even curve
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in ("ground_only", "heuristic_hybrid", "proposed"):
        means = [
            np.mean([r["area_cov_m2"] for r in rows if r["method"] == m and r["kappa"] == k])
            for k in kappas
        ]
        ax.plot(kappas, means, marker="o", label=m)

    ax.set_xlabel("Aerial-to-Ground Power Ratio (κ)")
    ax.set_ylabel("Mean Area Covered (m²)")
    ax.set_title("Break-Even Analysis Across κ (High River, 10 Seeds)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "fig_kappa_sweep.png", dpi=200)
    plt.close(fig)
    print(f"Saved {csv_path} and {out_dir / 'fig_kappa_sweep.png'}")


if __name__ == "__main__":
    main()
