"""Generate publication-ready figures from Monte Carlo results and sample world."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from sim.world import make_world


def plot_sample_world(out_path: str, seed: int = 0):
    w = make_world(seed, river_density="high", canopy_density="medium")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    im0 = axes[0].imshow(w.slope, cmap="terrain")
    axes[0].set_title("Slope (deg)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(w.canopy, cmap="YlGn", vmin=0, vmax=1)
    axes[1].contour(w.river, levels=[0.5], colors="blue", linewidths=1.0)
    axes[1].set_title("Canopy Density & Rivers")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    axes[2].imshow(w.landing_mask, cmap="gray")
    axes[2].plot(w.charger_pos[0], w.charger_pos[1], "r*", markersize=10, label="Charger")
    axes[2].set_title("Valid Landing Zones")
    axes[2].legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_by_river(csv_path: str, out_path: str):
    data = defaultdict(lambda: defaultdict(list))
    with open(csv_path, "r", newline="") as f:
        for r in csv.DictReader(f):
            data[r["river_density"]][r["method"]].append(float(r["area_cov_m2"]))

    rivers = ["low", "medium", "high"]
    methods = ["ground_only", "aerial_only", "heuristic_hybrid", "proposed", "oracle"]
    x = np.arange(len(rivers))
    width = 0.15

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, m in enumerate(methods):
        means = [np.mean(data[rv][m]) for rv in rivers]
        ax.bar(x + (i - 2) * width, means, width, label=m)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{rv.capitalize()} River" for rv in rivers])
    ax.set_ylabel("Mean Area Covered (m²)")
    ax.set_title("Coverage by River Density (50 Seeds)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/mc_results_50.csv")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    plot_sample_world(f"{args.out_dir}/fig_sample_world.png")
    plot_by_river(args.input, f"{args.out_dir}/fig_by_river.png")
    print(f"Saved figures to {args.out_dir}/fig_sample_world.png and {args.out_dir}/fig_by_river.png")


if __name__ == "__main__":
    main()
