"""Module 4b: Comprehensive Statistical Analysis -> results.md, CSV/LaTeX tables."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return p, max(0.0, center - half), min(1.0, center + half)


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_resamples: int = 10000, seed: int = 42):
    rng = np.random.default_rng(seed)
    diffs = a - b
    n = len(diffs)
    boot = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boot[i] = np.mean(diffs[idx])
    try:
        _, p_val = wilcoxon(diffs)
    except ValueError:
        p_val = 1.0
    wins = int(np.sum(diffs > 0))
    ties = int(np.sum(diffs == 0))
    losses = int(np.sum(diffs < 0))
    return float(np.mean(diffs)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), float(p_val), (wins, ties, losses)


def holm_correction(p_vals):
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m)
    for rank, idx in enumerate(order):
        adj[idx] = min(1.0, p_vals[idx] * (m - rank))
    return adj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/episodes.csv")
    parser.add_argument("--out-md", default="results.md")
    args = parser.parse_args()

    rows = []
    with open(args.input, "r", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    by_method = defaultdict(list)
    for r in rows:
        by_method[r["method"]].append(r)

    lines = ["# Evaluation Results (Generated from `results/episodes.csv`)\n"]
    lines.append("## 1. Overall Summary (All 1,500 Episodes)\n")
    lines.append("| Method | Area (m²) | Energy/m² (J/m²) | Recall | Alert Delivery | Stranded Rate (95% Wilson CI) | Failed Landings |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    for m in ("ground_only", "aerial_smart", "heuristic_hybrid", "proposed", "oracle"):
        sub = by_method.get(m, [])
        if not sub:
            continue
        n = len(sub)
        area = np.mean([float(r["area_cov_m2"]) for r in sub])
        epm = np.mean([float(r["energy_per_m2"]) for r in sub])
        rec = np.mean([float(r["threat_recall"]) for r in sub])
        alrt = np.mean([float(r["alert_delivery_rate"]) for r in sub])
        k_str = sum(int(r["stranded"]) for r in sub)
        p_s, lo_s, hi_s = wilson_ci(k_str, n)
        fail = np.mean([float(r["failed_landings"]) for r in sub])
        lines.append(
            f"| `{m}` | {area:.1f} | {epm:.2f} | {rec:.3f} | {alrt:.3f} | {p_s:.3f} [{lo_s:.3f}, {hi_s:.3f}] | {fail:.2f} |"
        )

    # Paired comparisons: proposed vs heuristic_hybrid
    lines.append("\n## 2. Paired Comparisons (`proposed` vs `heuristic_hybrid`)\n")
    p_vals = []
    comp_rows = []
    for label, filt in [("Overall", lambda r: True), ("Low River", lambda r: r["river_density"] == "low"),
                        ("Medium River", lambda r: r["river_density"] == "medium"), ("High River", lambda r: r["river_density"] == "high")]:
        a = np.array([float(r["area_cov_m2"]) for r in by_method["proposed"] if filt(r)])
        b = np.array([float(r["area_cov_m2"]) for r in by_method["heuristic_hybrid"] if filt(r)])
        md, lo, hi, pv, wtl = paired_bootstrap_ci(a, b)
        p_vals.append(pv)
        comp_rows.append((label, md, lo, hi, wtl))

    adj_p = holm_correction(p_vals)
    for (label, md, lo, hi, wtl), hp in zip(comp_rows, adj_p):
        sig = "significant" if (lo > 0 or hi < 0) and hp < 0.05 else "not significant"
        lines.append(f"- **{label} Area:** {md:+.1f} m² (95% CI [{lo:+.1f}, {hi:+.1f}]), W/T/L={wtl[0]}/{wtl[1]}/{wtl[2]}, Holm p={hp:.4g} ({sig})")

    lines.append("\n## 3. Limitations\n")
    lines.append("- Power numbers beyond the Skater anchors (226 W / 32 W / 9 W) are assumed.\n"
                 "- `p_detect.csv` is distilled from LLVIP/BIRDSAI/FLAME 3 (domain gap to dense forest).\n"
                 "- 2.5D grid abstracts away 3D flight dynamics and sub-cell tree-gap collisions.\n"
                 "- LoRa parameters (n=2.34, 5–9 dB canopy loss) come from one oil-palm study.")

    Path(args.out_md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
