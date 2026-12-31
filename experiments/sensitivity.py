"""Sensitivity analysis (labeled 'sensitivity') on seeds 200-299 with time-based delivery & keyed RNG."""

import math
import numpy as np

from sim.energy import EnergyModel
from sim.link import SF_SENSITIVITY_DBM


def link_shadow(seed: int, alert_idx: int, attempt_idx: int, std_db: float = 3.0) -> float:
    """Deterministic shadowing draw keyed by (seed, alert_idx, attempt_idx)."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, alert_idx, attempt_idx]))
    return float(rng.normal(0.0, std_db))


def simulate_alert_delivery(
    seed: int,
    alert_idx: int,
    d_m: float,
    rule: str,
    gain_db: float = 9.0,
    sf: int = 9,
    veg_am_db: float = 25.0,
    deadline_s: float = 300.0,
    takeoff_mult: float = 1.0,
    reloc_m: float = 50.0,
    poor_thresh: float = 0.5,
):
    """Simulate time-based delivery with store-and-forward retries every 60s."""
    em = EnergyModel()
    sens = SF_SENSITIVITY_DBM[sf]
    thresh_offset = {0.3: -1.57, 0.5: 0.0, 0.7: 1.57}[poor_thresh]
    pl = 40.0 + 10.0 * 2.34 * math.log10(d_m)
    p_rx_gnd = 14.0 - pl - veg_am_db

    t_start = 0.0
    extra_e = 0.0
    g_app = 0.0
    eff_p_rx = p_rx_gnd

    if rule == "always_takeoff" or (rule == "takeoff_if_poor" and p_rx_gnd < (sens + thresh_offset)):
        t_start = 20.0  # t_up + t_down
        extra_e = em.transition_energy() * takeoff_mult
        g_app = gain_db
    elif rule == "drive_to_spot" and p_rx_gnd < (sens + thresh_offset):
        t_start = reloc_m / 1.0  # 1 m/s
        extra_e = 51.0 * t_start
        d_new = max(1.0, d_m - reloc_m)
        eff_p_rx = 14.0 - (40.0 + 10.0 * 2.34 * math.log10(d_new)) - veg_am_db

    # Store-and-forward retries every 60s until deadline_s
    t_cur = t_start
    attempt = 0
    while t_cur <= deadline_s:
        if (eff_p_rx + g_app - link_shadow(seed, alert_idx, attempt)) >= sens:
            return True, t_cur, extra_e
        attempt += 1
        t_cur += 60.0
    return False, deadline_s, extra_e


def paired_ci(a, b, n_boot=3000, seed=42):
    rng = np.random.default_rng(seed)
    d = np.array(a) - np.array(b)
    boots = [np.mean(d[rng.integers(0, len(d), len(d))]) for _ in range(n_boot)]
    return float(np.mean(d)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def eval_condition(seeds, rule="takeoff_if_poor", **kwargs):
    dists_m = np.linspace(500.0, 10000.0, 10)
    g_rates, r_rates, r_extra = [], [], []
    for seed in seeds:
        g_ok, r_ok, ex = 0, 0, 0.0
        for i, d_m in enumerate(dists_m):
            ok_g, _, _ = simulate_alert_delivery(seed, i, float(d_m), "ground_sf", **kwargs)
            ok_r, _, e_r = simulate_alert_delivery(seed, i, float(d_m), rule, **kwargs)
            if ok_g:
                g_ok += 1
            if ok_r:
                r_ok += 1
            ex += e_r
        g_rates.append(g_ok / 10.0)
        r_rates.append(r_ok / 10.0)
        r_extra.append(ex)
    md, lo, hi = paired_ci(r_rates, g_rates)
    return np.mean(r_rates), md, lo, hi, np.mean(r_extra)


def main():
    seeds = list(range(200, 300))
    print("=== SENSITIVITY ANALYSIS (Seeds 200-299, Time-Based + Keyed RNG) ===")
    sweeps = [
        ("Deadline (s)", "deadline_s", [120.0, 300.0, 600.0, 1800.0], "takeoff_if_poor"),
        ("Ground relocation (m)", "reloc_m", [50.0, 150.0, 300.0], "drive_to_spot"),
        ("Height gain G (dB)", "gain_db", [0.0, 3.0, 6.0, 9.0], "takeoff_if_poor"),
        ("Spreading Factor", "sf", [7, 8, 9, 10, 11, 12], "takeoff_if_poor"),
        ("Vegetation loss Am (dB)", "veg_am_db", [15.0, 25.0, 35.0], "takeoff_if_poor"),
        ("Takeoff energy mult", "takeoff_mult", [1.0, 1.5, 2.0], "takeoff_if_poor"),
        ("Poor-link threshold", "poor_thresh", [0.3, 0.5, 0.7], "takeoff_if_poor"),
    ]
    for title, key, vals, rule in sweeps:
        print(f"\n--- {title} ({rule}) ---")
        for v in vals:
            deliv, md, lo, hi, ex = eval_condition(seeds, rule=rule, **{key: v})
            print(f"  {key}={v!s:6s} | Deliv: {deliv:.3f} | Diff vs ground_sf: {md:+.3f} [{lo:+.3f}, {hi:+.3f}] | ExtraE: {ex:7.1f} J")


if __name__ == "__main__":
    main()
