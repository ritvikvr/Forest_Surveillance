"""Physics-based height gain G (ITU-R P.833 + P.526) sweep on seeds 200-299."""

import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from sim.energy import EnergyModel
from sim.link import SF_SENSITIVITY_DBM
from experiments.sensitivity import link_shadow, paired_ci


def itu_p833_veg_loss(d_v_m: float, am_db: float = 25.0, gamma_db_m: float = 0.45) -> float:
    """ITU-R P.833-10 Sec 2.2 saturating vegetation attenuation."""
    if d_v_m <= 0.0:
        return 0.0
    return am_db * (1.0 - math.exp(-d_v_m * gamma_db_m / am_db))


def compute_physics_gain_db(h_robot: float, h_base: float, h_canopy: float, d_m: float) -> float:
    """
    Effective height gain G = L_veg(ground, h=2m) - L_veg(air, h=h_robot).
    Uses ITU-R P.833 slant-path vegetation depth: if both endpoints are below canopy,
    d_v = d_m; if robot is above canopy, d_v = d_m * max(0, (h_canopy - h_base) / max(1e-3, h_robot - h_base)).
    """
    l_gnd = itu_p833_veg_loss(d_m)
    if h_robot <= h_canopy:
        d_v_air = d_m
    else:
        frac = max(0.0, (h_canopy - h_base) / max(1e-3, h_robot - h_base))
        d_v_air = d_m * min(1.0, frac)
    l_air = itu_p833_veg_loss(d_v_air)
    return l_gnd - l_air


def eval_case(seeds, h_robot: float, h_base: float, h_canopy: float, rho: float, strategy: str, g_override=None):
    em = EnergyModel(kappa=7.0)
    p_hover = em.air_power()
    t_climb = h_robot / 2.0  # 2 m/s climb/descent
    e_to = (em.kappa * em.p_flat_w + em.p_base_w) * (2.0 * t_climb)
    sens = SF_SENSITIVITY_DBM[9]
    dists_m = np.linspace(500.0, 10000.0, 10)

    deliv, extra_e, g_vals = [], [], []
    for seed in seeds:
        ok_cnt, tot_e = 0, 0.0
        for i, d_m in enumerate(dists_m):
            pl = 40.0 + 10.0 * 2.34 * math.log10(float(d_m))
            p_rx_gnd = 14.0 - pl - 25.0
            g_db = g_override if g_override is not None else compute_physics_gain_db(h_robot, h_base, h_canopy, float(d_m))
            if seed == seeds[0]:
                g_vals.append(g_db)
            is_air = (strategy != "ground_sf") and (p_rx_gnd < sens)
            t_cur = (2.0 * t_climb) if is_air else 0.0
            if strategy == "hover" and is_air:
                tot_e += e_to
            attempt, prev_s = 0, 0.0
            while t_cur <= 300.0:
                if strategy == "rehop" and is_air:
                    tot_e += e_to
                eps = link_shadow(seed, i, attempt)
                s_val = eps if attempt == 0 else (rho * prev_s + math.sqrt(max(0.0, 1.0 - rho * rho)) * eps)
                prev_s = s_val
                if (p_rx_gnd + (g_db if is_air else 0.0) - s_val) >= sens:
                    ok_cnt += 1
                    break
                if strategy == "hover" and is_air and t_cur + 60.0 <= 300.0:
                    tot_e += p_hover * 60.0
                attempt += 1
                t_cur += 60.0
        deliv.append(ok_cnt / 10.0)
        extra_e.append(tot_e)
    return deliv, extra_e, float(np.mean(g_vals)) if g_vals else 0.0


def main():
    seeds = list(range(200, 300))
    # Pre-sweep check: G = 9 dB by hand must reproduce 0.312 and 0.726
    g0, _, _ = eval_case(seeds, 20.0, 2.0, 20.0, 0.0, "ground_sf", g_override=9.0)
    h0, _, _ = eval_case(seeds, 20.0, 2.0, 20.0, 0.0, "hover", g_override=9.0)
    assert round(np.mean(g0), 3) == 0.312 and round(np.mean(h0), 3) == 0.726, "Pre-sweep G=9dB check failed!"
    print(f"Pre-sweep check PASSED: gnd={np.mean(g0):.3f}, hover={np.mean(h0):.3f}")

    # Sweep h_robot, h_canopy, h_base at rho=0.0 (and report rho=0.5, 0.9, 1.0 for nominal)
    h_robots = [2.0, 10.0, 20.0, 30.0, 50.0]
    h_canopies = [10.0, 20.0, 30.0]
    h_bases = [2.0, 10.0]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for b_idx, hb in enumerate(h_bases):
        mat = np.zeros((len(h_canopies), len(h_robots)))
        print(f"\n=== Base Antenna Height h_base = {hb:.0f} m (rho=0.0) ===")
        for c_idx, hc in enumerate(h_canopies):
            for r_idx, hr in enumerate(h_robots):
                gd, _, _ = eval_case(seeds, hr, hb, hc, 0.0, "ground_sf")
                hd, he, g_mean = eval_case(seeds, hr, hb, hc, 0.0, "hover")
                rd, re, _ = eval_case(seeds, hr, hb, hc, 0.0, "rehop")
                md, lo, hi = paired_ci(rd, gd, n_boot=1000)
                helps = (md >= 0.05) and (lo > 0.0)
                mat[c_idx, r_idx] = 1.0 if helps else 0.0
                print(f"  h_can={hc:2.0f}m h_rob={hr:2.0f}m | G={g_mean:4.1f}dB | rehop={np.mean(rd):.3f} ({md:+.3f}[{lo:+.3f},{hi:+.3f}]) | helps={helps}")
        axes[b_idx].imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        axes[b_idx].set_xticks(range(len(h_robots)))
        axes[b_idx].set_xticklabels([f"{int(h)}m" for h in h_robots])
        axes[b_idx].set_yticks(range(len(h_canopies)))
        axes[b_idx].set_yticklabels([f"{int(h)}m" for h in h_canopies])
        axes[b_idx].set_xlabel("Robot Altitude")
        axes[b_idx].set_title(f"Base Height = {int(hb)} m")
    axes[0].set_ylabel("Canopy Height")
    plt.suptitle("Where Taking Off Helps (Blue: Gain >= 0.05 & 95% CI > 0)")
    plt.tight_layout()
    Path("results").mkdir(exist_ok=True)
    plt.savefig("results/fig_physics_height_gain.png", dpi=200)
    plt.close(fig)
    print("\nSaved results/fig_physics_height_gain.png")


if __name__ == "__main__":
    main()
