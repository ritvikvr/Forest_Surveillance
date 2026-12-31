"""Item 2 (AR(1) time-correlated shadowing) + Item 4 (19 W compute load during 20s hop)."""

import math
import numpy as np

from sim.energy import EnergyModel
from sim.link import SF_SENSITIVITY_DBM
from experiments.sensitivity import link_shadow, paired_ci


def eval_ar1(seeds, rho: float, strategy: str, extra_hop_compute_j: float = 0.0):
    em = EnergyModel(kappa=7.0)
    p_hover = em.air_power()
    e_to = em.transition_energy() + extra_hop_compute_j
    sens = SF_SENSITIVITY_DBM[9]
    dists_m = np.linspace(500.0, 10000.0, 10)

    deliv, extra_e = [], []
    for seed in seeds:
        ok_cnt, tot_e = 0, 0.0
        for i, d_m in enumerate(dists_m):
            pl = 40.0 + 10.0 * 2.34 * math.log10(float(d_m))
            p_rx_gnd = 14.0 - pl - 25.0
            is_air = (strategy != "ground_sf") and (p_rx_gnd < sens)
            t_cur = 20.0 if is_air else 0.0
            g_app = 9.0 if is_air else 0.0
            if strategy == "hover" and is_air:
                tot_e += e_to

            attempt = 0
            prev_s = 0.0
            while t_cur <= 300.0:
                if strategy == "rehop" and is_air:
                    tot_e += e_to
                eps = link_shadow(seed, i, attempt)
                s_val = eps if attempt == 0 else (rho * prev_s + math.sqrt(max(0.0, 1.0 - rho * rho)) * eps)
                prev_s = s_val
                if (p_rx_gnd + g_app - s_val) >= sens:
                    ok_cnt += 1
                    break
                if strategy == "hover" and is_air and t_cur + 60.0 <= 300.0:
                    tot_e += p_hover * 60.0
                attempt += 1
                t_cur += 60.0
        deliv.append(ok_cnt / 10.0)
        extra_e.append(tot_e)
    return deliv, extra_e


def main():
    seeds = list(range(200, 300))
    print("=== Item 2: AR(1) Time-Correlated Shadowing (Seeds 200-299, 300s) ===")
    for rho in (0.0, 0.5, 0.9, 1.0):
        g_d, _ = eval_ar1(seeds, rho, "ground_sf")
        h_d, h_e = eval_ar1(seeds, rho, "hover")
        r_d, r_e = eval_ar1(seeds, rho, "rehop")
        if rho == 0.0:
            assert round(np.mean(g_d), 3) == 0.312 and round(np.mean(h_d), 3) == 0.726, (
                f"rho=0 mismatch: g={np.mean(g_d):.3f}, h={np.mean(h_d):.3f}"
            )
        md_h, lo_h, hi_h = paired_ci(h_d, g_d, n_boot=2000)
        md_r, lo_r, hi_r = paired_ci(r_d, g_d, n_boot=2000)
        e_sav = 1.0 - (np.mean(r_e) / max(1.0, np.mean(h_e)))
        print(
            f"rho={rho:.1f} | gnd={np.mean(g_d):.3f} | "
            f"hover={np.mean(h_d):.3f} (+{md_h:.3f}[{lo_h:+.3f},{hi_h:+.3f}], E={np.mean(h_e)/1e3:.1f}kJ) | "
            f"rehop={np.mean(r_d):.3f} (+{md_r:.3f}[{lo_r:+.3f},{hi_r:+.3f}], E={np.mean(r_e)/1e3:.1f}kJ) | "
            f"E_sav={e_sav*100:+.1f}%"
        )

    print("\n=== Item 4: +19 W Compute Load During 20s Hop (380 J/hop) ===")
    _, h_e0 = eval_ar1(seeds, 0.0, "hover", extra_hop_compute_j=0.0)
    _, r_e0 = eval_ar1(seeds, 0.0, "rehop", extra_hop_compute_j=0.0)
    _, h_e19 = eval_ar1(seeds, 0.0, "hover", extra_hop_compute_j=380.0)
    _, r_e19 = eval_ar1(seeds, 0.0, "rehop", extra_hop_compute_j=380.0)
    sav0 = 1.0 - np.mean(r_e0) / np.mean(h_e0)
    sav19 = 1.0 - np.mean(r_e19) / np.mean(h_e19)
    print(f"Without 19W compute: hover={np.mean(h_e0)/1e3:.2f}kJ, rehop={np.mean(r_e0)/1e3:.2f}kJ, saving={sav0*100:.2f}%")
    print(f"With    19W compute: hover={np.mean(h_e19)/1e3:.2f}kJ, rehop={np.mean(r_e19)/1e3:.2f}kJ, saving={sav19*100:.2f}%")


if __name__ == "__main__":
    main()
