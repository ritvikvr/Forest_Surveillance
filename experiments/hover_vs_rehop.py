"""Compare hover-until-delivery vs re-hop-per-retry vs ground_sf on seeds 200-299."""

import math
import numpy as np

from sim.energy import EnergyModel
from sim.link import SF_SENSITIVITY_DBM
from experiments.sensitivity import link_shadow, paired_ci


def eval_hover_vs_rehop(seeds, strategy: str):
    em = EnergyModel(kappa=7.0)
    p_hover = em.air_power()  # 224 + 19 = 243 W
    e_to = em.transition_energy()  # 4480 J
    sens = SF_SENSITIVITY_DBM[9]
    dists_m = np.linspace(500.0, 10000.0, 10)

    deliv_rates, extra_energies, alerts_per_kj = [], [], []
    for seed in seeds:
        ok_cnt = 0
        tot_e = 0.0
        for i, d_m in enumerate(dists_m):
            pl = 40.0 + 10.0 * 2.34 * math.log10(float(d_m))
            p_rx_gnd = 14.0 - pl - 25.0
            if strategy == "ground_sf" or p_rx_gnd >= sens:
                t_cur, attempt, g_app = 0.0, 0, 0.0
                while t_cur <= 300.0:
                    if (p_rx_gnd + g_app - link_shadow(seed, i, attempt)) >= sens:
                        ok_cnt += 1
                        break
                    attempt += 1
                    t_cur += 60.0
            elif strategy == "hover_until_done":
                tot_e += e_to
                t_cur, attempt = 20.0, 0
                while t_cur <= 300.0:
                    if (p_rx_gnd + 9.0 - link_shadow(seed, i, attempt)) >= sens:
                        ok_cnt += 1
                        break
                    if t_cur + 60.0 <= 300.0:
                        tot_e += p_hover * 60.0
                    attempt += 1
                    t_cur += 60.0
            elif strategy == "rehop_per_retry":
                t_cur, attempt = 20.0, 0
                while t_cur <= 300.0:
                    tot_e += e_to
                    if (p_rx_gnd + 9.0 - link_shadow(seed, i, attempt)) >= sens:
                        ok_cnt += 1
                        break
                    attempt += 1
                    t_cur += 60.0

        deliv_rates.append(ok_cnt / 10.0)
        extra_energies.append(tot_e)
        alerts_per_kj.append(ok_cnt / max(1e-6, tot_e / 1000.0) if tot_e > 0 else float("inf"))
    return deliv_rates, extra_energies, alerts_per_kj


def main():
    seeds = list(range(200, 300))
    print("=== Hover vs Re-Hop vs Ground Store-and-Forward (Seeds 200-299, 300s) ===")
    res = {}
    for strat in ("ground_sf", "hover_until_done", "rehop_per_retry"):
        d, e, apk = eval_hover_vs_rehop(seeds, strat)
        res[strat] = (d, e, apk)
        apk_str = "inf (0 extra E)" if strat == "ground_sf" else f"{np.mean(apk):.4f}"
        print(f"{strat:18s} | Deliv<=300s: {np.mean(d):.3f} | ExtraE: {np.mean(e):8.1f} J | Alerts/kJ: {apk_str}")

    for s in ("hover_until_done", "rehop_per_retry"):
        md, lo, hi = paired_ci(res[s][0], res["ground_sf"][0])
        print(f"Paired ({s} - ground_sf) Deliv: {md:+.3f} (95% CI [{lo:+.3f}, {hi:+.3f}])")


if __name__ == "__main__":
    main()
