"""Evaluate landing-failure risk for hover vs rehop vs ground_sf (seeds 200-299)."""

import math
import numpy as np

from sim.energy import EnergyModel
from sim.link import SF_SENSITIVITY_DBM
from experiments.sensitivity import link_shadow, paired_ci


def land_draw(seed: int, alert_idx: int, attempt_idx: int, tag: int = 0) -> float:
    rng = np.random.default_rng(np.random.SeedSequence([seed, 999, alert_idx, attempt_idx, tag]))
    return float(rng.random())


def eval_hop_risk(seeds, strategy: str, canopy: float, p_disable: float):
    em = EnergyModel(kappa=7.0)
    p_hover = em.air_power()
    e_to = em.transition_energy()
    e_rec = em.e_recover_j
    p_fail = 0.25 * canopy
    sens = SF_SENSITIVITY_DBM[9]
    dists_m = np.linspace(500.0, 10000.0, 10)

    deliv, extra_e, fails, any_fail, disabled_seeds = [], [], [], [], []
    for seed in seeds:
        ok_cnt, tot_e, fail_cnt = 0, 0.0, 0
        had_failure = False
        is_disabled = False

        for i, d_m in enumerate(dists_m):
            if is_disabled:
                continue
            pl = 40.0 + 10.0 * 2.34 * math.log10(float(d_m))
            p_rx_gnd = 14.0 - pl - 25.0

            if strategy == "ground_sf" or p_rx_gnd >= sens:
                t_cur, attempt = 0.0, 0
                while t_cur <= 300.0:
                    if (p_rx_gnd - link_shadow(seed, i, attempt)) >= sens:
                        ok_cnt += 1
                        break
                    attempt += 1
                    t_cur += 60.0
            elif strategy == "hover":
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
                # 1 landing per airborne alert
                if land_draw(seed, i, 0, 0) < p_fail:
                    fail_cnt += 1
                    tot_e += e_rec
                    if had_failure and p_disable > 0.0 and land_draw(seed, i, 0, 1) < p_disable:
                        is_disabled = True
                    had_failure = True
            elif strategy == "rehop":
                t_cur, attempt = 20.0, 0
                while t_cur <= 300.0 and not is_disabled:
                    tot_e += e_to
                    sent = (p_rx_gnd + 9.0 - link_shadow(seed, i, attempt)) >= sens
                    # 1 landing per attempt
                    if land_draw(seed, i, attempt, 0) < p_fail:
                        fail_cnt += 1
                        tot_e += e_rec
                        if had_failure and p_disable > 0.0 and land_draw(seed, i, attempt, 1) < p_disable:
                            is_disabled = True
                        had_failure = True
                    if sent:
                        ok_cnt += 1
                        break
                    attempt += 1
                    t_cur += 60.0

        deliv.append(ok_cnt / 10.0)
        extra_e.append(tot_e)
        fails.append(fail_cnt)
        any_fail.append(1 if fail_cnt > 0 else 0)
        disabled_seeds.append(1 if is_disabled else 0)

    return deliv, extra_e, fails, any_fail, disabled_seeds


def main():
    seeds = list(range(200, 300))
    print("=== Hop Risk Analysis (Seeds 200-299, Assumptions: canopy={0.1,0.3,0.5}, E_rec=2500J, p_disable={0,0.01,0.05,0.10}) ===")
    for p_dis in (0.0, 0.01, 0.05, 0.10):
        label = "Case A (Recoverable)" if p_dis == 0.0 else f"Case B (p_disable={p_dis:.2f})"
        print(f"\n--- {label} ---")
        for can in (0.1, 0.3, 0.5):
            g_res = eval_hop_risk(seeds, "ground_sf", can, p_dis)
            h_res = eval_hop_risk(seeds, "hover", can, p_dis)
            r_res = eval_hop_risk(seeds, "rehop", can, p_dis)
            md_d, lo_d, hi_d = paired_ci(r_res[0], h_res[0], n_boot=2000)
            e_sav = 1.0 - (np.mean(r_res[1]) / max(1.0, np.mean(h_res[1])))
            print(
                f"  canopy={can:.1f} | "
                f"gnd={np.mean(g_res[0]):.3f} | "
                f"hover={np.mean(h_res[0]):.3f} (E={np.mean(h_res[1])/1e3:.1f}kJ, fail={np.mean(h_res[2]):.2f}, dis={np.mean(h_res[4]):.2f}) | "
                f"rehop={np.mean(r_res[0]):.3f} (E={np.mean(r_res[1])/1e3:.1f}kJ, fail={np.mean(r_res[2]):.2f}, dis={np.mean(r_res[4]):.2f}) | "
                f"rehop-hover={md_d:+.3f}[{lo_d:+.3f},{hi_d:+.3f}] | E_sav={e_sav*100:+.1f}%"
            )


if __name__ == "__main__":
    main()
