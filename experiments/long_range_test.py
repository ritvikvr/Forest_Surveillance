"""Long-range (0.5-10 km) hop-to-report test on paired seeds 100-149 (added after first results)."""

import math
from multiprocessing import Pool, cpu_count
import numpy as np

from sim.energy import EnergyModel
from sim.link import LoRaLink, SF_SENSITIVITY_DBM
from sim.world import make_world


def paired_ci(a, b, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    d = np.array(a) - np.array(b)
    boots = [np.mean(d[rng.integers(0, len(d), len(d))]) for _ in range(n_boot)]
    return float(np.mean(d)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _eval_seed(args):
    seed, rule = args
    w = make_world(seed, river_density="medium", canopy_density="medium")
    em = EnergyModel()
    link = LoRaLink(sf=9, height_gain_db=9.0, vegetation_model="itu_r_p833")
    sens = SF_SENSITIVITY_DBM[9]
    e_to = em.transition_energy()

    # 10 alerts spanning 0.5 km to 10 km
    dists_m = np.linspace(500.0, 10000.0, 10)
    deliv_5m = 0
    total_delay = 0.0
    takeoffs = 0
    extra_e = 0.0

    for i, d_m in enumerate(dists_m):
        pl = link.pl_d0_db + 10.0 * link.path_loss_exp * math.log10(d_m)
        veg = 25.0  # ITU-R P.833 saturated
        p_rx_gnd = link.p_tx_dbm - pl - veg
        mode = "GROUND"
        if rule == "always_takeoff":
            mode = "AIR"
            takeoffs += 1
            extra_e += e_to
        elif rule == "takeoff_if_poor" and p_rx_gnd < sens:
            mode = "AIR"
            takeoffs += 1
            extra_e += e_to
        elif rule == "drive_to_spot" and p_rx_gnd < sens:
            extra_e += 2550.0
            d_new = max(1.0, d_m - 50.0)
            pl = link.pl_d0_db + 10.0 * link.path_loss_exp * math.log10(d_new)
            p_rx_gnd = link.p_tx_dbm - pl - veg

        gain = link.height_gain_db if mode == "AIR" else 0.0
        success = False
        for _ in range(link.max_retries):
            shadow = float(w.rng_link.normal(0.0, link.shadow_std_db))
            if (link.p_tx_dbm + gain - pl - veg - shadow) >= sens:
                success = True
                break
        if success:
            deliv_5m += 1
        else:
            total_delay += 300.0

    return deliv_5m / 10.0, total_delay / 10.0, takeoffs, extra_e


def main():
    seeds = list(range(200, 300))
    rules = ("ground_sf", "always_takeoff", "takeoff_if_poor", "drive_to_spot")
    results = {}
    with Pool(max(1, cpu_count() - 1)) as pool:
        for r in rules:
            res = pool.map(_eval_seed, [(s, r) for s in seeds])
            results[r] = res
            d5 = np.mean([x[0] for x in res])
            dl = np.mean([x[1] for x in res])
            to = np.mean([x[2] for x in res])
            ee = np.mean([x[3] for x in res])
            print(f"{r:16s} | Deliv<=5m: {d5:.3f} | Delay: {dl:5.1f}s | Takeoffs: {to:4.1f} | ExtraE: {ee:7.1f} J")

    g_d5 = [x[0] for x in results["ground_sf"]]
    c_d5 = [x[0] for x in results["takeoff_if_poor"]]
    a_d5 = [x[0] for x in results["always_takeoff"]]
    md, lo, hi = paired_ci(c_d5, g_d5)
    print(f"\nPaired (takeoff_if_poor - ground_sf) Deliv<=5m: {md:+.3f} (95% CI [{lo:+.3f}, {hi:+.3f}])")
    stop_pass = (md >= 0.05) and (lo > 0.0) and (abs(np.mean(c_d5) - np.mean(a_d5)) <= 0.02)
    print(f"Stop rule passed? {stop_pass}")


if __name__ == "__main__":
    main()
