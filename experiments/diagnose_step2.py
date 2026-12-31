"""Diagnose Step 2: 20-alert trace + 50-seed (100-149) comparison of linear vs ITU-R P.833."""

import math
from multiprocessing import Pool, cpu_count
import numpy as np

from sim.energy import EnergyModel
from sim.link import LoRaLink, SF_SENSITIVITY_DBM
from sim.world import make_world


def trace_20_alerts(seed: int = 100, gain_db: float = 9.0):
    w = make_world(seed, river_density="medium", canopy_density="medium")
    link = LoRaLink(height_gain_db=gain_db, vegetation_model="itu_r_p833")
    sens = SF_SENSITIVITY_DBM[link.sf]
    print("=== 20-Alert Diagnostic Trace (Seed 100, ITU-R P.833, G=9 dB) ===")
    for i, t in enumerate(w.threats[:20]):
        pos = (int(t.x), int(t.y))
        dist_m = max(1.0, math.hypot(w.charger_pos[0] - pos[0], w.charger_pos[1] - pos[1]) * w.cell_m)
        n_can = link._canopy_cells_crossed(pos, w.charger_pos, w)
        pl = link.pl_d0_db + 10.0 * link.path_loss_exp * math.log10(dist_m)
        veg = link.vegetation_loss_db(n_can, w.cell_m)
        m_gnd = (link.p_tx_dbm - pl - veg) - sens
        m_air = m_gnd + gain_db
        takeoff = m_gnd < 0.0
        print(f"Alert {i:2d}: dist={dist_m:5.1f}m | n_can={n_can:3d} | PL={pl:5.1f}dB | M_gnd={m_gnd:+6.1f}dB | M_air={m_air:+6.1f}dB | takeoff={takeoff}")


def _eval_seed(args):
    seed, veg_model, gain_db, rule = args
    w = make_world(seed, river_density="medium", canopy_density="medium")
    em = EnergyModel()
    link = LoRaLink(height_gain_db=gain_db, vegetation_model=veg_model)
    e_to = em.transition_energy()
    sens = SF_SENSITIVITY_DBM[link.sf]
    takeoffs = 0
    extra_e = 0.0
    deliv_5m = 0
    for i, t in enumerate(w.threats[:10]):
        pos = (int(t.x), int(t.y))
        t_s = i * 60.0
        link.enqueue(t.threat_id, t.kind, 0.9, pos[0], pos[1], t_s, 80.0)
        dist_m = max(1.0, math.hypot(w.charger_pos[0] - pos[0], w.charger_pos[1] - pos[1]) * w.cell_m)
        n_can = link._canopy_cells_crossed(pos, w.charger_pos, w)
        pl = link.pl_d0_db + 10.0 * link.path_loss_exp * math.log10(dist_m)
        veg = link.vegetation_loss_db(n_can, w.cell_m)
        p_rx_gnd = link.p_tx_dbm - pl - veg
        if rule == "always_takeoff":
            mode = "AIR"
            takeoffs += 1
            extra_e += e_to
        elif rule == "takeoff_if_p_lt_0.5" and p_rx_gnd < sens:
            mode = "AIR"
            takeoffs += 1
            extra_e += e_to
        else:
            mode = "GROUND"
        deliv_5m += link.try_transmit(pos, w, t_s, mode=mode)
    return deliv_5m / 10.0, takeoffs, extra_e


def main():
    trace_20_alerts()
    seeds = list(range(100, 150))
    print("\n=== Seeds 100-149 (G=9 dB) ===")
    with Pool(max(1, cpu_count() - 1)) as pool:
        for veg in ("linear", "itu_r_p833"):
            for rule in ("never_takeoff", "always_takeoff", "takeoff_if_p_lt_0.5"):
                res = pool.map(_eval_seed, [(s, veg, 9.0, rule) for s in seeds])
                d5 = np.mean([r[0] for r in res])
                to = np.mean([r[1] for r in res])
                ee = np.mean([r[2] for r in res])
                print(f"{veg:10s} | {rule:20s} | Deliv<=5m: {d5:.3f} | Takeoffs: {to:4.1f} | ExtraE: {ee:7.1f} J")


if __name__ == "__main__":
    main()
