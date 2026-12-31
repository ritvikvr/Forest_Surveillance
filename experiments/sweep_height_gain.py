"""Step 2: Sweep LoRa height gain G (0..15 dB) on tuning seeds 100-109."""

import csv
import math
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from sim.energy import EnergyModel
from sim.link import LoRaLink, SF_SENSITIVITY_DBM
from sim.world import make_world


def paired_ci(a, b, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    d = np.array(a) - np.array(b)
    boots = [np.mean(d[rng.integers(0, len(d), len(d))]) for _ in range(n_boot)]
    return float(np.mean(d)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def eval_rule(seed: int, canopy_density: str, c_loss: float, gain_db: float, rule: str):
    w = make_world(seed, river_density="medium", canopy_density=canopy_density)
    em = EnergyModel()
    link = LoRaLink(canopy_loss_db_per_cell=c_loss, height_gain_db=gain_db)
    e_takeoff = em.transition_energy()
    delivered_5m = 0
    extra_energy = 0.0

    for i, t in enumerate(w.threats[:10]):
        pos = (int(t.x), int(t.y))
        t_s = i * 60.0
        link.enqueue(t.threat_id, t.kind, 0.9, pos[0], pos[1], t_s, 80.0)

        dist_m = max(1.0, math.hypot(w.charger_pos[0] - pos[0], w.charger_pos[1] - pos[1]) * w.cell_m)
        n_can = link._canopy_cells_crossed(pos, w.charger_pos, w)
        pl = link.pl_d0_db + 10.0 * link.path_loss_exp * math.log10(dist_m)
        p_rx_ground = link.p_tx_dbm - pl - c_loss * n_can
        sens = SF_SENSITIVITY_DBM[link.sf]

        if rule == "never_takeoff":
            mode = "GROUND"
        elif rule == "always_takeoff":
            mode = "AIR"
            extra_energy += e_takeoff
        else:
            # Take off only if predicted ground delivery prob < 0.5 (p_rx_ground < sens)
            mode = "AIR" if p_rx_ground < sens else "GROUND"
            if mode == "AIR":
                extra_energy += e_takeoff

        d_now = link.try_transmit(pos, w, t_s, mode=mode)
        if d_now > 0:
            delivered_5m += d_now

    return link.delivered_count / 10.0, delivered_5m / 10.0, extra_energy


def main():
    gains = [0, 3, 6, 9, 12, 15]
    c_losses = [3.0, 6.0, 9.0]
    canopies = ["low", "high"]
    seeds = list(range(100, 110))

    rows = []
    for g in gains:
        for cl in c_losses:
            for cd in canopies:
                base_rates, always_rates, cond_rates = [], [], []
                for s in seeds:
                    r0, _, _ = eval_rule(s, cd, cl, g, "never_takeoff")
                    r1, _, e1 = eval_rule(s, cd, cl, g, "always_takeoff")
                    r2, _, e2 = eval_rule(s, cd, cl, g, "takeoff_if_p_lt_0.5")
                    base_rates.append(r0)
                    always_rates.append(r1)
                    cond_rates.append(r2)
                md1, lo1, hi1 = paired_ci(always_rates, base_rates)
                md2, lo2, hi2 = paired_ci(cond_rates, base_rates)
                rows.append({
                    "G_db": g, "c_loss": cl, "canopy": cd,
                    "never_rate": round(np.mean(base_rates), 3),
                    "always_gain": round(md1, 3), "always_ci": f"[{lo1:+.3f}, {hi1:+.3f}]",
                    "cond_gain": round(md2, 3), "cond_ci": f"[{lo2:+.3f}, {hi2:+.3f}]",
                })

    Path("results").mkdir(exist_ok=True)
    with open("results/height_gain_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Plot delivery gain vs G averaged over canopy/c_loss
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for col, label in [("always_gain", "Always Takeoff"), ("cond_gain", "Takeoff if P(ground) < 0.5")]:
        means = [np.mean([r[col] for r in rows if r["G_db"] == g]) for g in gains]
        ax.plot(gains, means, marker="o", label=label)
    ax.axhline(0, color="gray", linestyle="--")
    ax.set_xlabel("Aerial Height Gain G (dB)")
    ax.set_ylabel("Delivery Rate Gain vs Never Takeoff")
    ax.set_title("LoRa Alert Delivery Gain vs Height Gain G (Seeds 100-109)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("results/fig_height_gain.png", dpi=200)
    plt.close(fig)
    print("Saved results/height_gain_sweep.csv and results/fig_height_gain.png")


if __name__ == "__main__":
    main()
