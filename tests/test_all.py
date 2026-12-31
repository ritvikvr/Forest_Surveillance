"""Unit tests for forest-hybrid simulator."""

import numpy as np
import pytest

from sim.energy import EnergyModel
from sim.link import AlertPacket, LoRaLink
from sim.planner import decide_action
from sim.robot import RobotState
from sim.world import make_world


def test_world_determinism():
    w1 = make_world(42, "medium", "medium")
    w2 = make_world(42, "medium", "medium")
    assert np.array_equal(w1.z, w2.z)
    assert np.array_equal(w1.river, w2.river)
    assert np.array_equal(w1.trunk, w2.trunk)
    assert len(w1.threats) == len(w2.threats)
    for t1, t2 in zip(w1.threats, w2.threats):
        assert (t1.kind, t1.x, t1.y) == (t2.kind, t2.x, t2.y)


def test_energy_flat_100m():
    em = EnergyModel()
    p = em.ground_power(slope_deg=0.0, roughness=0.0)
    v = em.ground_speed(roughness=0.0)
    assert p == pytest.approx(51.0)
    assert v == pytest.approx(1.0)
    e_100m = p * (100.0 / v)
    assert e_100m == pytest.approx(5100.0)


def test_landing_zone_mask():
    w = make_world(7, "high", "medium")
    ys, xs = np.where(w.landing_mask)
    assert len(ys) > 0
    for y, x in zip(ys[:50], xs[:50]):
        assert w.slope[y, x] < 10.0
        assert w.canopy[y, x] < 0.5
        assert not w.river[y, x]
        assert not w.trunk[y, x]


def _make_toy_world(n=64):
    w = make_world(1, "low", "low", n=n)
    w.z[:] = 0.0
    w.slope[:] = 0.0
    w.canopy[:] = 0.2
    w.roughness[:] = 0.0
    w.trunk[:] = False
    w.river[:] = False
    w.landing_mask[:] = True
    w.charger_pos = (5, 32)
    return w


def test_planner_toy_maps():
    em = EnergyModel(kappa=7.0)
    # 1. River blocking ground path -> AIR
    w = _make_toy_world()
    w.river[:, 20:23] = True
    w.landing_mask[:, 20:23] = False
    r = RobotState.init(15, 32, w.n, 360000.0)
    r.known_blocked = w.river.copy()
    act, _, lz = decide_action("proposed", r, (30, 32), w, em)
    assert act == "AIR" and lz is not None

    # 2. No river -> GROUND
    w2 = _make_toy_world()
    r2 = RobotState.init(15, 32, w2.n, 360000.0)
    act2, path2, _ = decide_action("proposed", r2, (30, 32), w2, em)
    assert act2 == "GROUND" and path2 is not None

    # 3. No landing zone -> never AIR
    w3 = _make_toy_world()
    w3.river[:, 20:23] = True
    w3.landing_mask[:] = False
    r3 = RobotState.init(15, 32, w3.n, 360000.0)
    r3.known_blocked = w3.river.copy()
    act3, _, _ = decide_action("proposed", r3, (30, 32), w3, em)
    assert act3 != "AIR"

    # 4. Low battery -> RETURN
    w4 = _make_toy_world()
    r4 = RobotState.init(40, 32, w4.n, 360000.0)
    r4.energy_j = 100.0
    act4, _, _ = decide_action("proposed", r4, (50, 32), w4, em)
    assert act4 == "RETURN"

    # 5. Margin edge case: short ground path where hop is not 10% cheaper -> GROUND
    w5 = _make_toy_world()
    r5 = RobotState.init(15, 32, w5.n, 360000.0)
    act5, _, _ = decide_action("proposed", r5, (18, 32), w5, em, delta=0.1)
    assert act5 == "GROUND"


def test_lora_packet_and_limits():
    pkt = AlertPacket(1, "human", 0.9, 100, 120, 45.0, 88.0, 1)
    assert len(pkt.to_bytes()) == 24
    link = LoRaLink(region="EU868", sf=12, packet_bytes=24)
    assert link.packet_bytes <= 51
def test_oracle_zero_failed_landings():
    from experiments.run_mc import run_episode
    res = run_episode(100, "high", "high", "oracle", max_s=600.0)
    assert res["failed_landings"] == 0
    assert res["stranded"] == 0

def test_sensitivity_invariants():
    from experiments.sensitivity import simulate_alert_delivery
    # 1. Shorter deadline never raises delivery
    ok_short, _, _ = simulate_alert_delivery(200, 0, 5000.0, "ground_sf", deadline_s=120.0)
    ok_long, _, _ = simulate_alert_delivery(200, 0, 5000.0, "ground_sf", deadline_s=1800.0)
    assert int(ok_short) <= int(ok_long)
    # 2. reloc_m changes time and energy for drive_to_spot
    _, t50, e50 = simulate_alert_delivery(200, 5, 5000.0, "drive_to_spot", reloc_m=50.0)
    _, t300, e300 = simulate_alert_delivery(200, 5, 5000.0, "drive_to_spot", reloc_m=300.0)
    assert e300 > e50 and t300 >= t50
    # 3. Rule order does not change results (keyed RNG)
    r1 = simulate_alert_delivery(200, 3, 4000.0, "takeoff_if_poor")
    _ = simulate_alert_delivery(200, 3, 4000.0, "ground_sf")
    r2 = simulate_alert_delivery(200, 3, 4000.0, "takeoff_if_poor")
    assert r1 == r2
