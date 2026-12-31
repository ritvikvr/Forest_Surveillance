"""Module 3b: LoRaWAN (EU868 / IN865) Link Budget, Binary Alert Packets, and Store-and-Forward.

Note: Path-loss exponent n = 2.34 and 5-9 dB canopy loss per cell are anchored to a single
oil-palm plantation study and serve as a starting range only.
"""

from collections import deque
from dataclasses import dataclass, field
import math
import struct
from typing import Deque, Tuple
import numpy as np

from sim.world import ForestWorld


SF_SENSITIVITY_DBM = {
    7: -123.0,
    8: -126.0,
    9: -129.0,
    10: -132.0,
    11: -134.5,
    12: -137.0,
}

REGION_MAX_PAYLOAD = {
    "EU868": {7: 222, 8: 222, 9: 115, 10: 51, 11: 51, 12: 51},
    "IN865": {7: 222, 8: 222, 9: 115, 10: 51, 11: 51, 12: 51},
}

CLASS_MAP = {"human": 1, "fire": 2, "logging": 3}


@dataclass
class AlertPacket:
    """24-byte binary alert packet (within EU868/IN865 51-byte SF12 limit)."""
    threat_id: int
    threat_class: str
    confidence: float
    x: int
    y: int
    timestamp_s: float
    battery_pct: float
    seq_num: int

    def to_bytes(self) -> bytes:
        cls_id = CLASS_MAP.get(self.threat_class, 0)
        conf_u8 = int(min(255, max(0, round(self.confidence * 255))))
        bat_u8 = int(min(100, max(0, round(self.battery_pct))))
        return struct.pack(
            ">BBHHIBH11x",
            cls_id,
            conf_u8,
            self.x & 0xFFFF,
            self.y & 0xFFFF,
            int(self.timestamp_s) & 0xFFFFFFFF,
            bat_u8,
            self.seq_num & 0xFFFF,
        )


@dataclass
class LoRaLink:
    """Log-distance + canopy-attenuated LoRaWAN channel with store-and-forward."""
    region: str = "EU868"
    p_tx_dbm: float = 14.0
    pl_d0_db: float = 40.0
    d0_m: float = 1.0
    path_loss_exp: float = 2.34
    canopy_loss_db_per_cell: float = 6.5
    height_gain_db: float = 0.0
    vegetation_model: str = "linear"  # "linear" or "itu_r_p833"
    itu_am_db: float = 25.0
    itu_gamma_db_per_m: float = 0.45
    shadow_std_db: float = 3.0
    sf: int = 9
    max_retries: int = 3
    packet_bytes: int = 24
    queue: Deque[AlertPacket] = field(default_factory=deque)
    delivered_count: int = 0
    total_delay_s: float = 0.0
    seq_counter: int = 0

    def __post_init__(self):
        limits = REGION_MAX_PAYLOAD.get(self.region, REGION_MAX_PAYLOAD["EU868"])
        max_len = limits[self.sf]
        assert self.packet_bytes <= max_len, (
            f"Packet size {self.packet_bytes}B exceeds {self.region} SF{self.sf} limit ({max_len}B)"
        )

    def enqueue(self, threat_id: int, threat_class: str, conf: float, x: int, y: int, t_s: float, bat_pct: float) -> None:
        self.seq_counter += 1
        pkt = AlertPacket(threat_id, threat_class, conf, x, y, t_s, bat_pct, self.seq_counter)
        self.queue.append(pkt)

    def _canopy_cells_crossed(self, pos: Tuple[int, int], base: Tuple[int, int], world: ForestWorld) -> int:
        steps = max(1, int(math.hypot(base[0] - pos[0], base[1] - pos[1])))
        xs = np.linspace(pos[0], base[0], steps).astype(int)
        ys = np.linspace(pos[1], base[1], steps).astype(int)
        return int(np.sum(world.canopy[ys, xs] > 0.3))

    def vegetation_loss_db(self, n_canopy: int, cell_m: float = 2.0) -> float:
        if self.vegetation_model == "itu_r_p833":
            d_v = n_canopy * cell_m
            return self.itu_am_db * (1.0 - math.exp(-d_v * self.itu_gamma_db_per_m / self.itu_am_db))
        return self.canopy_loss_db_per_cell * n_canopy

    def try_transmit(self, pos: Tuple[int, int], world: ForestWorld, current_t_s: float, mode: str = "GROUND") -> int:
        if not self.queue:
            return 0
        dist_m = max(self.d0_m, math.hypot(world.charger_pos[0] - pos[0], world.charger_pos[1] - pos[1]) * world.cell_m)
        n_canopy = self._canopy_cells_crossed(pos, world.charger_pos, world)
        pl = self.pl_d0_db + 10.0 * self.path_loss_exp * math.log10(dist_m / self.d0_m)
        veg_loss = self.vegetation_loss_db(n_canopy, world.cell_m)
        sens = SF_SENSITIVITY_DBM.get(self.sf, -129.0)
        gain = self.height_gain_db if mode == "AIR" else 0.0

        delivered_now = 0
        remaining = deque()
        while self.queue:
            pkt = self.queue.popleft()
            success = False
            for _ in range(self.max_retries):
                shadow = float(world.rng_link.normal(0.0, self.shadow_std_db))
                p_rx = self.p_tx_dbm + gain - pl - veg_loss - shadow
                if p_rx >= sens:
                    success = True
                    break
            if success:
                self.delivered_count += 1
                self.total_delay_s += max(0.0, current_t_s - pkt.timestamp_s)
                delivered_now += 1
            else:
                remaining.append(pkt)
        self.queue = remaining
        return delivered_now
