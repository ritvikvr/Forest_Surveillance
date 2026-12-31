"""Module 2a: Energy and Power Model anchored to Skater bi-modal robot."""

from dataclasses import dataclass
import math


@dataclass
class EnergyModel:
    """Computes ground, aerial, and transition power/energy."""
    mass_kg: float = 1.5
    gravity: float = 9.81
    drivetrain_eff: float = 0.75
    v_ground_max_mps: float = 1.0
    v_air_mps: float = 5.0
    p_flat_w: float = 32.0
    p_base_w: float = 19.0
    kappa: float = 7.0
    t_up_s: float = 10.0
    t_down_s: float = 10.0
    p_fail_scale: float = 0.25
    e_recover_j: float = 2500.0

    def ground_speed(self, roughness: float) -> float:
        """Effective ground speed (m/s) given terrain roughness r in [0, 1)."""
        return max(0.1, self.v_ground_max_mps * (1.0 - roughness))

    def ground_power(self, slope_deg: float, roughness: float) -> float:
        """Total ground power (W) including base compute/sensor load."""
        v = self.ground_speed(roughness)
        theta = math.radians(max(0.0, slope_deg))
        p_climb = (self.mass_kg * self.gravity * v * math.sin(theta)) / self.drivetrain_eff
        return self.p_flat_w + p_climb + self.p_base_w

    def air_power(self) -> float:
        """Total aerial power (W) including base compute/sensor load."""
        return self.kappa * self.p_flat_w + self.p_base_w

    def transition_energy(self) -> float:
        """Takeoff + landing transition energy (J)."""
        return (self.kappa * self.p_flat_w) * (self.t_up_s + self.t_down_s)

    def hop_energy(self, dist_m: float) -> float:
        """Total energy (J) for an aerial hop of dist_m meters."""
        flight_time = dist_m / self.v_air_mps
        return self.transition_energy() + self.air_power() * flight_time

    def landing_fail_prob(self, canopy_val: float) -> float:
        """Canopy-dependent landing failure probability."""
        return min(1.0, max(0.0, self.p_fail_scale * canopy_val))
