"""Module 1: 2.5D Forest World, Threats, and Line-of-Sight Sensing with Isolated RNG Streams."""

from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter
from scipy.stats import qmc


@dataclass
class Threat:
    """Represents a forest threat (human, fire, or logging)."""
    threat_id: int
    kind: str  # "human", "fire", "logging"
    x: float   # grid x (cells)
    y: float   # grid y (cells)
    radius_cells: float = 1.0
    entered_range: bool = False
    detected: bool = False
    classified_correctly: bool = False
    detected_time_s: float = -1.0
    alerted: bool = False


@dataclass
class ForestWorld:
    """2.5D grid representation of a forest environment."""
    seed: int
    n: int
    cell_m: float
    z: np.ndarray
    slope: np.ndarray
    canopy: np.ndarray
    roughness: np.ndarray
    trunk: np.ndarray
    river: np.ndarray
    landing_mask: np.ndarray
    charger_pos: Tuple[int, int]
    threats: List[Threat] = field(default_factory=list)
    rng_threats: np.random.Generator = field(default=None, repr=False)
    rng_detect: np.random.Generator = field(default=None, repr=False)
    rng_link: np.random.Generator = field(default=None, repr=False)

    def step_threats(self, dt: float) -> None:
        """Advance dynamic threats using isolated rng_threats."""
        for t in self.threats:
            if t.kind == "human":
                step = (1.2 / self.cell_m) * dt
                angle = float(self.rng_threats.uniform(0, 2 * np.pi))
                nx = np.clip(t.x + step * np.cos(angle), 1, self.n - 2)
                ny = np.clip(t.y + step * np.sin(angle), 1, self.n - 2)
                if not self.river[int(ny), int(nx)] and not self.trunk[int(ny), int(nx)]:
                    t.x, t.y = float(nx), float(ny)
            elif t.kind == "fire":
                t.radius_cells = min(t.radius_cells + 0.05 * dt, 15.0)

    def bresenham_los(self, x0: int, y0: int, radius_cells: int, aerial: bool = False) -> List[Tuple[int, int]]:
        """Return list of (x, y) cells visible from (x0, y0) within radius_cells."""
        visible = {(x0, y0)}
        n_rays = max(48, int(2 * np.pi * radius_cells * 2))
        angles = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
        for ang in angles:
            x1 = int(round(x0 + radius_cells * np.cos(ang)))
            y1 = int(round(y0 + radius_cells * np.sin(ang)))
            for cx, cy in _bresenham_line(x0, y0, x1, y1):
                if not (0 <= cx < self.n and 0 <= cy < self.n):
                    break
                if (cx - x0) ** 2 + (cy - y0) ** 2 > radius_cells ** 2:
                    break
                visible.add((cx, cy))
                if not aerial and self.trunk[cy, cx]:
                    break
        return list(visible)


def _bresenham_line(x0: int, y0: int, x1: int, y1: int):
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    x, y = x0, y0
    while True:
        yield x, y
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy


def smooth(rng: np.random.Generator, n: int, s: float) -> np.ndarray:
    f = gaussian_filter(rng.normal(size=(n, n)), s)
    return (f - f.mean()) / (f.std() + 1e-8)


def _generate_rivers(
    rng: np.random.Generator, z: np.ndarray, n_rivers: int, w_min: int, w_max: int
) -> np.ndarray:
    n = z.shape[0]
    river = np.zeros((n, n), dtype=bool)
    if n_rivers <= 0:
        return river

    flat_idx = np.argsort(z.ravel())[::-1]
    starts = []
    for idx in flat_idx[: n * 10]:
        y, x = divmod(int(idx), n)
        if 15 < x < n - 15 and 15 < y < n - 15:
            starts.append((x, y))
        if len(starts) >= n_rivers * 5:
            break
    rng.shuffle(starts)

    for sx, sy in starts[:n_rivers]:
        x, y = sx, sy
        for _ in range(n * 2):
            river[y, x] = True
            if x == 0 or x == n - 1 or y == 0 or y == n - 1:
                break
            best_val = z[y, x]
            best_pt = None
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < n and 0 <= ny < n and z[ny, nx] < best_val:
                        best_val = z[ny, nx]
                        best_pt = (nx, ny)
            if best_pt is None:
                dx = 1 if x > n // 2 else -1
                dy = 1 if y > n // 2 else -1
                x = int(np.clip(x + dx, 0, n - 1))
                y = int(np.clip(y + dy, 0, n - 1))
            else:
                x, y = best_pt

    width = int(rng.integers(w_min, w_max + 1))
    struct = np.ones((width, width), dtype=bool)
    return binary_dilation(river, structure=struct)


def make_world(
    seed: int,
    river_density: str = "medium",
    canopy_density: str = "medium",
    n: int = 256,
    cell_m: float = 2.0,
    river_width_override: int = None,
) -> ForestWorld:
    """Build a deterministic 2.5D forest world with isolated RNG streams."""
    ss = np.random.SeedSequence(seed)
    s_world, s_threats, s_detect, s_link = ss.spawn(4)
    rng_world = np.random.default_rng(s_world)
    rng_threats = np.random.default_rng(s_threats)
    rng_detect = np.random.default_rng(s_detect)
    rng_link = np.random.default_rng(s_link)

    z = 30.0 * smooth(rng_world, n, 12.0)
    gy, gx = np.gradient(z, cell_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))

    river_counts = {"low": 1, "medium": 2, "high": 4}
    w_min = river_width_override if river_width_override is not None else 3
    w_max = river_width_override if river_width_override is not None else 8
    river = _generate_rivers(rng_world, z, river_counts.get(river_density, 2), w_min, w_max)

    pts = qmc.PoissonDisk(d=2, radius=0.012, seed=seed).random(4000)
    trunk = np.zeros((n, n), dtype=bool)
    xs = np.clip((pts[:, 0] * n).astype(int), 0, n - 1)
    ys = np.clip((pts[:, 1] * n).astype(int), 0, n - 1)
    trunk[ys, xs] = True
    trunk[river] = False

    canopy_base = {"low": 0.35, "medium": 0.60, "high": 0.78}.get(canopy_density, 0.60)
    canopy = np.clip(canopy_base + 0.25 * smooth(rng_world, n, 6.0), 0.0, 1.0)
    canopy[river] = 0.0

    roughness = np.clip(0.15 + 0.1 * smooth(rng_world, n, 4.0), 0.0, 0.5)

    dist_trunk = distance_transform_edt(~trunk)
    landing_mask = (slope < 10.0) & (canopy < 0.5) & (dist_trunk > 2.0) & (~river) & (~trunk)

    charger_pos = (16, n // 2)
    for r_search in range(0, 40):
        found = False
        for dy in range(-r_search, r_search + 1):
            for dx in range(-r_search, r_search + 1):
                cx, cy = 16 + dx, n // 2 + dy
                if 0 <= cx < n and 0 <= cy < n and landing_mask[cy, cx]:
                    charger_pos = (cx, cy)
                    found = True
                    break
            if found:
                break
        if found:
            break

    threats: List[Threat] = []
    tid = 0
    for _ in range(12):
        tx, ty = int(rng_world.integers(20, n - 20)), int(rng_world.integers(20, n - 20))
        threats.append(Threat(tid, "human", float(tx), float(ty), radius_cells=1.0))
        tid += 1
    for _ in range(4):
        tx, ty = int(rng_world.integers(20, n - 20)), int(rng_world.integers(20, n - 20))
        threats.append(Threat(tid, "fire", float(tx), float(ty), radius_cells=2.5))
        tid += 1
    for _ in range(4):
        tx, ty = int(rng_world.integers(20, n - 20)), int(rng_world.integers(20, n - 20))
        threats.append(Threat(tid, "logging", float(tx), float(ty), radius_cells=4.0))
        tid += 1

    return ForestWorld(
        seed=seed,
        n=n,
        cell_m=cell_m,
        z=z,
        slope=slope,
        canopy=canopy,
        roughness=roughness,
        trunk=trunk,
        river=river,
        landing_mask=landing_mask,
        charger_pos=charger_pos,
        threats=threats,
        rng_threats=rng_threats,
        rng_detect=rng_detect,
        rng_link=rng_link,
    )
