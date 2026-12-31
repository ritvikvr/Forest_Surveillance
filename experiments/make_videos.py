"""Generate 2D and 3D proof-of-work simulation videos for supporting material."""

import math
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from sim.energy import EnergyModel
from sim.planner import decide_action
from sim.robot import RobotState
from sim.sensing import PerceptionModel, update_sensing
from sim.world import make_world
from experiments.run_mc import generate_patrol_waypoints


def record_trajectory(seed: int = 0, max_steps: int = 80):
    world = make_world(seed, river_density="high", canopy_density="medium")
    energy = EnergyModel(kappa=7.0)
    robot = RobotState.init(world.charger_pos[0], world.charger_pos[1], world.n, max_energy_j=360000.0)
    perception = PerceptionModel("data/p_detect.csv", modality="fused")
    waypoints = generate_patrol_waypoints(world.n)
    wp_idx = 0
    dt = 5.0

    frames = []
    for step in range(max_steps):
        if robot.energy_j <= 0 or wp_idx >= len(waypoints):
            break
        world.step_threats(dt)
        robot.lockout_s = max(0.0, robot.lockout_s - dt)
        update_sensing(robot, world, perception, ground_range_m=20.0)

        wx, wy = waypoints[wp_idx]
        if math.hypot(wx - robot.x, wy - robot.y) <= 4.0:
            wp_idx += 1
            if wp_idx >= len(waypoints):
                break
            wx, wy = waypoints[wp_idx]

        action, path, lz = decide_action("proposed", robot, (wx, wy), world, energy)
        mode_tag = "AIR" if action == "AIR" else "GROUND"
        frames.append((robot.x, robot.y, mode_tag, float(world.z[robot.y, robot.x])))

        if action == "AIR" and lz is not None:
            hop_m = math.hypot(lz[0] - robot.x, lz[1] - robot.y) * world.cell_m
            e_hop = energy.hop_energy(hop_m)
            if robot.energy_j < e_hop:
                break
            robot.energy_j -= e_hop
            robot.x, robot.y = lz
            robot.lockout_s = 30.0
        elif action in ("GROUND", "RETURN") and path and len(path) > 1:
            nx, ny = path[min(3, len(path) - 1)]
            robot.energy_j -= 51.0 * dt
            robot.x, robot.y = nx, ny
        else:
            break

    return world, frames


def make_2d_video(world, frames, out_path: str):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(world.canopy, cmap="YlGn", vmin=0, vmax=1, alpha=0.7)
    ax.contour(world.river, levels=[0.5], colors="blue", linewidths=1.2)
    ax.plot(world.charger_pos[0], world.charger_pos[1], "r*", markersize=12, label="Charger")
    line, = ax.plot([], [], "k-", linewidth=1.5, label="Path")
    dot, = ax.plot([], [], "ro", markersize=7)
    title = ax.set_title("2D Hybrid Surveillance (Step 0)")
    ax.legend(loc="upper right")

    xs, ys = [], []

    def update(i):
        x, y, mode, _ = frames[i]
        xs.append(x)
        ys.append(y)
        line.set_data(xs, ys)
        dot.set_data([x], [y])
        dot.set_color("blue" if mode == "AIR" else "red")
        title.set_text(f"2D Hybrid Surveillance | Step {i} | Mode: {mode}")
        return line, dot, title

    ani = FuncAnimation(fig, update, frames=len(frames), interval=150, blit=False)
    ani.save(out_path, writer=PillowWriter(fps=8))
    plt.close(fig)


def make_3d_video(world, frames, out_path: str):
    fig = plt.figure(figsize=(7, 5.5))
    ax = fig.add_subplot(111, projection="3d")
    step_ds = 4
    X, Y = np.meshgrid(np.arange(0, world.n, step_ds), np.arange(0, world.n, step_ds))
    Z = world.z[::step_ds, ::step_ds]
    ax.plot_surface(X, Y, Z, cmap="terrain", alpha=0.65, linewidth=0)
    line, = ax.plot([], [], [], "k-", linewidth=2)
    dot, = ax.plot([], [], [], "ro", markersize=7)
    title = ax.set_title("3D Terrain & Hybrid Flight/Ground Trajectory")

    xs, ys, zs = [], [], []

    def update(i):
        x, y, mode, z = frames[i]
        xs.append(x)
        ys.append(y)
        zs.append(z + (15.0 if mode == "AIR" else 1.5))
        line.set_data(xs, ys)
        line.set_3d_properties(zs)
        dot.set_data([x], [y])
        dot.set_3d_properties([zs[-1]])
        dot.set_color("blue" if mode == "AIR" else "red")
        ax.view_init(elev=35, azim=45 + i * 1.2)
        title.set_text(f"3D Surveillance | Step {i} | Mode: {mode}")
        return line, dot, title

    ani = FuncAnimation(fig, update, frames=len(frames), interval=150, blit=False)
    ani.save(out_path, writer=PillowWriter(fps=8))
    plt.close(fig)


def main():
    out_dir = Path("/Users/ritvik/Desktop/forest surveillance/forest-hybrid/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    world, frames = record_trajectory(seed=0, max_steps=60)
    make_2d_video(world, frames, str(out_dir / "sim_2d.gif"))
    make_3d_video(world, frames, str(out_dir / "sim_3d.gif"))
    print(f"Saved {out_dir / 'sim_2d.gif'} and {out_dir / 'sim_3d.gif'} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
