#!/usr/bin/env python3
"""Live Matplotlib visualization of a nine-spacecraft formation.

Correct geometry:
  - Mothership: (0, 0, 1000) m
  - Eight daughter spacecraft: equally spaced on a radius-500 m circle in z=0
  - Daughter formation rotates from 0 to 45 degrees about the inertial z-axis
    over 600 seconds.

This is a kinematic visualization with a first-order position-tracking model,
not the full 6-DOF spacecraft dynamics/controller in the dissertation.
"""

import argparse
import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ---------------------------------------------------------------------
# Simulation settings
# ---------------------------------------------------------------------
N_DAUGHTERS = 8
N_SPACECRAFT = N_DAUGHTERS + 1
RADIUS_M = 500.0
MOTHERSHIP_HEIGHT_M = 1000.0
ROTATION_DEG = 45.0
ROTATION_DURATION_S = 300.0
SETTLING_DURATION_S = 150.0
DURATION_S = ROTATION_DURATION_S + SETTLING_DURATION_S
DT = 0.5
TRACKING_TIME_CONSTANT_S = 22.0
ANIMATION_INTERVAL_MS = 35

# Initial position offsets (m): mothership, then daughters 1 through 8.
# These are illustrative initial errors, not reported paper parameters.
INITIAL_OFFSETS = np.array([
    [0.0,   0.0,   0.0],
    [28.0, -15.0,  12.0],
    [-20.0, 24.0, -10.0],
    [14.0, 18.0,  22.0],
    [-25.0, -12.0, -18.0],
    [10.0, -27.0,   8.0],
    [20.0, 10.0,  -25.0],
    [-14.0, 25.0,  14.0],
    [22.0, -8.0,  18.0],
], dtype=float)


def rotation_z(theta_rad: float) -> np.ndarray:
    """Active rotation matrix about the inertial z-axis."""
    c = math.cos(theta_rad)
    s = math.sin(theta_rad)
    return np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ])


def make_daughter_slots() -> np.ndarray:
    """Eight desired daughter positions in the plane z=0 at radius 500 m."""
    angles = np.linspace(0.0, 2.0 * np.pi, N_DAUGHTERS, endpoint=False)
    return np.column_stack((
        RADIUS_M * np.cos(angles),
        RADIUS_M * np.sin(angles),
        np.zeros(N_DAUGHTERS),
    ))


DAUGHTER_SLOTS = make_daughter_slots()
MOTHERSHIP_POSITION = np.array([0.0, 0.0, MOTHERSHIP_HEIGHT_M])


def commanded_angle(t_s: float) -> float:
    """Linear commanded rotation from 0 to 45 degrees over 600 seconds, then held fixed."""
    fraction = np.clip(t_s / ROTATION_DURATION_S, 0.0, 1.0)
    return math.radians(ROTATION_DEG) * float(fraction)


def desired_positions(t_s: float) -> np.ndarray:
    """Return target positions: mothership first, then the eight daughters."""
    theta = commanded_angle(t_s)
    rotated_daughters = DAUGHTER_SLOTS @ rotation_z(theta).T
    # The mothership lies on the z-axis, 1000 m above the daughter plane.
    # Rotation around that axis does not move the mothership.
    return np.vstack((MOTHERSHIP_POSITION, rotated_daughters))


def mean_position_error(actual: np.ndarray, desired: np.ndarray) -> tuple[float, np.ndarray]:
    errors = np.linalg.norm(actual - desired, axis=1)
    return float(np.mean(errors)), errors


def run_animation(snapshot_time: float | None = None, save_path: str | None = None) -> None:
    """Run the live plot, or save a static snapshot at a chosen simulation time."""
    steps = int(round(DURATION_S / DT))
    final_frame = int(np.clip(round((snapshot_time or 0.0) / DT), 0, steps)) if snapshot_time is not None else steps

    desired0 = desired_positions(0.0)
    actual = desired0 + INITIAL_OFFSETS
    histories = [[p.copy()] for p in actual]
    time_history = [0.0]
    mean_error_0, _ = mean_position_error(actual, desired0)
    error_history = [mean_error_0]
    last_processed_frame = 0

    # Figure intentionally has generous top margin so the main title is visible.
    fig = plt.figure(figsize=(15, 8.5))
    grid = fig.add_gridspec(1, 2, left=0.055, right=0.985, bottom=0.115,
                            top=0.86, wspace=0.28, width_ratios=(1.05, 1.25))
    ax3d = fig.add_subplot(grid[0, 0], projection="3d")
    axerr = fig.add_subplot(grid[0, 1])

    fig.suptitle(
        "Nine-spacecraft formation: live Matplotlib visualization\n"
        "45° rotation over 600 s, followed by 300 s settling",
        fontsize=16, y=0.965,
    )
    ax3d.set_title("Live 3D formation", fontsize=13, pad=14)
    axerr.set_title("Live position tracking error", fontsize=13, pad=14)

    # Daughter plane/circle guides.
    circle_angles = np.linspace(0.0, 2.0 * np.pi, 361)
    ax3d.plot(
        RADIUS_M * np.cos(circle_angles),
        RADIUS_M * np.sin(circle_angles),
        np.zeros_like(circle_angles),
        color="gray", linestyle=":", linewidth=1.0, alpha=0.75,
        label="Daughter plane (z=0)",
    )

    # Desired points and actual points.
    desired0 = desired_positions(0.0)
    desired_artist = ax3d.scatter(
        desired0[:, 0], desired0[:, 1], desired0[:, 2],
        marker="x", s=50, color="green", linewidths=1.8,
        label="Desired positions",
    )
    mother_artist = ax3d.scatter(
        [actual[0, 0]], [actual[0, 1]], [actual[0, 2]],
        marker="*", s=190, color="tab:blue", edgecolors="black",
        linewidths=0.4, label="Mothership actual",
    )
    daughters_artist = ax3d.scatter(
        actual[1:, 0], actual[1:, 1], actual[1:, 2],
        marker="o", s=42, color="tab:orange", label="Daughter actual positions",
    )

    # Light trajectories show how actual positions follow desired positions.
    path_lines = []
    for idx in range(N_SPACECRAFT):
        line, = ax3d.plot([], [], [], linewidth=1.0, alpha=0.5)
        path_lines.append(line)

    ax3d.set_xlabel("X (m)", labelpad=8)
    ax3d.set_ylabel("Y (m)", labelpad=8)
    ax3d.set_zlabel("Z (m)", labelpad=8)
    ax3d.set_xlim(-650, 650)
    ax3d.set_ylim(-650, 650)
    ax3d.set_zlim(-100, 1200)
    ax3d.set_box_aspect((1.0, 1.0, 1.12))
    ax3d.view_init(elev=28, azim=-60)
    ax3d.legend(loc="upper left", fontsize=8)
    ax3d.grid(True, alpha=0.4)

    # Tracking-error plot: full 600-second horizontal axis remains visible.
    err_line, = axerr.plot(time_history, error_history, linewidth=2.2, label="Mean error")
    current_err_point, = axerr.plot([0.0], [mean_error_0], marker="o", markersize=5,
                                    color="tab:red", label="Current time")
    axerr.set_xlabel("Simulation time (s)")
    axerr.set_ylabel("Mean position error (m)")
    axerr.set_xlim(0.0, DURATION_S)
    axerr.set_ylim(bottom=0.0)
    axerr.grid(True, alpha=0.3)
    axerr.legend(loc="upper right")

    status = fig.text(0.5, 0.045, "", ha="center", va="center", fontsize=10)

    def update(frame: int):
        nonlocal actual, last_processed_frame
        frame = int(np.clip(frame, 0, steps))

        # Apply the tracker once for each elapsed simulation step, even if the
        # animation renderer asks for a frame more than once.
        for k in range(last_processed_frame + 1, frame + 1):
            t_s = k * DT
            target_k = desired_positions(t_s)
            # Exact discrete-time update for a first-order tracker.
            # Once the rotation reaches 45 degrees at 600 s, the target stays
            # fixed and the tracking error decays toward zero during settling.
            alpha = 1.0 - math.exp(-DT / TRACKING_TIME_CONSTANT_S)
            actual += (target_k - actual) * alpha
            for idx in range(N_SPACECRAFT):
                histories[idx].append(actual[idx].copy())
            mean_err_k, _ = mean_position_error(actual, target_k)
            time_history.append(t_s)
            error_history.append(mean_err_k)
        last_processed_frame = max(last_processed_frame, frame)

        t_s = frame * DT
        target = desired_positions(t_s)
        mean_err, errors = mean_position_error(actual, target)
        theta_deg = math.degrees(commanded_angle(t_s))

        desired_artist._offsets3d = (target[:, 0], target[:, 1], target[:, 2])
        mother_artist._offsets3d = ([actual[0, 0]], [actual[0, 1]], [actual[0, 2]])
        daughters_artist._offsets3d = (actual[1:, 0], actual[1:, 1], actual[1:, 2])

        for idx, line in enumerate(path_lines):
            xyz = np.asarray(histories[idx])
            line.set_data(xyz[:, 0], xyz[:, 1])
            line.set_3d_properties(xyz[:, 2])

        err_line.set_data(time_history, error_history)
        current_err_point.set_data([t_s], [mean_err])
        axerr.set_ylim(0.0, max(5.0, max(error_history) * 1.08))
        status.set_text(
            f"t = {t_s:.1f} s | commanded rotation = {theta_deg:.2f}° | "
            f"mean tracking error = {mean_err:.2f} m | max spacecraft error = {np.max(errors):.2f} m"
        )
        return [desired_artist, mother_artist, daughters_artist, *path_lines,
                err_line, current_err_point, status]

    # For a static preview, process directly without opening a GUI animation.
    if snapshot_time is not None:
        update(final_frame)
        fig.canvas.draw()
        output = save_path or f"nine_spacecraft_snapshot_{snapshot_time:.0f}s.png"
        fig.savefig(output, dpi=200, bbox_inches="tight")
        print(f"Saved snapshot: {output}")
        print(status.get_text())
        plt.close(fig)
        return

    animation = FuncAnimation(
        fig, update, frames=range(steps + 1), init_func=lambda: update(0),
        interval=ANIMATION_INTERVAL_MS, blit=False, repeat=False,
        cache_frame_data=False,
    )
    # Keep a live reference so Matplotlib does not garbage-collect the animation.
    fig._formation_animation = animation
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        print(f"Saved initial figure layout: {save_path}")
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--snapshot-time", type=float, default=None,
        help="save a static graph at this simulation time (seconds), e.g. --snapshot-time 134",
    )
    parser.add_argument("--save", type=str, default=None, help="optional PNG output path")
    args = parser.parse_args()
    if args.snapshot_time is not None and args.snapshot_time < 0:
        parser.error("--snapshot-time must be nonnegative")
    run_animation(snapshot_time=args.snapshot_time, save_path=args.save)


if __name__ == "__main__":
    main()
