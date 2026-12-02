
#!/usr/bin/env python3
"""
Three-robot spiral-formation simulation.

Based on the reduced auxiliary-point model discussed in
Wei Ren's dissertation, Chapter 4, Section 4.3.3.

This is a three-robot extension, not an exact reproduction
of the original two-robot numerical results.

Features:
1. Three desired spiral trajectories separated by 120 degrees.
2. Robustly-satisficing tracking controller.
3. Formation progress law.
4. Live Matplotlib dashboard.
5. Saved figures and CSV files.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


# ============================================================
# 1. SIMULATION PARAMETERS
# ============================================================

N_ROBOTS = 3

S_START = 0.0
S_FINAL = 15.0

DESIRED_SEPARATION_M = 10.0

# For three points on an equilateral circle:
# side length = sqrt(3) * radius
FORMATION_RADIUS_M = DESIRED_SEPARATION_M / np.sqrt(3.0)

F_UPPER_BOUND = 0.2
SIGMA_INITIAL_CASES = (0.10, 0.43)

# Explicit modelling assumptions, not all specified numerically
# in the dissertation.
OMEGA_0 = 1.0
DT_S = 0.01
SIMULATION_HORIZON_S = 900.0
V_NOMINAL = 0.020
DELTA = 0.01
B_OFFSET = 0.30

OUTPUT_DIR_DEFAULT = Path("paper_ch4_three_robot_results")


# ============================================================
# 2. DESIRED THREE-ROBOT FORMATION
# ============================================================

def desired_positions(
    s: float,
    omega0: float = OMEGA_0
) -> np.ndarray:
    """
    Desired positions for three robots.

    Returns an array with shape (3, 2).

    The phase angles differ by 120 degrees.
    """

    phases = 2.0 * np.pi * np.arange(N_ROBOTS) / N_ROBOTS
    angles = omega0 * s + phases

    x = FORMATION_RADIUS_M * np.cos(angles)
    y = s + FORMATION_RADIUS_M * np.sin(angles)

    return np.column_stack((x, y))


def desired_position_derivative_s(
    s: float,
    omega0: float = OMEGA_0
) -> np.ndarray:
    """
    Derivative of each desired position with respect to s.
    """

    phases = 2.0 * np.pi * np.arange(N_ROBOTS) / N_ROBOTS
    angles = omega0 * s + phases

    dx_ds = -FORMATION_RADIUS_M * omega0 * np.sin(angles)
    dy_ds = 1.0 + FORMATION_RADIUS_M * omega0 * np.cos(angles)

    return np.column_stack((dx_ds, dy_ds))


# ============================================================
# 3. ROBUSTLY-SATISFICING TRACKING CONTROLLER
# ============================================================

def robustly_satisficing_u(
    z: np.ndarray,
    zd: np.ndarray
) -> np.ndarray:
    """
    Reduced auxiliary-point controller.

    e = z - zd
    u = -0.5 * (||e|| + B_OFFSET) * e

    At zero error, the control is zero.
    """

    error = z - zd
    error_norm = float(np.linalg.norm(error))

    if error_norm < 1e-12:
        return np.zeros(2)

    b = error_norm + B_OFFSET

    return -0.5 * b * error


# ============================================================
# 4. FORMATION ERROR
# ============================================================

def formation_measure(
    z: np.ndarray,
    zd: np.ndarray
) -> float:
    """
    F = sum_i ||z_i - zd_i||^2
    """

    error = z - zd

    return float(np.sum(error ** 2))


# ============================================================
# 5. SIMULATION FOR ONE INITIAL CONDITION
# ============================================================

def simulate_case(
    initial_F: float,
    dt: float,
    duration: float
) -> dict:
    """
    Simulate the three robots for one initial formation error.
    """

    if initial_F <= 0.0:
        raise ValueError("initial_F must be positive.")

    if dt <= 0.0 or duration <= 0.0:
        raise ValueError("dt and duration must be positive.")

    s = S_START
    zd = desired_positions(s)

    # Set the initial total squared error equal to initial_F.
    e0 = np.sqrt(initial_F / N_ROBOTS)

    z = zd.copy()

    # Illustrative initial error directions.
    z[0, 1] += e0
    z[1, 1] -= e0

    nsteps = int(np.ceil(duration / dt))

    times = np.zeros(nsteps + 1)
    s_hist = np.zeros(nsteps + 1)
    F_hist = np.zeros(nsteps + 1)

    error_hist = np.zeros((nsteps + 1, N_ROBOTS))
    position_hist = np.zeros((nsteps + 1, N_ROBOTS, 2))
    desired_hist = np.zeros((nsteps + 1, N_ROBOTS, 2))

    position_hist[0] = z
    desired_hist[0] = zd
    s_hist[0] = s
    F_hist[0] = formation_measure(z, zd)
    error_hist[0] = np.linalg.norm(z - zd, axis=1)

    actual_steps = nsteps

    for k in range(nsteps):

        # Current desired formation.
        zd = desired_positions(s)

        # Tracking errors.
        error = z - zd

        # Formation measure.
        F = formation_measure(z, zd)

        # Compute each robot's control input.
        u = np.vstack([
            robustly_satisficing_u(z[i], zd[i])
            for i in range(N_ROBOTS)
        ])

        # Nominal progress rate.
        nominal_sdot = V_NOMINAL / (DELTA + 1.0)

        if F < 1e-10:
            sdot = nominal_sdot

        else:
            # Partial derivative of F due to z_dot = u.
            F_x_xdot = float(2.0 * np.sum(error * u))

            # Partial derivative of F with respect to s.
            dzd_ds = desired_position_derivative_s(s)
            F_s = float(-2.0 * np.sum(error * dzd_ds))

            # Formation-error-limited progress rate.
            formation_limited_sdot = max(
                0.0,
                (-F_x_xdot)
                / (DELTA + abs(F_s))
                * (F_UPPER_BOUND / F)
            )

            sdot = min(
                nominal_sdot,
                formation_limited_sdot
            )

        # Forward Euler integration.
        z = z + u * dt

        s = min(
            S_FINAL,
            s + max(0.0, sdot) * dt
        )

        # Save the updated state.
        next_index = k + 1
        next_time = next_index * dt
        zd_next = desired_positions(s)

        times[next_index] = next_time
        s_hist[next_index] = s
        F_hist[next_index] = formation_measure(z, zd_next)

        error_hist[next_index] = np.linalg.norm(
            z - zd_next,
            axis=1
        )

        position_hist[next_index] = z
        desired_hist[next_index] = zd_next

        # Stop if the final progress parameter is reached and
        # all tracking errors are sufficiently small.
        if (
            s >= S_FINAL
            and np.max(error_hist[next_index]) < 0.005
        ):
            actual_steps = next_index
            break

    sl = slice(0, actual_steps + 1)

    return {
        "initial_F": float(initial_F),
        "time_s": times[sl],
        "s": s_hist[sl],
        "F": F_hist[sl],
        "errors": error_hist[sl],
        "positions": position_hist[sl],
        "desired": desired_hist[sl],
    }


# ============================================================
# 6. SAVE STATIC FIGURES
# ============================================================

def make_plots(
    results: list[dict],
    outdir: Path
) -> None:

    outdir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 12,
        "figure.titlesize": 15,
    })

    # --------------------------------------------------------
    # Figure 1: desired trajectories
    # --------------------------------------------------------

    s_grid = np.linspace(S_START, S_FINAL, 1800)

    desired_grid = np.array([
        desired_positions(float(s))
        for s in s_grid
    ])

    fig, ax = plt.subplots(
        figsize=(8, 7),
        constrained_layout=True
    )

    styles = ["-", "--", ":"]

    for i in range(N_ROBOTS):
        ax.plot(
            desired_grid[:, i, 0],
            desired_grid[:, i, 1],
            linestyle=styles[i],
            linewidth=1.6,
            label=f"Robot {i + 1}"
        )

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Desired spiral trajectories: three robots")
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend()
    ax.set_xlim(-8, 8)

    fig.savefig(
        outdir / "three_robot_desired_trajectories.png",
        dpi=200
    )
    plt.close(fig)

    # --------------------------------------------------------
    # Figure 2: formation measure
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(10, 6),
        constrained_layout=True
    )

    for result in results:
        ax.plot(
            result["time_s"],
            result["F"],
            linewidth=1.8,
            label=f"Initial F = {result['initial_F']:.2f}"
        )

    ax.axhline(
        F_UPPER_BOUND,
        color="black",
        linestyle="--",
        label=f"Upper bound = {F_UPPER_BOUND}"
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Formation measure F")
    ax.set_title("Formation measure versus time")
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.savefig(
        outdir / "formation_measure.png",
        dpi=200
    )
    plt.close(fig)

    # --------------------------------------------------------
    # Figure 3: individual tracking errors
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        2, 1,
        figsize=(10, 8),
        sharex=True,
        constrained_layout=True
    )

    for ax, result in zip(axes, results):

        for i in range(N_ROBOTS):
            ax.plot(
                result["time_s"],
                result["errors"][:, i],
                label=f"Robot {i + 1}"
            )

        ax.set_ylabel("Tracking error (m)")
        ax.set_title(
            f"Initial formation measure = "
            f"{result['initial_F']:.2f}"
        )
        ax.grid(True, alpha=0.3)
        ax.legend()

    axes[-1].set_xlabel("Time (s)")

    fig.savefig(
        outdir / "tracking_errors.png",
        dpi=200
    )
    plt.close(fig)

    # --------------------------------------------------------
    # Figure 4: progress parameter
    # --------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(10, 6),
        constrained_layout=True
    )

    for result in results:
        ax.plot(
            result["time_s"],
            result["s"],
            linewidth=1.8,
            label=f"Initial F = {result['initial_F']:.2f}"
        )

    ax.axhline(
        S_FINAL,
        color="black",
        linestyle="--",
        label=f"Target s = {S_FINAL}"
    )

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Progress parameter s")
    ax.set_title("Formation progress versus time")
    ax.set_ylim(0, S_FINAL * 1.08)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.savefig(
        outdir / "formation_progress.png",
        dpi=200
    )
    plt.close(fig)


# ============================================================
# 7. LIVE DASHBOARD
# ============================================================

def show_live_dashboard(results: list[dict]) -> None:
    """
    Live dashboard for the three-robot simulation.

    error_lines is explicitly created before update() uses it.
    """

    result_a = results[0]
    result_b = results[1]

    frame_count = min(500, len(result_a["time_s"]))

    frame_indices = np.unique(
        np.linspace(
            0,
            len(result_a["time_s"]) - 1,
            frame_count,
            dtype=int
        )
    )

    s_grid = np.linspace(S_START, S_FINAL, 1800)

    desired_grid = np.array([
        desired_positions(float(s))
        for s in s_grid
    ])

    fig = plt.figure(figsize=(15, 8))

    grid = fig.add_gridspec(
        2, 2,
        width_ratios=(1.1, 1.0),
        hspace=0.35,
        wspace=0.3
    )

    ax_path = fig.add_subplot(grid[:, 0])
    ax_form = fig.add_subplot(grid[0, 1])
    ax_error = fig.add_subplot(grid[1, 1])

    fig.suptitle(
        "Three-robot spiral formation — live simulation",
        fontsize=15
    )

    # Left panel: desired trajectories and current robot positions.
    styles = ["-", "--", ":"]

    for i in range(N_ROBOTS):
        ax_path.plot(
            desired_grid[:, i, 0],
            desired_grid[:, i, 1],
            linestyle=styles[i],
            linewidth=1.6,
            label=f"Robot {i + 1} desired"
        )

    markers, = ax_path.plot(
        [], [],
        "o",
        markersize=8,
        linestyle="None",
        label="Current positions"
    )

    ax_path.set_title("Desired trajectories and current states")
    ax_path.set_xlabel("x (m)")
    ax_path.set_ylabel("y (m)")
    ax_path.set_xlim(-8, 8)
    ax_path.grid(True, alpha=0.3)
    ax_path.legend(fontsize=8)

    # Top-right panel: formation error for both initial cases.
    line_f_a, = ax_form.plot(
        [], [],
        linewidth=1.8,
        label=f"Initial F = {result_a['initial_F']:.2f}"
    )

    line_f_b, = ax_form.plot(
        [], [],
        linestyle="--",
        linewidth=1.8,
        label=f"Initial F = {result_b['initial_F']:.2f}"
    )

    ax_form.axhline(
        F_UPPER_BOUND,
        color="black",
        linestyle=":",
        label="Formation-error bound"
    )

    ax_form.set_title("Formation measure")
    ax_form.set_xlabel("Time (s)")
    ax_form.set_ylabel("F")
    ax_form.set_xlim(
        0,
        max(1.0, float(result_a["time_s"][-1]))
    )
    ax_form.set_ylim(0, max(0.46, float(np.max(result_b["F"])) * 1.1))
    ax_form.grid(True, alpha=0.3)
    ax_form.legend(fontsize=8)

    # Bottom-right panel: tracking error of all three robots.
    error_lines = []

    error_styles = [
        {"linestyle": "-"},
        {"linestyle": "--"},
        {"linestyle": ":"},
    ]

    for i in range(N_ROBOTS):
        line, = ax_error.plot(
            [],
            [],
            linewidth=1.8,
            label=f"Robot {i + 1}",
            **error_styles[i]
        )
        error_lines.append(line)

    ax_error.set_title("Individual tracking errors")
    ax_error.set_xlabel("Time (s)")
    ax_error.set_ylabel("Error (m)")
    ax_error.set_xlim(
        0,
        max(1.0, float(result_a["time_s"][-1]))
    )
    ax_error.set_ylim(
        0,
        max(0.4, float(np.max(result_a["errors"])) * 1.1)
    )
    ax_error.grid(True, alpha=0.3)
    ax_error.legend(fontsize=8)

    status = fig.text(
        0.5,
        0.015,
        "Preparing simulation...",
        ha="center"
    )

    def update(frame_number):

        idx = int(frame_indices[frame_number])

        # History for the first initial condition.
        time_history = result_a["time_s"][:idx + 1]

        # Current positions of all three robots.
        positions = result_a["positions"][idx]
        markers.set_data(
            positions[:, 0],
            positions[:, 1]
        )

        # Formation measure curves.
        line_f_a.set_data(
            time_history,
            result_a["F"][:idx + 1]
        )

        line_f_b.set_data(
            result_b["time_s"][:idx + 1],
            result_b["F"][:idx + 1]
        )

        # Update all three tracking-error lines.
        for i, line in enumerate(error_lines):
            line.set_data(
                time_history,
                result_a["errors"][:idx + 1, i]
            )

        current_time = float(result_a["time_s"][idx])
        current_s = float(result_a["s"][idx])
        current_F = float(result_a["F"][idx])

        status.set_text(
            f"Time = {current_time:.1f} s"
            f" | s = {current_s:.3f}/{S_FINAL:.1f}"
            f" | F = {current_F:.4f}"
            f" | Bound = {F_UPPER_BOUND:.2f}"
        )

        return (
            markers,
            line_f_a,
            line_f_b,
            *error_lines,
            status
        )

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frame_indices),
        interval=25,
        blit=False,
        repeat=False,
        cache_frame_data=False
    )

    # Keep the animation object alive while the window is open.
    fig._live_spiral_animation = animation

    plt.show()


# ============================================================
# 8. SAVE CSV DATA
# ============================================================

def save_csv(
    results: list[dict],
    outdir: Path
) -> None:

    outdir.mkdir(parents=True, exist_ok=True)

    for result in results:

        n = len(result["time_s"])

        position_data = result["positions"].reshape(n, 2 * N_ROBOTS)

        data = np.column_stack((
            result["time_s"],
            result["s"],
            result["F"],
            result["errors"],
            position_data
        ))

        header = [
            "time_s",
            "s",
            "F",
            "error_robot1_m",
            "error_robot2_m",
            "error_robot3_m",
        ]

        for i in range(N_ROBOTS):
            header.extend([
                f"x{i + 1}_m",
                f"y{i + 1}_m"
            ])

        filename = (
            outdir /
            f"case_initial_F_{result['initial_F']:.2f}.csv"
        )

        np.savetxt(
            filename,
            data,
            delimiter=",",
            header=",".join(header),
            comments=""
        )


# ============================================================
# 9. MAIN PROGRAM
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description="Three-robot spiral-formation simulation"
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=OUTPUT_DIR_DEFAULT,
        help="Output directory for plots and CSV files"
    )

    parser.add_argument(
        "--dt",
        type=float,
        default=DT_S,
        help="Integration step in seconds"
    )

    parser.add_argument(
        "--duration",
        type=float,
        default=SIMULATION_HORIZON_S,
        help="Simulation duration in seconds"
    )

    parser.add_argument(
        "--no-live",
        action="store_true",
        help="Save results without opening the live dashboard"
    )

    args = parser.parse_args()

    if args.dt <= 0 or args.duration <= 0:
        parser.error("--dt and --duration must be positive")

    print("=" * 60)
    print("THREE-ROBOT SPIRAL FORMATION SIMULATION")
    print("=" * 60)
    print(f"Number of robots: {N_ROBOTS}")
    print("Phase separation: 120 degrees")
    print(f"Desired separation: {DESIRED_SEPARATION_M:.2f} m")
    print(f"Formation radius: {FORMATION_RADIUS_M:.4f} m")
    print(f"Integration step: {args.dt:.4f} s")
    print(f"Simulation duration: {args.duration:.2f} s")
    print()

    results = []

    for initial_F in SIGMA_INITIAL_CASES:

        print(f"Simulating initial F = {initial_F:.2f} ...")

        result = simulate_case(
            initial_F=initial_F,
            dt=args.dt,
            duration=args.duration
        )

        results.append(result)

        print(
            f"  Final s = {result['s'][-1]:.4f}"
            f" | Final F = {result['F'][-1]:.6f}"
            f" | Time = {result['time_s'][-1]:.2f} s"
        )

    make_plots(results, args.out)
    save_csv(results, args.out)

    print()
    print(f"Plots and CSV files saved in:\n{args.out.resolve()}")
    print()
    print("Note: this three-robot version extends the paper's")
    print("two-robot example. Some numerical parameters are assumptions.")

    if not args.no_live:
        print()
        print("Opening live dashboard. Close the window to exit.")
        show_live_dashboard(results)


if __name__ == "__main__":
    main()
