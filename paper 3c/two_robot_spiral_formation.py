#!/usr/bin/env python3
"""Paper-informed two-robot spiral-formation simulation.

Based on Wei Ren dissertation, Chapter 4, Section 4.3.3 (Figures 4.10-4.14).

Implements the reduced auxiliary-point integrator used in the derivation:
    z_i_dot = u_i, z_i = [x_hi, y_hi]
with the paper's quadratic tracking CLF and a robustly-satisficing controller
specialized to f=0, g=I, R=I, sigma_i(V_i)=V_i**2, and selection nu_i=0.

The dissertation does not specify all numerical choices needed for a unique
reproduction (including omega_0, delta, v_0, and the b_i selection offset).
Those are labeled explicit assumptions below. The script is paper-informed,
not an exact numerical reproduction of the author's unpublished setup.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# --------------------------- paper scenario ---------------------------
N_ROBOTS = 2
S_START = 0.0
S_FINAL = 15.0
DESIRED_SEPARATION_M = 10.0
FORMATION_RADIUS_M = DESIRED_SEPARATION_M / 2.0
F_UPPER_BOUND = 0.2
SIGMA_INITIAL_CASES = (0.1, 0.43)  # formation measure F(x(0),s(0))

# ----------------------- explicit assumptions -------------------------
# omega_0 is not numerically stated in the Chapter 4.3.3 description.
OMEGA_0 = 1.0                  # rad per unit s; illustrative
DT_S = 0.01                    # numerical integration step
SIMULATION_HORIZON_S = 900.0
V_NOMINAL = 0.020               # nominal formation-centre speed (m/s), assumed
DELTA = 0.01                    # positive regularizer in Eq. (4.30), assumed
B_OFFSET = 0.30                 # positive b_i margin above lower bound, assumed

OUTPUT_DIR_DEFAULT = Path("paper_ch4_two_robot_live_results")


def desired_positions(s: float, omega0: float = OMEGA_0) -> np.ndarray:
    """Desired auxiliary-point positions for robot 1 and robot 2, shape (2,2)."""
    theta = omega0 * s
    return np.array([
        [FORMATION_RADIUS_M * np.cos(theta), s + FORMATION_RADIUS_M * np.sin(theta)],
        [-FORMATION_RADIUS_M * np.cos(theta), s - FORMATION_RADIUS_M * np.sin(theta)],
    ], dtype=float)


def desired_position_derivative_s(s: float, omega0: float = OMEGA_0) -> np.ndarray:
    """d z_i^d / ds, shape (2,2)."""
    theta = omega0 * s
    return np.array([
        [-FORMATION_RADIUS_M * omega0 * np.sin(theta), 1.0 + FORMATION_RADIUS_M * omega0 * np.cos(theta)],
        [FORMATION_RADIUS_M * omega0 * np.sin(theta), 1.0 - FORMATION_RADIUS_M * omega0 * np.cos(theta)],
    ], dtype=float)


def robustly_satisficing_u(z: np.ndarray, zd: np.ndarray) -> np.ndarray:
    """One specific robustly-satisficing selection for the reduced robot model.

    For V=0.5*e.T*e, f=0, g=I, R=I and l=sigma(V)=V**2,
    Eq. (4.22)'s lower bound becomes b_bar(e)=||e||. Choose b=b_bar+B_OFFSET
    and the admissible robust selector nu=0. Then Eq. (4.31) gives
        u = -alpha_1 = -0.5*b*e.
    At e=0, define u=0.
    """
    e = z - zd
    e_norm = float(np.linalg.norm(e))
    if e_norm < 1e-12:
        return np.zeros(2)
    b = e_norm + B_OFFSET
    return -0.5 * b * e


def formation_measure(z: np.ndarray, zd: np.ndarray) -> float:
    """Paper's example uses F=2 sum(V_i); V_i=0.5||z_i-zd_i||^2."""
    error = z - zd
    return float(np.sum(error * error))


def simulate_case(initial_F: float) -> dict[str, np.ndarray | float]:
    """Simulate one initial formation measure case, using Eq. (4.30) progress law."""
    if initial_F <= 0:
        raise ValueError("initial_F must be positive")

    # Choose equal-magnitude initial offset for the two agents so sum(e_i^2)=F0.
    e0 = np.sqrt(initial_F / 2.0)
    s = S_START
    zd = desired_positions(s)
    z = zd.copy()
    # Place the illustrative initial position errors along y so both live markers
    # remain visible inside Figure 4.10's fixed x-range [-5, 5]. The paper does
    # not specify the exact initial error directions.
    z[0, 1] += e0
    z[1, 1] -= e0

    nsteps = int(np.ceil(SIMULATION_HORIZON_S / DT_S))
    times = np.zeros(nsteps + 1)
    s_hist = np.zeros(nsteps + 1)
    F_hist = np.zeros(nsteps + 1)
    err_hist = np.zeros((nsteps + 1, N_ROBOTS))
    pos_hist = np.zeros((nsteps + 1, N_ROBOTS, 2))
    desired_hist = np.zeros((nsteps + 1, N_ROBOTS, 2))

    pos_hist[0] = z
    desired_hist[0] = zd
    s_hist[0] = s
    F_hist[0] = formation_measure(z, zd)
    err_hist[0] = np.linalg.norm(z - zd, axis=1)

    actual_steps = nsteps
    for k in range(nsteps):
        t = k * DT_S
        zd = desired_positions(s)
        e = z - zd
        F = formation_measure(z, zd)

        # Pointwise CLF-stabilizing controls in the transformed coordinates.
        u = np.vstack([robustly_satisficing_u(z[i], zd[i]) for i in range(N_ROBOTS)])

        # Eq. (4.30): use nominal progress limit and formation-error limit.
        # The centre trajectory x_h0(s)=[0,s], so ||dx_h0/ds||=1.
        nominal_sdot = V_NOMINAL / (DELTA + 1.0)
        if F < 1e-10:
            # Avoid numerical deadlock at exact zero error. This is only a numerical guard.
            sdot = nominal_sdot
        else:
            F_x_xdot = float(2.0 * np.sum(e * u))  # partial F/partial z times z_dot
            dzd_ds = desired_position_derivative_s(s)
            F_s = float(-2.0 * np.sum(e * dzd_ds))
            # Choose sigma(F)=F, a class-K choice; sigma_i(V_i)=V_i^2 above.
            formation_limited_sdot = max(0.0, (-F_x_xdot) / (DELTA + abs(F_s)) * (F_UPPER_BOUND / F))
            sdot = min(nominal_sdot, formation_limited_sdot)

        # Forward Euler on z_dot = u and the formation parameter s.
        z = z + u * DT_S
        s = min(S_FINAL, s + max(0.0, sdot) * DT_S)

        t_next = (k + 1) * DT_S
        zd_next = desired_positions(s)
        times[k + 1] = t_next
        s_hist[k + 1] = s
        F_hist[k + 1] = formation_measure(z, zd_next)
        err_hist[k + 1] = np.linalg.norm(z - zd_next, axis=1)
        pos_hist[k + 1] = z
        desired_hist[k + 1] = zd_next

        if s >= S_FINAL and max(err_hist[k + 1]) < 0.005:
            actual_steps = k + 1
            break

    sl = slice(0, actual_steps + 1)
    result = {
        "initial_F": float(initial_F),
        "time_s": times[sl],
        "s": s_hist[sl],
        "F": F_hist[sl],
        "errors": err_hist[sl],
        "positions": pos_hist[sl],
        "desired": desired_hist[sl],
    }
    return result


def make_plots(results: list[dict], outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "figure.titlesize": 16})

    # Figure 4.10: plot the DESIRED trajectories only, as in the dissertation.
    # The paper deliberately uses x=-5..5 and y=-5..20 (unequal axis scales).
    # Do not set equal aspect: that expands the x-range and distorts the paper's layout.
    s_grid = np.linspace(S_START, 15.0, 1800)
    dgrid = np.array([desired_positions(float(s)) for s in s_grid])
    fig, ax = plt.subplots(figsize=(8.2, 7.0), constrained_layout=True)
    ax.plot(dgrid[:, 0, 0], dgrid[:, 0, 1], "k-", linewidth=1.35, label="robot #1")
    ax.plot(dgrid[:, 1, 0], dgrid[:, 1, 1], "k-.", linewidth=1.25, label="robot #2")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("The desired trajectories for robot #1 and #2")
    ax.set_xlim(-5.0, 5.0)
    ax.set_ylim(-5.0, 20.0)
    ax.set_aspect("auto")
    ax.grid(True, linestyle=":", linewidth=0.8, alpha=0.7)
    ax.legend(loc="upper right", fontsize=9)
    fig.savefig(outdir / "figure_4_10_two_robot_spiral.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Plot B: formation measure for both initial error conditions.
    fig, ax = plt.subplots(figsize=(10.5, 6.2), constrained_layout=True)
    for res in results:
        ax.plot(res["time_s"], res["F"], linewidth=2.0,
                label=f"Initial F = {res['initial_F']:.2f}")
    ax.axhline(F_UPPER_BOUND, color="black", linestyle="--", linewidth=1.7,
               label=f"Upper bound $F_U={F_UPPER_BOUND}$")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Formation measure $F(x,s)$")
    ax.set_title("Formation error bound (paper Figures 4.11 and 4.13 analogue)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.savefig(outdir / "figure_4_11_13_formation_measure.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Plot C: individual tracking errors for both conditions.
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 8.0), sharex=True, constrained_layout=True)
    for ax, res in zip(axes, results):
        ax.plot(res["time_s"], res["errors"][:, 0], linewidth=1.9, label="Robot 1 error")
        ax.plot(res["time_s"], res["errors"][:, 1], linewidth=1.9, label="Robot 2 error")
        ax.set_ylabel("Tracking error (m)")
        ax.set_title(f"Initial formation measure F(0) = {res['initial_F']:.2f}")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Individual robot tracking errors (paper Figures 4.12 and 4.14 analogue)")
    fig.savefig(outdir / "figure_4_12_14_tracking_errors.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Plot D: formation progress parameter s(t).
    fig, ax = plt.subplots(figsize=(10.5, 5.8), constrained_layout=True)
    for res in results:
        ax.plot(res["time_s"], res["s"], linewidth=2.0,
                label=f"Initial F = {res['initial_F']:.2f}")
    ax.axhline(S_FINAL, color="black", linestyle="--", linewidth=1.2, label="$s_2=5$")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Formation parameter $s(t)$")
    ax.set_title("Progress of the virtual formation centre")
    ax.set_ylim(bottom=0, top=S_FINAL * 1.08)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.savefig(outdir / "formation_progress_s.png", dpi=220, bbox_inches="tight")
    plt.close(fig)



def show_live_dashboard(results: list[dict]) -> None:
    """Open an interactive Matplotlib animation; also updates live error plots.

    Figure 4.10's desired curves use exactly the paper's ranges x=[-5,5],
    y=[-5,20] and are shown over s in [0,15]. The moving markers and right-hand
    graphs are live visual aids. The actual simulated manoeuvre progresses only
    over s in [0,5], as specified in the text.
    """
    r_below = results[0]  # initial formation measure F(0)=0.10
    r_above = results[1]  # initial formation measure F(0)=0.43

    # Limit frames for a smooth, reasonably short live playback.
    frame_count = min(500, len(r_below["time_s"]))
    frame_indices = np.unique(np.linspace(
        0, len(r_below["time_s"]) - 1, frame_count, dtype=int
    ))

    # Desired path for Fig. 4.10: the paper plots it up to s=15 to reveal shape.
    s_grid = np.linspace(0.0, 15.0, 1800)
    dgrid = np.array([desired_positions(float(ss)) for ss in s_grid])

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "figure.titlesize": 16})
    fig = plt.figure(figsize=(15.5, 8.4))
    gs = fig.add_gridspec(
        2, 2, width_ratios=(1.08, 1.0), height_ratios=(1.0, 1.0),
        left=0.07, right=0.98, top=0.88, bottom=0.11,
        wspace=0.30, hspace=0.34,
    )
    ax_path = fig.add_subplot(gs[:, 0])
    ax_form = fig.add_subplot(gs[0, 1])
    ax_track = fig.add_subplot(gs[1, 1])
    fig.suptitle(
        "Chapter 4, Section 4.3.3 — live two-robot spiral formation\n"
        "Figure 4.10 trajectory geometry with live simulation indicators",
        y=0.96,
    )

    # Left: corrected Fig. 4.10 geometry. Avoid equal-aspect, which changes x limits.
    ax_path.plot(dgrid[:, 0, 0], dgrid[:, 0, 1], "k-", lw=1.5, label="robot #1")
    ax_path.plot(dgrid[:, 1, 0], dgrid[:, 1, 1], "k-.", lw=1.35, label="robot #2")
    # Live markers show current actual auxiliary-point states, not extra full tracks.
    markers, = ax_path.plot([], [], "o", color="tab:blue", ms=7, mec="white", mew=0.6,
                            linestyle="None", label="current robot states")
    ax_path.set_title("The desired trajectories for robot #1 and #2")
    ax_path.set_xlabel("x (m)")
    ax_path.set_ylabel("y (m)")
    ax_path.set_xlim(-5.0, 5.0)
    ax_path.set_ylim(-5.0, 20.0)
    ax_path.set_aspect("auto")
    ax_path.grid(True, linestyle=":", lw=0.8, alpha=0.7)
    ax_path.legend(loc="upper right", fontsize=8)

    # Top right: live formation measure comparison. The paper shows these cases
    # separately, so this is a combined live comparison rather than an exact paper panel.
    f1, = ax_form.plot([], [], color="tab:blue", lw=1.9,
                       label="initial F = 0.10")
    f2, = ax_form.plot([], [], color="tab:orange", lw=1.8, linestyle="--",
                       label="initial F = 0.43")
    ax_form.axhline(F_UPPER_BOUND, color="black", linestyle=":", lw=1.5,
                    label=f"bound $F_U={F_UPPER_BOUND}$")
    ax_form.set_title("Live formation measure")
    ax_form.set_xlabel("Time (s)")
    ax_form.set_ylabel("$F(x,s)$")
    ax_form.set_xlim(0.0, max(350.0, float(r_below["time_s"][-1])))
    ax_form.set_ylim(0.0, 0.46)
    ax_form.grid(True, alpha=0.3)
    ax_form.legend(loc="upper right", fontsize=8)

    # Bottom right: current individual errors for the F(0)=0.10 run.
    e1, = ax_track.plot([], [], color="tab:blue", lw=1.8, label="robot #1 error")
    e2, = ax_track.plot([], [], color="tab:orange", lw=1.8, linestyle="--",
                        label="robot #2 error")
    ax_track.set_title("Live individual tracking errors (initial F = 0.10)")
    ax_track.set_xlabel("Time (s)")
    ax_track.set_ylabel("Tracking error (m)")
    ax_track.set_xlim(0.0, max(350.0, float(r_below["time_s"][-1])))
    max_err = float(np.max(r_below["errors"]))
    ax_track.set_ylim(0.0, max(0.4, max_err * 1.1))
    ax_track.grid(True, alpha=0.3)
    ax_track.legend(loc="upper right", fontsize=8)

    status = fig.text(0.5, 0.045, "Preparing live graph…", ha="center", va="center", fontsize=10)

    def update(frame_number):
        idx = int(frame_indices[frame_number])
        t = r_below["time_s"][:idx + 1]

        # Current actual points from numerical simulation (F0=0.10 case).
        p = r_below["positions"][idx]
        markers.set_data(p[:, 0], p[:, 1])

        # Reveal both formation-measure histories progressively.
        f1.set_data(t, r_below["F"][:idx + 1])
        f2.set_data(r_above["time_s"][:idx + 1], r_above["F"][:idx + 1])
        e1.set_data(t, r_below["errors"][:idx + 1, 0])
        e2.set_data(t, r_below["errors"][:idx + 1, 1])

        current_t = float(r_below["time_s"][idx])
        current_s = float(r_below["s"][idx])
        current_F = float(r_below["F"][idx])
        status.set_text(
            f"Simulation time = {current_t:.1f} s | formation progress s = {current_s:.3f} / 5 "
            f"| F = {current_F:.4f} | bound = {F_UPPER_BOUND:.2f}"
        )
        return markers, f1, f2, e1, e2, status

    animation = FuncAnimation(
        fig, update, frames=len(frame_indices), interval=25,
        blit=False, repeat=False, cache_frame_data=False,
    )
    # Keep a live reference so Matplotlib doesn't garbage-collect the animation.
    fig._live_spiral_animation = animation
    plt.show()


def main() -> None:
    global DT_S, SIMULATION_HORIZON_S
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR_DEFAULT,
                        help="directory for figures and CSV output")
    parser.add_argument("--dt", type=float, default=DT_S,
                        help="integration step in seconds (default: 0.01)")
    parser.add_argument("--duration", type=float, default=SIMULATION_HORIZON_S,
                        help="simulation duration in seconds (default: 350)")
    parser.add_argument("--no-live", action="store_true",
                        help="save PNG/CSV outputs without opening the live Matplotlib window")
    args = parser.parse_args()
    if args.dt <= 0 or args.duration <= 0:
        parser.error("--dt and --duration must be positive")

    DT_S = args.dt
    SIMULATION_HORIZON_S = args.duration

    results = [simulate_case(F0) for F0 in SIGMA_INITIAL_CASES]
    make_plots(results, args.out)

    # Save CSVs for calculating/reporting values from the plotted runs.
    for res in results:
        fname = args.out / f"case_initial_F_{res['initial_F']:.2f}.csv"
        matrix = np.column_stack((res["time_s"], res["s"], res["F"], res["errors"],
                                  res["positions"].reshape(len(res["time_s"]), 4)))
        header = "time_s,s,F,error_robot1_m,error_robot2_m,x1_h_m,y1_h_m,x2_h_m,y2_h_m"
        np.savetxt(fname, matrix, delimiter=",", header=header, comments="")
        end_idx = -1
        print(f"Initial F={res['initial_F']:.2f}: final s={res['s'][end_idx]:.4f}, "
              f"final F={res['F'][end_idx]:.6f}, simulated time={res['time_s'][end_idx]:.2f} s")

    print(f"\nPlots and CSV files saved in: {args.out.resolve()}")
    print("NOTE: omega_0, delta, v_0 and b-offset are explicit assumptions, not reported values.")
    print("Figure 4.10 corrected: x-axis [-5, 5], y-axis [-5, 20], desired trajectories only.")
    if not args.no_live:
        print("Opening live Matplotlib dashboard. Close the figure window to exit.")
        show_live_dashboard(results)


if __name__ == "__main__":
    main()
