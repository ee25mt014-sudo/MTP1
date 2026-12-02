
"""
Three-drone formation control with one packet-dropping communication link.

Improved plotting version:
    Figure 1: Drone trajectories for all three strategies.
    Figure 2: Direct pairwise-distance comparison.
    Figure 3: Formation RMSE (full simulation and first 3 seconds).
    Figure 4: BLUE estimation error with packet-loss intervals.

The original simulation equations, parameters, initial positions,
and control strategies are preserved.

Source limitations:
- The paper's Eq. (12) has a sign inconsistency with Eqs. (9)-(11).
  This code uses the negative sign obtained from Eq. (9).
- Eq. (19), referenced by Table 2, is missing from the supplied PDF.
- The exact linear-combination transmission formula in Section 7.4
  is not printed in the supplied PDF.
- Therefore, blue_estimate is a transparent BLUE/LS reconstruction
  using currently healthy links, not a claim of exact reproduction
  of the missing Eq. (19).

Requirements:
    pip install numpy matplotlib

Run:
    python three_drone_packet_loss_clear.py
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt


# ================================================================
# 1. SIMULATION PARAMETERS
# ================================================================

DT = 0.02
SIM_TIME = 20.0
STEPS = int(SIM_TIME / DT)

N = 3

K_CONTROL = 1.0

MEASUREMENT_STD = 0.015
MEASUREMENT_VARIANCE = MEASUREMENT_STD ** 2

# Desired equilateral-triangle formation (metres).
D_DES = np.array([
    [0.0, 0.0],
    [2.0, 0.0],
    [1.0, np.sqrt(3.0)]
], dtype=float)

# Initial drone positions (metres).
X0 = np.array([
    [0.20, 0.10],
    [2.40, -0.10],
    [0.80, 1.90]
], dtype=float)

# Communication edges.
# Measurement orientation: x_i - x_j.
EDGES = [
    (0, 1),
    (0, 2),
    (1, 2)
]

# Failed communication link: Drone 1 -- Drone 2.
FAILED_EDGE = (0, 1)

# Periodic packet-loss configuration.
LOSS_PERIOD_STEPS = 10
LOSS_DURATION_STEPS = 3

RNG_SEED = 7


# ================================================================
# 2. GRAPH AND MST UTILITIES
# ================================================================

def adjacency_from_edges(n, edges):

    A = np.zeros((n, n), dtype=int)

    for i, j in edges:
        A[i, j] = 1
        A[j, i] = 1

    return A


def incidence_matrix(n, edges):

    H = np.zeros((len(edges), n), dtype=float)

    for row, (i, j) in enumerate(edges):
        H[row, i] = 1.0
        H[row, j] = -1.0

    return H


def kruskal_mst(n, healthy_edges, weights):

    parent = list(range(n))

    def find(a):

        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]

        return a

    tree = []

    sorted_edges = sorted(
        healthy_edges,
        key=lambda e: weights[tuple(sorted(e))]
    )

    for i, j in sorted_edges:

        ri = find(i)
        rj = find(j)

        if ri != rj:

            parent[ri] = rj
            tree.append((i, j))

        if len(tree) == n - 1:
            break

    if len(tree) == n - 1:
        return tree

    return []


def is_packet_lost(k):

    phase = k % LOSS_PERIOD_STEPS

    return phase < LOSS_DURATION_STEPS


# ================================================================
# 3. RELATIVE-POSITION MEASUREMENTS
# ================================================================

def measure_edges(x, edges, rng):

    result = {}

    for edge in edges:

        i, j = edge

        noise = rng.normal(
            0.0,
            MEASUREMENT_STD,
            size=2
        )

        result[edge] = x[i] - x[j] + noise

    return result


def desired_relative(i, j):

    return D_DES[i] - D_DES[j]


# ================================================================
# 4. REFERENCE-ANCHORED BLUE ESTIMATION
# ================================================================

def blue_position_estimate(
    available_measurements,
    n=N,
    anchor=0
):

    unknown_nodes = [
        i for i in range(n)
        if i != anchor
    ]

    node_to_col = {
        node: col
        for col, node in enumerate(unknown_nodes)
    }

    rows = []
    values = []

    for (i, j), z in available_measurements.items():

        row = np.zeros(
            len(unknown_nodes),
            dtype=float
        )

        if i != anchor:
            row[node_to_col[i]] += 1.0

        if j != anchor:
            row[node_to_col[j]] -= 1.0

        rows.append(row)
        values.append(z)

    if len(rows) < len(unknown_nodes):

        raise ValueError(
            "Not enough independent healthy measurements."
        )

    Hb = np.vstack(rows)
    Z = np.vstack(values)

    # Equal independent measurement variance:
    # BLUE reduces to the ordinary least-squares solution.
    X_unknown, residuals, rank, singular_values = (
        np.linalg.lstsq(Hb, Z, rcond=None)
    )

    if rank < len(unknown_nodes):

        raise ValueError(
            "Healthy-link graph does not provide "
            "a unique anchored estimate."
        )

    x_hat = np.zeros((n, 2), dtype=float)

    for node, col in node_to_col.items():
        x_hat[node] = X_unknown[col]

    return x_hat


def estimate_missing_edge(x_hat, edge):

    i, j = edge

    return x_hat[i] - x_hat[j]


# ================================================================
# 5. FORMATION CONTROLLER
# ================================================================

def formation_velocity_from_edge_errors(edge_errors):

    u = np.zeros((N, 2), dtype=float)

    for (i, j), error_ij in edge_errors.items():

        # A missing measurement contributes zero.
        if error_ij is None:
            continue

        u[i] += -K_CONTROL * error_ij
        u[j] += +K_CONTROL * error_ij

    return u


# ================================================================
# 6. SIMULATION
# ================================================================

def run_strategy(strategy, seed=RNG_SEED):

    if strategy not in {
        "zero",
        "hold",
        "blue_estimate"
    }:

        raise ValueError("Unknown strategy")

    rng = np.random.default_rng(seed)

    x = X0.copy()

    history = np.zeros((STEPS + 1, N, 2))
    history[0] = x

    formation_error_history = np.zeros(STEPS + 1)

    blue_estimation_error_history = np.full(
        STEPS + 1,
        np.nan
    )

    lost_history = np.zeros(
        STEPS + 1,
        dtype=bool
    )

    previous_failed_edge_error = None

    desired_distances = np.array([
        np.linalg.norm(D_DES[i] - D_DES[j])
        for i, j in EDGES
    ])

    for k in range(STEPS):

        # Generate noisy measurements.
        true_measurements = measure_edges(
            x,
            EDGES,
            rng
        )

        lost = is_packet_lost(k)

        lost_history[k] = lost

        # Remove the failed link measurement.
        healthy_measurements = {
            edge: value.copy()
            for edge, value in true_measurements.items()
            if not (lost and edge == FAILED_EDGE)
        }

        # Calculate errors from healthy links.
        edge_errors = {
            edge: z_ij - desired_relative(*edge)
            for edge, z_ij in healthy_measurements.items()
        }

        # --------------------------------------------------------
        # Packet-loss handling
        # --------------------------------------------------------

        if lost:

            if strategy == "zero":

                edge_errors[FAILED_EDGE] = None

            elif strategy == "hold":

                if previous_failed_edge_error is None:

                    edge_errors[FAILED_EDGE] = None

                else:

                    edge_errors[FAILED_EDGE] = (
                        previous_failed_edge_error.copy()
                    )

            elif strategy == "blue_estimate":

                x_hat = blue_position_estimate(
                    healthy_measurements,
                    anchor=0
                )

                z_missing_hat = estimate_missing_edge(
                    x_hat,
                    FAILED_EDGE
                )

                edge_errors[FAILED_EDGE] = (
                    z_missing_hat
                    - desired_relative(*FAILED_EDGE)
                )

        else:

            edge_errors[FAILED_EDGE] = (
                true_measurements[FAILED_EDGE]
                - desired_relative(*FAILED_EDGE)
            )

            previous_failed_edge_error = (
                edge_errors[FAILED_EDGE].copy()
            )

        # --------------------------------------------------------
        # BLUE diagnostic estimation error
        # --------------------------------------------------------

        try:

            x_hat_diag = blue_position_estimate(
                healthy_measurements,
                anchor=0
            )

            x_true_rel = x - x[0]
            x_hat_rel = x_hat_diag - x_hat_diag[0]

            err = x_hat_rel - x_true_rel

            blue_estimation_error_history[k] = float(
                np.mean(err ** 2)
            )

        except ValueError:

            pass

        # --------------------------------------------------------
        # Controller and position update
        # --------------------------------------------------------

        u = formation_velocity_from_edge_errors(
            edge_errors
        )

        x = x + DT * u

        history[k + 1] = x

        # --------------------------------------------------------
        # Formation RMSE
        # --------------------------------------------------------

        distances = np.array([
            np.linalg.norm(x[i] - x[j])
            for i, j in EDGES
        ])

        formation_error_history[k + 1] = float(
            np.sqrt(
                np.mean(
                    (distances - desired_distances) ** 2
                )
            )
        )

    lost_history[-1] = lost_history[-2]

    blue_estimation_error_history[-1] = (
        blue_estimation_error_history[-2]
    )

    formation_error_history[0] = (
        formation_error_history[1]
    )

    return (
        history,
        formation_error_history,
        blue_estimation_error_history,
        lost_history
    )


# ================================================================
# 7. DISTANCE CALCULATION
# ================================================================

def pairwise_distances(history):

    d = np.zeros(
        (history.shape[0], len(EDGES))
    )

    for e_idx, (i, j) in enumerate(EDGES):

        d[:, e_idx] = np.linalg.norm(
            history[:, i] - history[:, j],
            axis=1
        )

    return d


# ================================================================
# 8. PACKET-LOSS SHADING
# ================================================================

def add_packet_loss_shading(ax, time, lost_history):

    """
    Shade time intervals in which the D1-D2 link is lost.
    """

    indices = np.where(lost_history)[0]

    if len(indices) == 0:
        return

    start = indices[0]
    previous = indices[0]

    for current in indices[1:]:

        if current != previous + 1:

            ax.axvspan(
                time[start],
                time[previous],
                color="grey",
                alpha=0.22,
                linewidth=0
            )

            start = current

        previous = current

    ax.axvspan(
        time[start],
        time[previous],
        color="grey",
        alpha=0.22,
        linewidth=0
    )


# ================================================================
# 9. NUMERICAL SUMMARY
# ================================================================

def print_numerical_summary(results):

    print("\n")
    print("=" * 65)
    print("NUMERICAL PERFORMANCE SUMMARY")
    print("=" * 65)

    for strategy, result in results.items():

        rmse = result[1]

        print(f"\nStrategy: {strategy}")

        print(
            f"Initial formation RMSE : {rmse[0]:.6f} m"
        )

        print(
            f"Final formation RMSE   : {rmse[-1]:.6f} m"
        )

        print(
            f"Minimum formation RMSE : {np.min(rmse):.6f} m"
        )

    print("\n")
    print("Note: Final RMSE is the formation-shape error.")
    print("It is not a measure of absolute position error.")
    print("=" * 65)


# ================================================================
# 10. MAIN PROGRAM
# ================================================================

def main():

    strategies = [
        "zero",
        "hold",
        "blue_estimate"
    ]

    labels = {
        "zero": "To-zero",
        "hold": "To-hold",
        "blue_estimate": "Healthy-link BLUE"
    }

    # Fixed colours for each drone.
    drone_colors = [
        "tab:blue",
        "tab:orange",
        "tab:green"
    ]

    strategy_styles = {
        "zero": "-",
        "hold": "--",
        "blue_estimate": "-."
    }

    # ------------------------------------------------------------
    # Graph information
    # ------------------------------------------------------------

    A = adjacency_from_edges(N, EDGES)

    L = np.diag(A.sum(axis=1)) - A

    H = incidence_matrix(N, EDGES)

    weights = {
        (0, 1): float(np.linalg.norm(X0[0] - X0[1])),
        (0, 2): float(np.linalg.norm(X0[0] - X0[2])),
        (1, 2): float(np.linalg.norm(X0[1] - X0[2]))
    }

    healthy_edges = [
        e for e in EDGES
        if e != FAILED_EDGE
    ]

    mst = kruskal_mst(
        N,
        healthy_edges,
        weights
    )

    print("\n--- GRAPH INFORMATION ---")

    print("Edges:", EDGES)

    print("\nAdjacency matrix A:")
    print(A)

    print("\nGraph Laplacian L:")
    print(L)

    print("\nIncidence matrix H:")
    print(H)

    print("\nHealthy edges during packet loss:")
    print(healthy_edges)

    print("\nMST of healthy graph:")
    print(mst)

    print("\n--- DESIRED PAIRWISE DISTANCES ---")

    for i, j in EDGES:

        distance = np.linalg.norm(
            D_DES[i] - D_DES[j]
        )

        print(
            f"Drone {i+1}-{j+1}: {distance:.4f} m"
        )

    # ------------------------------------------------------------
    # Run all three strategies
    # ------------------------------------------------------------

    results = {}

    for strategy in strategies:

        print(f"\nRunning {labels[strategy]}...")

        results[strategy] = run_strategy(strategy)

    time = np.arange(STEPS + 1) * DT

    # Packet-loss history is identical for all strategies.
    lost_history = results["zero"][3]

    # Print numerical results.
    print_numerical_summary(results)

    # ============================================================
    # FIGURE 1: TRAJECTORY COMPARISON
    # ============================================================

    fig1, axes1 = plt.subplots(
        1,
        3,
        figsize=(18, 6),
        sharex=True,
        sharey=True
    )

    for ax, strategy in zip(axes1, strategies):

        history = results[strategy][0]

        for drone in range(N):

            # Drone trajectory.
            ax.plot(
                history[:, drone, 0],
                history[:, drone, 1],
                color=drone_colors[drone],
                linewidth=2.2,
                label=f"Drone {drone+1}"
            )

            # Initial position.
            ax.scatter(
                history[0, drone, 0],
                history[0, drone, 1],
                color=drone_colors[drone],
                marker="o",
                s=85,
                edgecolors="black",
                linewidths=0.8,
                zorder=5
            )

            # Final position.
            ax.scatter(
                history[-1, drone, 0],
                history[-1, drone, 1],
                color=drone_colors[drone],
                marker="*",
                s=180,
                edgecolors="black",
                linewidths=0.7,
                zorder=6
            )

            # Desired position.
            ax.scatter(
                D_DES[drone, 0],
                D_DES[drone, 1],
                color=drone_colors[drone],
                marker="x",
                s=130,
                linewidths=3,
                zorder=7
            )

        ax.set_title(
            labels[strategy],
            fontsize=14,
            fontweight="bold"
        )

        ax.set_xlabel("X position (m)", fontsize=12)

        ax.set_ylabel("Y position (m)", fontsize=12)

        ax.grid(
            True,
            linestyle="--",
            alpha=0.55
        )

        ax.set_aspect("equal", adjustable="box")

        ax.legend(fontsize=9)

    fig1.suptitle(
        "Three-drone trajectories under packet loss",
        fontsize=17,
        fontweight="bold"
    )

    fig1.tight_layout()

    # ============================================================
    # FIGURE 2: DIRECT PAIRWISE-DISTANCE COMPARISON
    # ============================================================

    fig2, axes2 = plt.subplots(
        3,
        1,
        figsize=(13, 12),
        sharex=True
    )

    for edge_index, (i, j) in enumerate(EDGES):

        ax = axes2[edge_index]

        desired_distance = np.linalg.norm(
            D_DES[i] - D_DES[j]
        )

        for strategy in strategies:

            history = results[strategy][0]

            distances = pairwise_distances(history)

            ax.plot(
                time,
                distances[:, edge_index],
                linestyle=strategy_styles[strategy],
                linewidth=2.2,
                label=labels[strategy]
            )

        # Desired distance reference.
        ax.axhline(
            desired_distance,
            color="black",
            linestyle=":",
            linewidth=2,
            label="Desired distance"
        )

        # Highlight packet-loss intervals.
        add_packet_loss_shading(
            ax,
            time,
            lost_history
        )

        ax.set_title(
            f"Drone {i+1} - Drone {j+1}",
            fontsize=13,
            fontweight="bold"
        )

        ax.set_ylabel(
            "Distance (m)",
            fontsize=11
        )

        ax.grid(
            True,
            linestyle="--",
            alpha=0.5
        )

        ax.legend(
            loc="best",
            fontsize=9
        )

    axes2[-1].set_xlabel(
        "Time (s)",
        fontsize=12
    )

    fig2.suptitle(
        "Direct comparison of pairwise distances",
        fontsize=17,
        fontweight="bold"
    )

    fig2.tight_layout()

    # ============================================================
    # FIGURE 3: FORMATION RMSE
    # ============================================================

    fig3, axes3 = plt.subplots(
        1,
        2,
        figsize=(15, 5.5)
    )

    # Full 20-second view.
    ax_full = axes3[0]

    for strategy in strategies:

        rmse = results[strategy][1]

        ax_full.plot(
            time,
            rmse,
            linestyle=strategy_styles[strategy],
            linewidth=2.2,
            label=labels[strategy]
        )

    add_packet_loss_shading(
        ax_full,
        time,
        lost_history
    )

    ax_full.set_title(
        "Full simulation (0-20 s)",
        fontsize=13,
        fontweight="bold"
    )

    ax_full.set_xlabel("Time (s)", fontsize=11)

    ax_full.set_ylabel(
        "Formation RMSE (m)",
        fontsize=11
    )

    ax_full.grid(
        True,
        linestyle="--",
        alpha=0.5
    )

    ax_full.legend(fontsize=9)

    # Zoomed first 3 seconds.
    ax_zoom = axes3[1]

    zoom_mask = time <= 3.0

    for strategy in strategies:

        rmse = results[strategy][1]

        ax_zoom.plot(
            time[zoom_mask],
            rmse[zoom_mask],
            linestyle=strategy_styles[strategy],
            linewidth=2.5,
            label=labels[strategy]
        )

    add_packet_loss_shading(
        ax_zoom,
        time[zoom_mask],
        lost_history[zoom_mask]
    )

    ax_zoom.set_title(
        "Zoomed view (0-3 s)",
        fontsize=13,
        fontweight="bold"
    )

    ax_zoom.set_xlabel("Time (s)", fontsize=11)

    ax_zoom.set_ylabel(
        "Formation RMSE (m)",
        fontsize=11
    )

    ax_zoom.grid(
        True,
        linestyle="--",
        alpha=0.5
    )

    ax_zoom.legend(fontsize=9)

    fig3.suptitle(
        "Formation-shape RMSE comparison",
        fontsize=17,
        fontweight="bold"
    )

    fig3.tight_layout()

    # ============================================================
    # FIGURE 4: BLUE ESTIMATION ERROR
    # ============================================================

    fig4, ax4 = plt.subplots(
        figsize=(13, 5.5)
    )

    blue_error = results["blue_estimate"][2]

    ax4.plot(
        time,
        blue_error,
        color="tab:purple",
        linewidth=1.8,
        label="BLUE estimation error"
    )

    add_packet_loss_shading(
        ax4,
        time,
        lost_history
    )

    ax4.set_xlabel(
        "Time (s)",
        fontsize=12
    )

    ax4.set_ylabel(
        "Mean squared relative-position error (m²)",
        fontsize=12
    )

    ax4.set_title(
        "BLUE estimation error using healthy communication links",
        fontsize=15,
        fontweight="bold"
    )

    ax4.grid(
        True,
        linestyle="--",
        alpha=0.5
    )

    ax4.legend(fontsize=10)

    fig4.tight_layout()

    # ============================================================
    # SHOW AND SAVE FIGURES
    # ============================================================

    # Save figures in high resolution.
    fig1.savefig(
        "figure1_trajectories.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig2.savefig(
        "figure2_pairwise_distances.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig3.savefig(
        "figure3_formation_RMSE.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig4.savefig(
        "figure4_BLUE_estimation_error.png",
        dpi=300,
        bbox_inches="tight"
    )

    print("\nAll four figures have been saved:")
    print("1. figure1_trajectories.png")
    print("2. figure2_pairwise_distances.png")
    print("3. figure3_formation_RMSE.png")
    print("4. figure4_BLUE_estimation_error.png")

    plt.show()


# ================================================================
# 11. EXECUTION
# ================================================================

if __name__ == "__main__":
    main()
