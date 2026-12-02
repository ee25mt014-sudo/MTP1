
"""
paper_ch4_five_spacecraft_dynamics.py

Chapter 4: Five-spacecraft formation-control simulation.

Agents:
    Spacecraft 0: mothership
    Spacecraft 1-4: four daughter spacecraft

Implemented:
    Spacecraft translational dynamics (4.3)
    Spacecraft rotational dynamics (4.4)
    Spacecraft force controller (4.6)
    Spacecraft torque controller (4.7)
    Virtual-structure dynamics (4.8)
    Virtual-structure force controller (4.9)
    Virtual-structure torque controller (4.10)
    Virtual-structure scale controller (4.11)

Formation:
    Four daughters arranged on a 1 km diameter circle.
    Mothership 1 km from the daughter plane.
    Group rotation target: 45 degrees about inertial z.

Important:
    The dissertation's original simulation has nine spacecraft.
    This program adapts the model to five spacecraft.
    The paper does not specify all gains, inertias, or initial errors.
    Those values are explicitly marked as assumptions below.
    Communication is assumed instantaneous; exact paper delays
    are not supplied here.

Dependencies:
    pip install numpy matplotlib

Run:
    python3 paper_ch4_five_spacecraft_dynamics.py
"""

import csv
import math
import time
from itertools import combinations

import numpy as np
import matplotlib.pyplot as plt


# ================================================================
# 1. SIMULATION CONFIGURATION
# ================================================================

N = 5

DT = 0.05
SIM_TIME_S = 600.0             # 150 min of simulated time

LOG_PERIOD_S = 1.0
LOG_STRIDE = max(1, round(LOG_PERIOD_S / DT))

RNG_SEED = 7

# Target formation rotation.
ROTATION_DEG = 45.0

# Paper geometry: 1 km circle diameter, mothership 1 km
# from the plane of the daughter spacecraft.
FORMATION_RADIUS_M = 500.0
MOTHERSHIP_OFFSET_M = 1000.0

# Paper-derived masses.
MASS = np.array(
    [1500.0, 150.0, 150.0, 150.0, 150.0],
    dtype=float,
)

# Paper-derived per-axis actuator saturation limits.
FORCE_LIMIT = np.array([
    [2.0, 2.0, 2.0],
    [1.0, 1.0, 1.0],
    [1.0, 1.0, 1.0],
    [1.0, 1.0, 1.0],
    [1.0, 1.0, 1.0],
], dtype=float)

TORQUE_LIMIT = np.array([
    [0.0006, 0.0006, 0.0006],
    [0.0003, 0.0003, 0.0003],
    [0.0003, 0.0003, 0.0003],
    [0.0003, 0.0003, 0.0003],
    [0.0003, 0.0003, 0.0003],
], dtype=float)

APPLY_SATURATION = True
USE_FORMATION_FEEDBACK = True


# ================================================================
# 2. ASSUMED PARAMETERS NOT FULLY SPECIFIED IN THE PAPER
# ================================================================

# Assumed rigid-body inertia matrices (kg m^2).
# Replace these with verified spacecraft inertia data when available.
INERTIA = np.array([
    np.diag([500.0, 600.0, 700.0]),
    np.diag([50.0, 60.0, 70.0]),
    np.diag([50.0, 60.0, 70.0]),
    np.diag([50.0, 60.0, 70.0]),
    np.diag([50.0, 60.0, 70.0]),
])

# Spacecraft position controller (4.6).
# Assumed positive-definite gains.
KR = 0.0009 * np.eye(3)
KV = 0.054 * np.eye(3)

# Spacecraft attitude controller (4.7).
KQ_SPACECRAFT = 0.002
KW_SPACECRAFT = 0.04 * np.eye(3)

# Local coordination-vector sampling periods.
# Their range follows the paper's 0.4-0.6 s description.
COORD_SAMPLE_PERIODS = np.array(
    [0.40, 0.45, 0.50, 0.55, 0.60],
    dtype=float,
)

# Virtual-structure translation gains.
KG_POSITION = 0.0004
KS_POSITION = 0.0001
DS_POSITION = 0.005

# Virtual-structure attitude gains.
KG_ATTITUDE = 0.00005
KS_ATTITUDE = 0.00001
DS_ATTITUDE = 0.003

# Virtual-structure scale gains.
KG_SCALE = 0.0004
KS_SCALE = 0.0001
DS_SCALE = 0.005

# Gamma_i = D_G + K_F * e_Ti.
# These values are assumed.
D_G = 0.03
K_F = 0.00001

# Assumed virtual-structure inertia.
J_VIRTUAL = np.diag([1.0, 1.0, 1.0])


# ================================================================
# 3. QUATERNION UTILITIES
# Quaternion format is [w, x, y, z].
# ================================================================

def quat_normalize(q):
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q)

    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])

    return q / n


def quat_conjugate(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_multiply(q1, q2):
    """Hamilton product q1 ⊗ q2."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2

    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])


def quat_rotate(q, vector):
    """Rotate a vector from the body frame into the inertial frame."""
    q = quat_normalize(q)
    pure = np.array([0.0, vector[0], vector[1], vector[2]])

    rotated = quat_multiply(
        quat_multiply(q, pure),
        quat_conjugate(q),
    )

    return rotated[1:]


def quat_from_rotation_vector(rotation_vector):
    angle = np.linalg.norm(rotation_vector)

    if angle < 1e-12:
        return quat_normalize(
            np.array([
                1.0,
                0.5 * rotation_vector[0],
                0.5 * rotation_vector[1],
                0.5 * rotation_vector[2],
            ])
        )

    axis = rotation_vector / angle

    return np.concatenate((
        [math.cos(angle / 2.0)],
        axis * math.sin(angle / 2.0),
    ))


def quat_from_yaw(degrees):
    half = math.radians(degrees) / 2.0
    return np.array([
        math.cos(half),
        0.0,
        0.0,
        math.sin(half),
    ])


def quat_error_vector(q_reference, q_actual):
    """
    Vector part of q_reference* ⊗ q_actual.
    Quaternion sign is selected to use the shorter attitude error.
    """
    qe = quat_normalize(
        quat_multiply(
            quat_conjugate(q_reference),
            q_actual,
        )
    )

    if qe[0] < 0.0:
        qe = -qe

    return qe[1:]


def quat_angle_error(q_reference, q_actual):
    dot = abs(float(np.dot(
        quat_normalize(q_reference),
        quat_normalize(q_actual),
    )))
    dot = np.clip(dot, 0.0, 1.0)

    return 2.0 * math.acos(dot)


def quaternion_derivative(q, omega):
    # qdot = 1/2 q ⊗ [0, omega]
    omega_quat = np.array([
        0.0,
        omega[0],
        omega[1],
        omega[2],
    ])

    return 0.5 * quat_multiply(q, omega_quat)


# ================================================================
# 4. FORMATION GEOMETRY
# ================================================================

# Body-frame positions relative to the virtual-structure origin.
# Spacecraft 0 is the mothership.
# Daughter spacecraft form a four-point circle.
RHO = np.array([
    [0.0, 0.0, MOTHERSHIP_OFFSET_M],
    [FORMATION_RADIUS_M, 0.0, 0.0],
    [0.0, FORMATION_RADIUS_M, 0.0],
    [-FORMATION_RADIUS_M, 0.0, 0.0],
    [0.0, -FORMATION_RADIUS_M, 0.0],
], dtype=float)

R_GOAL = np.zeros(3)
LAMBDA_GOAL = np.ones(3)
Q_GOAL = quat_from_yaw(ROTATION_DEG)


# ================================================================
# 5. INITIAL CONDITIONS
# ================================================================

rng = np.random.default_rng(RNG_SEED)

# Each spacecraft has its own local coordination-vector copy.
rF = rng.normal(0.0, 1.0, size=(N, 3))
vF = np.zeros((N, 3), dtype=float)

qF = np.zeros((N, 4), dtype=float)
for i in range(N):
    qF[i] = quat_from_rotation_vector(
        rng.normal(0.0, 0.01, size=3)
    )

wF = np.zeros((N, 3), dtype=float)

lam = np.ones((N, 3), dtype=float)
lam += rng.normal(0.0, 0.0005, size=(N, 3))
lam_dot = np.zeros((N, 3), dtype=float)

# Physical spacecraft actual states.
r = np.zeros((N, 3), dtype=float)
v = np.zeros((N, 3), dtype=float)
q = np.zeros((N, 4), dtype=float)
omega = np.zeros((N, 3), dtype=float)

for i in range(N):
    offset = quat_rotate(qF[i], lam[i] * RHO[i])

    # Assumed initial position errors of about a few metres.
    r[i] = (
        rF[i]
        + offset
        + rng.normal(0.0, 2.0, size=3)
    )

    q_error_initial = quat_from_rotation_vector(
        rng.normal(0.0, 0.02, size=3)
    )

    q[i] = quat_normalize(
        quat_multiply(qF[i], q_error_initial)
    )

# Coordinator accelerations are held between local update times.
coord_acc = np.zeros((N, 3), dtype=float)
coord_alpha = np.zeros((N, 3), dtype=float)
coord_lambda_acc = np.zeros((N, 3), dtype=float)

next_coord_update = np.zeros(N, dtype=float)


# ================================================================
# 6. DESIRED SPACECRAFT STATES FROM THE VIRTUAL STRUCTURE
# Equations (4.1) and (4.2), for fixed local body-frame slots.
# ================================================================

def get_desired_states():
    rd = np.zeros((N, 3))
    vd = np.zeros((N, 3))
    ad = np.zeros((N, 3))

    qd = np.zeros((N, 4))
    wd = wF.copy()
    alphad = coord_alpha.copy()

    for i in range(N):
        # Scale the fixed body-frame slot.
        scaled_slot = lam[i] * RHO[i]
        scaled_slot_rate = lam_dot[i] * RHO[i]
        scaled_slot_acc = coord_lambda_acc[i] * RHO[i]

        # Body-frame offset expressed in inertial coordinates.
        offset = quat_rotate(qF[i], scaled_slot)
        offset_rate = quat_rotate(qF[i], scaled_slot_rate)
        offset_acc = quat_rotate(qF[i], scaled_slot_acc)

        # Desired position.
        rd[i] = rF[i] + offset

        # Desired velocity.
        vd[i] = (
            vF[i]
            + np.cross(wF[i], offset)
            + offset_rate
        )

        # Desired acceleration of a rotating and scaling slot.
        ad[i] = (
            coord_acc[i]
            + np.cross(coord_alpha[i], offset)
            + np.cross(wF[i], np.cross(wF[i], offset))
            + 2.0 * np.cross(wF[i], offset_rate)
            + offset_acc
        )

        # The local slot orientation is identity for all spacecraft.
        qd[i] = quat_normalize(qF[i])

    return rd, vd, ad, qd, wd, alphad


# ================================================================
# 7. SPACECRAFT TRACKING ERROR AND FORMATION FEEDBACK
# ================================================================

def tracking_error_metrics(rd, vd, qd, wd):
    metrics = np.zeros(N)

    for i in range(N):
        e_pos = r[i] - rd[i]
        e_vel = v[i] - vd[i]
        e_att = quat_error_vector(qd[i], q[i])
        e_omega = omega[i] - wd[i]

        # Performance measure proportional to squared tracking error.
        metrics[i] = (
            np.dot(e_pos, e_pos)
            + np.dot(e_vel, e_vel)
            + np.dot(e_att, e_att)
            + np.dot(e_omega, e_omega)
        )

    return metrics


# ================================================================
# 8. VIRTUAL-STRUCTURE CONTROLLER
# Equations (4.8)-(4.11), with bidirectional ring neighbours.
# ================================================================

def update_coordination_controller(i, gamma_i):
    ip = (i + 1) % N
    im = (i - 1) % N

    # Translation: force / virtual mass from Eq. (4.9).
    coord_acc[i] = (
        -KG_POSITION * (rF[i] - R_GOAL)
        -gamma_i * vF[i]
        -KS_POSITION * (rF[i] - rF[ip])
        -DS_POSITION * (vF[i] - vF[ip])
        -KS_POSITION * (rF[i] - rF[im])
        -DS_POSITION * (vF[i] - vF[im])
    )

    # Attitude controller: Eq. (4.10).
    e_goal = quat_error_vector(Q_GOAL, qF[i])
    e_next = quat_error_vector(qF[ip], qF[i])
    e_prev = quat_error_vector(qF[im], qF[i])

    tau_virtual = (
        -KG_ATTITUDE * e_goal
        -gamma_i * wF[i]
        -KS_ATTITUDE * e_next
        -DS_ATTITUDE * (wF[i] - wF[ip])
        -KS_ATTITUDE * e_prev
        -DS_ATTITUDE * (wF[i] - wF[im])
    )

    coord_alpha[i] = np.linalg.solve(
        J_VIRTUAL,
        -np.cross(wF[i], J_VIRTUAL @ wF[i])
        + tau_virtual,
    )

    # Scale controller: Eq. (4.11).
    coord_lambda_acc[i] = (
        -KG_SCALE * (lam[i] - LAMBDA_GOAL)
        -gamma_i * lam_dot[i]
        -KS_SCALE * (lam[i] - lam[ip])
        -DS_SCALE * (lam_dot[i] - lam_dot[ip])
        -KS_SCALE * (lam[i] - lam[im])
        -DS_SCALE * (lam_dot[i] - lam_dot[im])
    )


# ================================================================
# 9. SPACECRAFT FORCE AND TORQUE CONTROL
# Equations (4.6) and (4.7).
# ================================================================

def calculate_spacecraft_control(rd, vd, ad, qd, wd, alphad):
    forces = np.zeros((N, 3))
    torques = np.zeros((N, 3))

    for i in range(N):
        # Eq. (4.6): translational feedback.
        e_pos = r[i] - rd[i]
        e_vel = v[i] - vd[i]

        force = MASS[i] * (
            ad[i]
            - KR @ e_pos
            - KV @ e_vel
        )

        # Eq. (4.7): attitude feedback.
        e_q = quat_error_vector(qd[i], q[i])
        e_omega = omega[i] - wd[i]

        tau = (
            INERTIA[i] @ alphad[i]
            + 0.5 * np.cross(
                omega[i],
                INERTIA[i] @ (omega[i] + wd[i]),
            )
            - KQ_SPACECRAFT * e_q
            - KW_SPACECRAFT @ e_omega
        )

        if APPLY_SATURATION:
            force = np.clip(
                force,
                -FORCE_LIMIT[i],
                FORCE_LIMIT[i],
            )

            tau = np.clip(
                tau,
                -TORQUE_LIMIT[i],
                TORQUE_LIMIT[i],
            )

        forces[i] = force
        torques[i] = tau

    return forces, torques


# ================================================================
# 10. LOGGING ARRAYS
# ================================================================

log_time = []
log_position_error = []
log_attitude_error = []
log_coordination_error = []
log_relative_error = []

log_force0 = []
log_torque0 = []
log_mean_force = []
log_mean_torque = []

trajectory_history = [[] for _ in range(N)]


# ================================================================
# 11. NUMERICAL SIMULATION LOOP
# ================================================================

def run_simulation():
    global r, v, omega, rF, vF, lam, lam_dot
    total_steps = int(SIM_TIME_S / DT)

    start_wall = time.monotonic()
    last_progress = -1

    for step in range(total_steps + 1):
        t = step * DT

        # Desired spacecraft states based on current coordination copies.
        rd, vd, ad, qd, wd, alphad = get_desired_states()

        # Formation feedback from actual spacecraft tracking errors.
        tracking_metrics = tracking_error_metrics(rd, vd, qd, wd)

        for i in range(N):
            if USE_FORMATION_FEEDBACK:
                gamma_i = D_G + K_F * tracking_metrics[i]
            else:
                gamma_i = D_G

            if t + 1e-10 >= next_coord_update[i]:
                update_coordination_controller(i, gamma_i)

                # Keep each local coordination vector's own sample period.
                while next_coord_update[i] <= t + 1e-10:
                    next_coord_update[i] += COORD_SAMPLE_PERIODS[i]

        # Recompute desired accelerations using the latest coordination controls.
        rd, vd, ad, qd, wd, alphad = get_desired_states()

        # Physical spacecraft control inputs.
        forces, torques = calculate_spacecraft_control(
            rd, vd, ad, qd, wd, alphad
        )

        # Save selected values before state integration.
        if step % LOG_STRIDE == 0:
            pos_err = np.linalg.norm(r - rd, axis=1)
            att_err = np.array([
                quat_angle_error(qd[i], q[i])
                for i in range(N)
            ])

            xi = np.concatenate(
                [rF, vF, qF, wF, lam, lam_dot],
                axis=1,
            )
            xi_mean = np.mean(xi, axis=0)

            coordination_error = float(np.mean(
                np.linalg.norm(xi - xi_mean, axis=1)
            ))

            # Compare all actual pair distances to their desired
            # rigid-formation distances.
            relative_errors = []

            for i, j in combinations(range(N), 2):
                actual_distance = np.linalg.norm(r[i] - r[j])
                desired_distance = np.linalg.norm(RHO[i] - RHO[j])

                relative_errors.append(
                    abs(actual_distance - desired_distance)
                )

            relative_error = float(np.mean(relative_errors))

            log_time.append(t)
            log_position_error.append(float(np.mean(pos_err)))
            log_attitude_error.append(float(np.mean(att_err)))
            log_coordination_error.append(coordination_error)
            log_relative_error.append(relative_error)

            log_force0.append(forces[0].copy())
            log_torque0.append(torques[0].copy())
            log_mean_force.append(float(np.mean(
                np.linalg.norm(forces, axis=1)
            )))
            log_mean_torque.append(float(np.mean(
                np.linalg.norm(torques, axis=1)
            )))

            for i in range(N):
                trajectory_history[i].append(r[i].copy())

        # Physical translational dynamics (4.3):
        # rdot = v, vdot = f / m.
        acc_actual = forces / MASS[:, None]

        r += v * DT + 0.5 * acc_actual * DT**2
        v += acc_actual * DT

        # Physical rotational dynamics (4.4):
        # J*omega_dot = -omega x (J*omega) + tau.
        omega_dot = np.zeros((N, 3))

        for i in range(N):
            angular_momentum = INERTIA[i] @ omega[i]

            omega_dot[i] = np.linalg.solve(
                INERTIA[i],
                -np.cross(omega[i], angular_momentum)
                + torques[i],
            )

        for i in range(N):
            q[i] = quat_normalize(
                q[i] + quaternion_derivative(q[i], omega[i]) * DT
            )

        omega += omega_dot * DT

        # Virtual-structure dynamics (4.8).
        # Controls are held between each local coordination update.
        rF += vF * DT + 0.5 * coord_acc * DT**2
        vF += coord_acc * DT

        for i in range(N):
            qF[i] = quat_normalize(
                qF[i]
                + quaternion_derivative(qF[i], wF[i]) * DT
            )

            alpha = coord_alpha[i]

            wF[i] += alpha * DT

        lam += lam_dot * DT + 0.5 * coord_lambda_acc * DT**2
        lam_dot += coord_lambda_acc * DT

        # Numerical safeguard: scale factors remain positive.
        # This is a simulation safeguard, not an extra paper control law.
        lam[:] = np.maximum(lam, 0.1)

        # Progress report every ten simulated minutes.
        progress = int(t // 600)

        if progress != last_progress:
            last_progress = progress
            elapsed = time.monotonic() - start_wall

            print(
                f"Simulated {t/60:6.1f} / "
                f"{SIM_TIME_S/60:.1f} minutes | "
                f"wall time {elapsed:.1f} s"
            )

    return time.monotonic() - start_wall


# ================================================================
# 12. SAVE NUMERICAL RESULTS
# ================================================================

def save_csv():
    data = np.column_stack([
        log_time,
        log_position_error,
        log_attitude_error,
        log_coordination_error,
        log_relative_error,
        log_mean_force,
        log_mean_torque,
        np.asarray(log_force0),
        np.asarray(log_torque0),
    ])

    header = (
        "time_s,mean_position_error_m,mean_attitude_error_rad,"
        "mean_coordination_error,mean_relative_distance_error_m,"
        "mean_force_norm_N,mean_torque_norm_Nm,"
        "mother_fx_N,mother_fy_N,mother_fz_N,"
        "mother_taux_Nm,mother_tauy_Nm,mother_tauz_Nm"
    )

    np.savetxt(
        "paper_ch4_five_spacecraft_results.csv",
        data,
        delimiter=",",
        header=header,
        comments="",
    )

    print("Saved: paper_ch4_five_spacecraft_results.csv")


# ================================================================
# 13. PLOTS
# ================================================================

def make_plots():
    times_min = np.asarray(log_time) / 60.0

    # Plot 1: three-dimensional spacecraft trajectories.
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    for i in range(N):
        history = np.asarray(trajectory_history[i])

        ax.plot(
            history[:, 0],
            history[:, 1],
            history[:, 2],
            label=f"Spacecraft {i}",
        )

        ax.scatter(
            history[0, 0],
            history[0, 1],
            history[0, 2],
            marker="o",
        )

        ax.scatter(
            history[-1, 0],
            history[-1, 1],
            history[-1, 2],
            marker="x",
        )

    ax.set_title("Five-spacecraft trajectories")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend()
    fig.tight_layout()
    fig.savefig("paper_ch4_five_spacecraft_trajectories.png", dpi=160)

    # Plot 2: absolute tracking errors.
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(times_min, log_position_error)
    axes[0].set_ylabel("Mean position error (m)")
    axes[0].set_title("Absolute spacecraft tracking errors")
    axes[0].grid(True)

    axes[1].plot(times_min, np.asarray(log_attitude_error))
    axes[1].set_xlabel("Simulated time (min)")
    axes[1].set_ylabel("Mean attitude error (rad)")
    axes[1].grid(True)

    fig.tight_layout()
    fig.savefig("paper_ch4_five_spacecraft_tracking_errors.png", dpi=160)

    # Plot 3: coordination and formation-shape errors.
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(times_min, log_coordination_error)
    axes[0].set_ylabel("Mean coordination error")
    axes[0].set_title("Virtual-structure errors")
    axes[0].grid(True)

    axes[1].plot(times_min, log_relative_error)
    axes[1].set_xlabel("Simulated time (min)")
    axes[1].set_ylabel("Mean pair-distance error (m)")
    axes[1].grid(True)

    fig.tight_layout()
    fig.savefig("paper_ch4_five_spacecraft_formation_errors.png", dpi=160)

    # Plot 4: mothership force components.
    forces0 = np.asarray(log_force0)
    torques0 = np.asarray(log_torque0)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    for axis in range(3):
        axes[0].plot(
            times_min,
            forces0[:, axis],
            label=["Fx", "Fy", "Fz"][axis],
        )

        axes[1].plot(
            times_min,
            torques0[:, axis],
            label=["Taux", "Tauy", "Tauz"][axis],
        )

    axes[0].set_ylabel("Force (N)")
    axes[0].set_title("Mothership control effort")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].set_xlabel("Simulated time (min)")
    axes[1].set_ylabel("Torque (N m)")
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()
    fig.savefig("paper_ch4_five_spacecraft_control_effort.png", dpi=160)

    plt.show()


# ================================================================
# 14. MAIN
# ================================================================

if __name__ == "__main__":
    print("=" * 65)
    print("Chapter 4: Five-spacecraft dynamics and formation control")
    print("=" * 65)

    print(f"Number of spacecraft: {N}")
    print(f"Simulation duration: {SIM_TIME_S/60:.1f} minutes")
    print(f"Integration step: {DT:.3f} s")
    print(f"Rotation goal: {ROTATION_DEG:.1f} degrees")
    print(f"Actuator saturation: {APPLY_SATURATION}")
    print(f"Formation feedback: {USE_FORMATION_FEEDBACK}")
    print()
    print("Assumed inertia matrices and controller gains are documented")
    print("near the top of this file; they are not all specified in the paper.")
    print()

    wall_time = run_simulation()

    print(f"\nSimulation complete in {wall_time:.1f} wall-clock seconds.")

    save_csv()
    make_plots()

    print("\nGenerated files:")
    print("  paper_ch4_five_spacecraft_results.csv")
    print("  paper_ch4_five_spacecraft_trajectories.png")
    print("  paper_ch4_five_spacecraft_tracking_errors.png")
    print("  paper_ch4_five_spacecraft_formation_errors.png")
    print("  paper_ch4_five_spacecraft_control_effort.png")

    print("\nFinal mean position error:",
          f"{log_position_error[-1]:.6f} m")

    print("Final mean attitude error:",
          f"{log_attitude_error[-1]:.6f} rad")

    print("Final mean relative-distance error:",
          f"{log_relative_error[-1]:.6f} m")
