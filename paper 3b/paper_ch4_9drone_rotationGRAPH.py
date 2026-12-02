#!/usr/bin/env python3
"""Paper-informed Python simulation for Wei Ren dissertation, Chapter 4, §4.2.4.

Implements nine 6-DOF spacecraft plus nine decentralized virtual-structure
coordination-vector copies. Generates geometry and graph families analogous to
Figures 4.5--4.9. The source does not publish all numerical gains, inertia
matrices, initial errors, and communication-delay values; assumptions used to
complete the simulation are identified in README.md and below.

State quaternion convention: q = [qx, qy, qz, qw] (vector part first), as in
Chapter 4. Dynamics/controller structure follows equations (4.3)--(4.11).
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
try:
    from numba import njit
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda func: func

N = 9
N_DAUGHTERS = 8
# Satellite index 0 is the mothership; indices 1..8 are daughter spacecraft.
CO_R = slice(0, 3)
CO_V = slice(3, 6)
CO_Q = slice(6, 10)
CO_W = slice(10, 13)
CO_LAM = slice(13, 16)
CO_LAMD = slice(16, 19)
SA_R = slice(0, 3)
SA_V = slice(3, 6)
SA_Q = slice(6, 10)
SA_W = slice(10, 13)

# ------------------ Paper parameters (Section 4.2.4) ------------------
MASSES = np.array([1500.0] + [150.0] * 8)  # kg
FORCE_LIMITS = np.array([[2.0, 2.0, 2.0]] + [[1.0, 1.0, 1.0]] * 8)  # N/axis
TORQUE_LIMITS = np.array([[0.0006] * 3] + [[0.0003] * 3] * 8)  # N m/axis
RING_DIAMETER_M = 1000.0
MOTHERSHIP_DISTANCE_M = 1000.0
ROTATION_ANGLE_DEG = 45.0
SAMPLE_PERIODS_S = np.array([0.40, 0.425, 0.45, 0.475, 0.50, 0.525, 0.55, 0.575, 0.60])

# ------------------ Explicit modeling assumptions ------------------
# The dissertation does not specify the inertia matrices, the complete gains,
# the exact initial errors, or numeric delays. These values are configurable.
# The gains below are chosen to produce stable, visually interpretable curves;
# they are not claimed to be the authors' unpublished original settings.
SATELLITE_INERTIAS = np.array([np.diag([30.0] * 3)] + [np.diag([10.0] * 3) for _ in range(8)])
SAT_KR = 0.000324
SAT_KV = 0.036
SAT_KQ = 0.001
SAT_KW = 0.02

# Virtual-structure controller gains. Ring synchronization is bidirectional.
CO_KG_T = 3.0e-4
CO_DG = 0.011
CO_KS_T = 5.0e-4
CO_DS = 0.01
CO_KG_R = 6.0e-5
CO_KS_R = 2.0e-5
CO_KG_L = 1.0e-3
CO_KS_L = 1.0e-3
CO_DS_L = 0.01
FORMATION_FEEDBACK_KF = 1000.0  # illustrative calibration; not reported in the dissertation
# Fixed message delays between neighboring spacecraft, seconds (assumed).
DELAY_S = np.array([0.20, 0.30, 0.40, 0.20, 0.30, 0.40, 0.20, 0.30, 0.40])
START_OFFSETS_S = np.linspace(0.0, 2.0, N)


@njit(cache=True)
def quat_normalize(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    return q / norm


@njit(cache=True)
def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]])


@njit(cache=True)
def quat_mul(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Quaternion product used in the dissertation, with vector part first."""
    qv, qw = q[:3], q[3]
    pv, pw = p[:3], p[3]
    cross = np.cross(qv, pv)
    scalar = qw * pw - np.dot(qv, pv)
    return np.array([qw * pv[0] + pw * qv[0] + cross[0],
                     qw * pv[1] + pw * qv[1] + cross[1],
                     qw * pv[2] + pw * qv[2] + cross[2], scalar])


@njit(cache=True)
def quat_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis.copy()
    axis /= np.linalg.norm(axis)
    scale = math.sin(angle / 2.0)
    return np.array([axis[0] * scale, axis[1] * scale, axis[2] * scale, math.cos(angle / 2.0)])


@njit(cache=True)
def quat_dot(q: np.ndarray, omega: np.ndarray) -> np.ndarray:
    qv, qw = q[:3], q[3]
    cross = np.cross(omega, qv)
    return 0.5 * np.array([qw * omega[0] - cross[0], qw * omega[1] - cross[1],
                           qw * omega[2] - cross[2], -np.dot(omega, qv)])


@njit(cache=True)
def quat_to_rotation(q: np.ndarray) -> np.ndarray:
    """Active formation-to-inertial rotation used consistently with Eq. (4.1) kinematics.

    Note: the dissertation also displays a passive DCM convention with the opposite
    cross-term sign. Do not switch this sign alone; the quaternion convention and the
    position/velocity transformations must be converted together.
    """
    q = quat_normalize(q)
    qv, qw = q[:3], q[3]
    qcross = np.array([[0.0, -qv[2], qv[1]],
                       [qv[2], 0.0, -qv[0]],
                       [-qv[1], qv[0], 0.0]])
    return (2.0 * qw * qw - 1.0) * np.eye(3) + 2.0 * np.outer(qv, qv) + 2.0 * qw * qcross


@njit(cache=True)
def apply_component_saturation(u: np.ndarray, limits: np.ndarray, enabled: bool) -> np.ndarray:
    if not enabled:
        return u
    return np.clip(u, -limits, limits)


def form_slots() -> tuple[np.ndarray, np.ndarray]:
    """Mass-centered coordinates that satisfy the 1 km separation and 1 km ring diameter."""
    radius = RING_DIAMETER_M / 2.0
    # Center of mass for one 1500 kg spacecraft at z=1000 m and eight 150 kg
    # spacecraft in the z=0 plane. The formation frame is placed at this COM.
    z_com = MASSES[0] * MOTHERSHIP_DISTANCE_M / MASSES.sum()
    slots = np.zeros((N, 3))
    slots[0] = [0.0, 0.0, MOTHERSHIP_DISTANCE_M - z_com]
    for j in range(8):
        theta = 2.0 * np.pi * j / 8.0
        slots[j + 1] = [radius * np.cos(theta), radius * np.sin(theta), -z_com]
    # slot-relative attitude is identity for all spacecraft in the scenario.
    q_slots = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (N, 1))
    return slots, q_slots


def nominal_coordination_state() -> np.ndarray:
    c = np.zeros((N, 19))
    z_com = MASSES[0] * MOTHERSHIP_DISTANCE_M / MASSES.sum()
    c[:, CO_R] = np.array([0.0, 0.0, z_com])
    c[:, CO_Q] = np.array([0.0, 0.0, 0.0, 1.0])
    c[:, CO_LAM] = 1.0
    return c


def initial_conditions(seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    coord = nominal_coordination_state()
    # Small differences between local coordination-vector copies (assumed; position scale inferred from Fig. 4.6).
    coord[:, CO_R] += rng.normal(0.0, 0.01, size=(N, 3))  # inferred from Fig. 4.6 scale; not a reported value
    coord[:, CO_V] += rng.normal(0.0, 1e-4, size=(N, 3))
    for i in range(N):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        coord[i, CO_Q] = quat_from_axis_angle(axis, rng.normal(0.0, 0.002))
    coord[:, CO_LAM] += rng.normal(0.0, 0.001, size=(N, 3))

    slots, q_slots = form_slots()
    sat = np.zeros((N, 13))
    q0 = np.array([0.0, 0.0, 0.0, 1.0])
    for i in range(N):
        sat[i, SA_R] = coord[0, CO_R] + slots[i]  # overridden to common nominal geometry below
        sat[i, SA_Q] = q0.copy()
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        sat[i, SA_Q] = quat_from_axis_angle(axis, rng.normal(0.0, 0.002))
    # The physical formation begins at rest with a common position offset and
    # smaller individual offsets. This preserves most relative geometry while
    # giving each spacecraft an absolute position error. Their exact values are
    # not supplied by the dissertation; scales are chosen to resemble the plots.
    nominal = nominal_coordination_state()[0, CO_R]
    common_position_error = rng.normal(0.0, 0.55, size=3)
    for i in range(N):
        sat[i, SA_R] = (nominal + slots[i] + common_position_error
                        + rng.normal(0.0, 0.10, size=3))
    return coord, sat


@njit(cache=True)
def desired_state_for_spacecraft(coord_i: np.ndarray, coord_acc_i: np.ndarray,
                                 coord_alpha_i: np.ndarray, coord_lamdd_i: np.ndarray,
                                 slot: np.ndarray, q_slot: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r_f = coord_i[CO_R]
    v_f = coord_i[CO_V]
    q_f = quat_normalize(coord_i[CO_Q])
    w_f = coord_i[CO_W]
    lam = coord_i[CO_LAM]
    lamd = coord_i[CO_LAMD]
    lamdd = coord_lamdd_i
    C = quat_to_rotation(q_f)
    scaled_slot = lam * slot
    rho = C @ scaled_slot
    r_d = r_f + rho
    v_d = v_f + np.cross(w_f, rho) + C @ (lamd * slot)
    # Differentiate the position/velocity reference consistently for a rigid
    # formation, including the centripetal term needed during rotation.
    a_f = coord_acc_i
    alpha_f = coord_alpha_i
    a_d = (a_f + np.cross(alpha_f, rho) + np.cross(w_f, np.cross(w_f, rho))
           + 2.0 * np.cross(w_f, C @ (lamd * slot)) + C @ (lamdd * slot))
    q_d = quat_normalize(quat_mul(q_f, q_slot))
    w_d = w_f.copy()
    alpha_d = alpha_f.copy()
    return r_d, v_d, a_d, q_d, w_d, alpha_d


def coordination_accelerations(coord: np.ndarray, c_force: np.ndarray,
                                c_torque: np.ndarray, c_nu: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    acc = c_force.copy()  # m_F set to 1 in normalized virtual-structure model
    alpha = np.zeros((N, 3))
    for i in range(N):
        w = coord[i, CO_W]
        Jw = w  # J_F = I, explicitly an assumption because J_F is not reported
        alpha[i] = -np.cross(w, Jw) + c_torque[i]
    return acc, c_nu.copy()


@njit(cache=True)
def tracking_energy(i: int, sat: np.ndarray, ref: tuple, coord: np.ndarray) -> float:
    rd, vd, ad, qd, wd, alphad = ref
    er = sat[i, SA_R] - rd
    ev = sat[i, SA_V] - vd
    qe = quat_mul(quat_conj(qd), sat[i, SA_Q])
    ew = sat[i, SA_W] - wd
    J = SATELLITE_INERTIAS[i]
    return float(0.5 * SAT_KR * (er @ er) + 0.5 * (ev @ ev)
                 + SAT_KQ * (qe[:3] @ qe[:3]) + 0.5 * (ew @ J @ ew))


@njit(cache=True)
def _simulation_core(coord, sat, slots, q_slots, steps, dt, save_stride,
                     sample_periods, delay_seconds, start_offsets, case_number):
    """Compiled simulation loop. Metrics columns documented by METRIC_KEYS."""
    saturation = case_number == 2 or case_number == 3
    formation_feedback = case_number == 3
    num_records = int(math.ceil(steps / save_stride)) + 1
    sample_steps = np.empty(num_records, dtype=np.int64)
    rr = 0
    for v in range(0, steps + 1, save_stride):
        if rr < num_records:
            sample_steps[rr] = v
            rr += 1
    if rr == 0 or sample_steps[rr - 1] != steps:
        sample_steps[rr] = steps
        rr += 1
    sample_steps = sample_steps[:rr]
    metrics = np.zeros((rr, 19), dtype=np.float64)
    history = np.empty((steps + 1, N, 19), dtype=np.float64)
    history[0] = coord
    next_update = start_offsets.copy()
    periods = sample_periods.copy()
    delays = np.maximum(1, np.rint(delay_seconds / dt).astype(np.int64))
    c_force = np.zeros((N, 3))
    c_torque = np.zeros((N, 3))
    c_nu = np.zeros((N, 3))
    z_com = MASSES[0] * MOTHERSHIP_DISTANCE_M / np.sum(MASSES)
    r_goal = np.array([0.0, 0.0, z_com])
    q_goal = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), math.radians(ROTATION_ANGLE_DEG))
    lam_goal = np.ones(3)

    def record(row, time_now, applied_force, applied_torque):
        coord_mean = np.zeros(19)
        for ii in range(N):
            for jj in range(19):
                coord_mean[jj] += coord[ii, jj] / N
        metrics[row, 0] = time_now
        err_total = 0.0
        for ii in range(N):
            err_total += np.linalg.norm(coord[ii] - coord_mean) / N
        metrics[row, 1] = err_total
        coord_acc = c_force.copy()
        lamdd = c_nu.copy()
        alpha = np.zeros((N, 3))
        for ii in range(N):
            alpha[ii] = c_torque[ii]  # normalized virtual inertia J_F = I
        refs = []
        for ii in range(N):
            refs.append(desired_state_for_spacecraft(coord[ii], coord_acc[ii], alpha[ii], lamdd[ii], slots[ii], q_slots[ii]))
        for col, ii in zip((2, 3, 4), (0, 3, 6)):
            metrics[row, col] = np.linalg.norm(sat[ii, 0:3] - refs[ii][0])
        for col, ii in zip((5, 6, 7), (0, 3, 6)):
            metrics[row, col] = np.linalg.norm(sat[ii, 6:10] - refs[ii][3])
        pos0 = sat[0, 0:3]
        pos1 = sat[1, 0:3]
        pos5 = sat[5, 0:3]
        metrics[row, 8] = abs(np.linalg.norm(pos0 - pos1) - np.linalg.norm(pos0 - pos5))
        metrics[row, 9] = abs(np.linalg.norm(sat[2, 0:3] - sat[6, 0:3]) - np.linalg.norm(sat[4, 0:3] - sat[8, 0:3]))
        metrics[row, 10] = np.linalg.norm(sat[0, 6:10] - sat[3, 6:10])
        metrics[row, 11] = np.linalg.norm(sat[3, 6:10] - sat[6, 6:10])
        metrics[row, 12] = np.linalg.norm(sat[6, 6:10] - sat[0, 6:10])
        for j in range(3):
            metrics[row, 13 + j] = applied_force[0, j]
            metrics[row, 16 + j] = applied_torque[0, j]

    last_force = np.zeros((N, 3))
    last_torque = np.zeros((N, 3))
    record(0, 0.0, last_force, last_torque)
    next_record = 1

    for k in range(steps):
        t = k * dt
        history[k] = coord
        # Each local coordination copy samples at its own period and start time.
        for i in range(N):
            if t + 1e-10 < start_offsets[i] or t + 1e-10 < next_update[i]:
                continue
            im = (i - 1) % N
            ip = (i + 1) % N
            hm = max(0, k - delays[i])
            hp = max(0, k - delays[ip])
            cm = history[hm, im]
            cp = history[hp, ip]
            ci = coord[i]
            gamma = CO_DG
            if formation_feedback:
                alpha_now = c_torque[i]
                ref_i = desired_state_for_spacecraft(ci, c_force[i], alpha_now, c_nu[i], slots[i], q_slots[i])
                e_ti = tracking_energy(i, sat, ref_i, coord)
                gamma += FORMATION_FEEDBACK_KF * e_ti
            c_force[i] = (-CO_KG_T * (ci[0:3] - r_goal) - gamma * ci[3:6]
                          - CO_KS_T * (ci[0:3] - cp[0:3]) - CO_DS * (ci[3:6] - cp[3:6])
                          - CO_KS_T * (ci[0:3] - cm[0:3]) - CO_DS * (ci[3:6] - cm[3:6]))
            qerr_goal = quat_mul(quat_conj(q_goal), ci[6:10])
            qerr_next = quat_mul(quat_conj(cp[6:10]), ci[6:10])
            qerr_prev = quat_mul(quat_conj(cm[6:10]), ci[6:10])
            c_torque[i] = (-CO_KG_R * qerr_goal[0:3] - gamma * ci[10:13]
                           - CO_KS_R * qerr_next[0:3] - CO_DS * (ci[10:13] - cp[10:13])
                           - CO_KS_R * qerr_prev[0:3] - CO_DS * (ci[10:13] - cm[10:13]))
            c_nu[i] = (-CO_KG_L * (ci[13:16] - lam_goal) - gamma * ci[16:19]
                       - CO_KS_L * (ci[13:16] - cp[13:16]) - CO_DS_L * (ci[16:19] - cp[16:19])
                       - CO_KS_L * (ci[13:16] - cm[13:16]) - CO_DS_L * (ci[16:19] - cm[16:19]))
            next_update[i] += periods[i]
            while next_update[i] <= t + 1e-10:
                next_update[i] += periods[i]

        coord_acc = c_force.copy()  # m_F = 1
        lamdd = c_nu.copy()
        alpha_coord = c_torque.copy()  # J_F = I and omega × omega = 0
        physical_acc = np.zeros((N, 3))
        physical_alpha = np.zeros((N, 3))
        last_force = np.zeros((N, 3))
        last_torque = np.zeros((N, 3))
        for i in range(N):
            ref = desired_state_for_spacecraft(coord[i], coord_acc[i], alpha_coord[i], lamdd[i], slots[i], q_slots[i])
            rd, vd, ad, qd, wd, alphad = ref
            er = sat[i, 0:3] - rd
            ev = sat[i, 3:6] - vd
            qerr = quat_mul(quat_conj(qd), sat[i, 6:10])
            ew = sat[i, 10:13] - wd
            Ji = SATELLITE_INERTIAS[i]
            raw_force = MASSES[i] * (ad - SAT_KR * er - SAT_KV * ev)
            raw_torque = (Ji @ alphad + 0.5 * np.cross(sat[i, 10:13], Ji @ (sat[i, 10:13] + wd))
                          - SAT_KQ * qerr[0:3] - SAT_KW * ew)
            if saturation:
                fi = np.clip(raw_force, -FORCE_LIMITS[i], FORCE_LIMITS[i])
                ti = np.clip(raw_torque, -TORQUE_LIMITS[i], TORQUE_LIMITS[i])
            else:
                fi = raw_force
                ti = raw_torque
            last_force[i] = fi
            last_torque[i] = ti
            physical_acc[i] = fi / MASSES[i]
            w = sat[i, 10:13]
            physical_alpha[i] = (-np.cross(w, Ji @ w) + ti) / np.diag(Ji)

        old_coord = coord.copy()
        old_sat = sat.copy()
        for i in range(N):
            coord[i, 0:3] = old_coord[i, 0:3] + old_coord[i, 3:6] * dt
            coord[i, 3:6] = old_coord[i, 3:6] + coord_acc[i] * dt
            coord[i, 6:10] = quat_normalize(old_coord[i, 6:10] + quat_dot(old_coord[i, 6:10], old_coord[i, 10:13]) * dt)
            coord[i, 10:13] = old_coord[i, 10:13] + alpha_coord[i] * dt
            coord[i, 13:16] = old_coord[i, 13:16] + old_coord[i, 16:19] * dt
            coord[i, 16:19] = old_coord[i, 16:19] + lamdd[i] * dt
            sat[i, 0:3] = old_sat[i, 0:3] + old_sat[i, 3:6] * dt
            sat[i, 3:6] = old_sat[i, 3:6] + physical_acc[i] * dt
            sat[i, 6:10] = quat_normalize(old_sat[i, 6:10] + quat_dot(old_sat[i, 6:10], old_sat[i, 10:13]) * dt)
            sat[i, 10:13] = old_sat[i, 10:13] + physical_alpha[i] * dt
        history[k + 1] = coord

        if next_record < len(sample_steps) and k + 1 == sample_steps[next_record]:
            # Refresh the current virtual accelerations, then record post-step metrics.
            record(next_record, (k + 1) * dt, last_force, last_torque)
            next_record += 1
        if not np.isfinite(coord).all() or not np.isfinite(sat).all():
            raise FloatingPointError("Non-finite state detected during simulation.")
    return metrics


METRIC_KEYS = ["time_s", "coord_error", "rerr_1", "rerr_4", "rerr_7", "qerr_1", "qerr_4", "qerr_7",
               "relpos_12_16", "relpos_37_59", "relq_14", "relq_47", "relq_71",
               "fx1", "fy1", "fz1", "tx1", "ty1", "tz1"]


def run_case(case_number: int, duration_min: float, dt: float, output_dir: Path,
             save_every_s: float = 5.0) -> dict[str, np.ndarray]:
    """Run one controller comparison case.

    Case 1: no actuator saturation, no formation feedback.
    Case 2: actuator saturation, no formation feedback.
    Case 3: actuator saturation and formation feedback.
    """
    saturation = case_number in (2, 3)
    formation_feedback = case_number == 3
    if NUMBA_AVAILABLE:
        coord0, sat0 = initial_conditions(seed=7)
        slots0, q_slots0 = form_slots()
        steps0 = int(round(duration_min * 60.0 / dt))
        save_stride0 = max(1, int(round(save_every_s / dt)))
        matrix = _simulation_core(coord0, sat0, slots0, q_slots0, steps0, dt, save_stride0,
                                  SAMPLE_PERIODS_S, DELAY_S, START_OFFSETS_S, case_number)
        result = {key: matrix[:, idx].copy() for idx, key in enumerate(METRIC_KEYS)}
        out_csv = output_dir / f"metrics_case_{case_number}.csv"
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(METRIC_KEYS)
            writer.writerows(matrix.tolist())
        print(f"Case {case_number} complete: wrote {out_csv}")
        return result
    coord, sat = initial_conditions(seed=7)
    slots, q_slots = form_slots()
    steps = int(round(duration_min * 60.0 / dt))
    save_stride = max(1, int(round(save_every_s / dt)))
    sample_time = np.arange(steps + 1) * dt

    coord_hist = np.empty((steps + 1, N, 19), dtype=np.float64)
    coord_hist[0] = coord
    start_offsets = START_OFFSETS_S.copy()
    next_update = start_offsets.copy()
    period = SAMPLE_PERIODS_S.copy()
    delays = np.maximum(1, np.rint(DELAY_S / dt).astype(int))
    # Held coordination control values; each copy updates at its own sample time.
    c_force = np.zeros((N, 3))
    c_torque = np.zeros((N, 3))
    c_nu = np.zeros((N, 3))

    # Desired final virtual-structure pose: 45-degree rotation around inertial z.
    r_goal = np.array([0.0, 0.0, MASSES[0] * MOTHERSHIP_DISTANCE_M / MASSES.sum()])
    q_goal = quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), math.radians(ROTATION_ANGLE_DEG))
    lam_goal = np.ones(3)

    records: dict[str, list] = {"time_s": []}
    for name in ["coord_error", "rerr_1", "rerr_4", "rerr_7", "qerr_1", "qerr_4", "qerr_7",
                 "relpos_12_16", "relpos_37_59", "relq_14", "relq_47", "relq_71",
                 "fx1", "fy1", "fz1", "tx1", "ty1", "tz1"]:
        records[name] = []

    save_q_indices = (0, 3, 6)  # spacecraft #1, #4, #7

    def get_coord_derivs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        af, ldd = coordination_accelerations(coord, c_force, c_torque, c_nu)
        alph = np.zeros((N, 3))
        for jj in range(N):
            wj = coord[jj, CO_W]
            alph[jj] = -np.cross(wj, wj) + c_torque[jj]  # J_F = I
        return af, alph, ldd

    def collect(time_now: float, applied_force: np.ndarray, applied_torque: np.ndarray) -> None:
        refs = []
        accs, alphas, lamdds = get_coord_derivs()
        for ii in range(N):
            refs.append(desired_state_for_spacecraft(coord[ii], accs[ii], alphas[ii], lamdds[ii], slots[ii], q_slots[ii]))
        mean_coord = np.mean(coord, axis=0)
        coord_err = float(np.mean(np.linalg.norm(coord - mean_coord, axis=1)))
        records["time_s"].append(time_now)
        records["coord_error"].append(coord_err)
        for key, idx in zip(("rerr_1", "rerr_4", "rerr_7"), save_q_indices):
            records[key].append(float(np.linalg.norm(sat[idx, SA_R] - refs[idx][0])))
        for key, idx in zip(("qerr_1", "qerr_4", "qerr_7"), save_q_indices):
            records[key].append(float(np.linalg.norm(sat[idx, SA_Q] - refs[idx][3])))
        pos = sat[:, SA_R]
        qall = sat[:, SA_Q]
        records["relpos_12_16"].append(abs(np.linalg.norm(pos[0] - pos[1]) - np.linalg.norm(pos[0] - pos[5])))
        records["relpos_37_59"].append(abs(np.linalg.norm(pos[2] - pos[6]) - np.linalg.norm(pos[4] - pos[8])))
        records["relq_14"].append(float(np.linalg.norm(qall[0] - qall[3])))
        records["relq_47"].append(float(np.linalg.norm(qall[3] - qall[6])))
        records["relq_71"].append(float(np.linalg.norm(qall[6] - qall[0])))
        records["fx1"].append(float(applied_force[0, 0])); records["fy1"].append(float(applied_force[0, 1])); records["fz1"].append(float(applied_force[0, 2]))
        records["tx1"].append(float(applied_torque[0, 0])); records["ty1"].append(float(applied_torque[0, 1])); records["tz1"].append(float(applied_torque[0, 2]))

    last_force = np.zeros((N, 3))
    last_torque = np.zeros((N, 3))
    collect(0.0, last_force, last_torque)

    for k in range(steps):
        t = k * dt
        coord_hist[k] = coord
        # Update each local coordination-vector controller asynchronously.
        for i in range(N):
            if t + 1e-10 < start_offsets[i] or t + 1e-10 < next_update[i]:
                continue
            # Delayed neighbor copies, with bidirectional ring topology.
            im = (i - 1) % N
            ip = (i + 1) % N
            hm = max(0, k - int(delays[i]))
            hp = max(0, k - int(delays[ip]))
            cm = coord_hist[hm, im]
            cp = coord_hist[hp, ip]
            ci = coord[i]
            gamma = CO_DG
            if formation_feedback:
                # Local performance feedback Γ_Gi = D_G + K_F e_Ti.
                alpha_now = -np.cross(ci[CO_W], ci[CO_W]) + c_torque[i]
                coord_acc_now = c_force[i]
                ref_i = desired_state_for_spacecraft(ci, c_force[i], alpha_now, c_nu[i], slots[i], q_slots[i])
                e_ti = tracking_energy(i, sat, ref_i, coord)
                gamma += FORMATION_FEEDBACK_KF * e_ti
            c_force[i] = (-CO_KG_T * (ci[CO_R] - r_goal) - gamma * ci[CO_V]
                          - CO_KS_T * (ci[CO_R] - cp[CO_R]) - CO_DS * (ci[CO_V] - cp[CO_V])
                          - CO_KS_T * (ci[CO_R] - cm[CO_R]) - CO_DS * (ci[CO_V] - cm[CO_V]))
            qerr_goal = quat_mul(quat_conj(q_goal), ci[CO_Q])
            qerr_next = quat_mul(quat_conj(cp[CO_Q]), ci[CO_Q])
            qerr_prev = quat_mul(quat_conj(cm[CO_Q]), ci[CO_Q])
            c_torque[i] = (-CO_KG_R * qerr_goal[:3] - gamma * ci[CO_W]
                           - CO_KS_R * qerr_next[:3] - CO_DS * (ci[CO_W] - cp[CO_W])
                           - CO_KS_R * qerr_prev[:3] - CO_DS * (ci[CO_W] - cm[CO_W]))
            c_nu[i] = (-CO_KG_L * (ci[CO_LAM] - lam_goal) - gamma * ci[CO_LAMD]
                       - CO_KS_L * (ci[CO_LAM] - cp[CO_LAM]) - CO_DS_L * (ci[CO_LAMD] - cp[CO_LAMD])
                       - CO_KS_L * (ci[CO_LAM] - cm[CO_LAM]) - CO_DS_L * (ci[CO_LAMD] - cm[CO_LAMD]))
            next_update[i] += period[i]
            # if dt jumps over a due time, skip missed ticks while preserving the actual period.
            while next_update[i] <= t + 1e-10:
                next_update[i] += period[i]

        coord_acc, lamdd = coordination_accelerations(coord, c_force, c_torque, c_nu)
        alpha_coord = np.zeros((N, 3))
        for i in range(N):
            wi = coord[i, CO_W]
            alpha_coord[i] = -np.cross(wi, wi) + c_torque[i]  # normalized J_F = I

        # Compute and apply each satellite's force and torque using (4.6)-(4.7).
        physical_acc = np.zeros((N, 3))
        physical_alpha = np.zeros((N, 3))
        last_force = np.zeros((N, 3))
        last_torque = np.zeros((N, 3))
        for i in range(N):
            ref = desired_state_for_spacecraft(coord[i], coord_acc[i], alpha_coord[i], lamdd[i], slots[i], q_slots[i])
            rd, vd, ad, qd, wd, alphad = ref
            er = sat[i, SA_R] - rd
            ev = sat[i, SA_V] - vd
            qerr = quat_mul(quat_conj(qd), sat[i, SA_Q])
            ew = sat[i, SA_W] - wd
            raw_force = MASSES[i] * (ad - SAT_KR * er - SAT_KV * ev)
            Ji = SATELLITE_INERTIAS[i]
            raw_torque = (Ji @ alphad + 0.5 * np.cross(sat[i, SA_W], Ji @ (sat[i, SA_W] + wd))
                          - SAT_KQ * qerr[:3] - SAT_KW * ew)
            fi = apply_component_saturation(raw_force, FORCE_LIMITS[i], saturation)
            ti = apply_component_saturation(raw_torque, TORQUE_LIMITS[i], saturation)
            last_force[i] = fi
            last_torque[i] = ti
            physical_acc[i] = fi / MASSES[i]
            w = sat[i, SA_W]
            physical_alpha[i] = np.linalg.solve(Ji, -np.cross(w, Ji @ w) + ti)

        # Integrate the physical spacecraft and virtual structures (fixed-step Euler).
        old_coord = coord.copy()
        old_sat = sat.copy()
        for i in range(N):
            coord[i, CO_R] = old_coord[i, CO_R] + old_coord[i, CO_V] * dt
            coord[i, CO_V] = old_coord[i, CO_V] + coord_acc[i] * dt
            coord[i, CO_Q] = quat_normalize(old_coord[i, CO_Q] + quat_dot(old_coord[i, CO_Q], old_coord[i, CO_W]) * dt)
            coord[i, CO_W] = old_coord[i, CO_W] + alpha_coord[i] * dt
            coord[i, CO_LAM] = old_coord[i, CO_LAM] + old_coord[i, CO_LAMD] * dt
            coord[i, CO_LAMD] = old_coord[i, CO_LAMD] + lamdd[i] * dt

            sat[i, SA_R] = old_sat[i, SA_R] + old_sat[i, SA_V] * dt
            sat[i, SA_V] = old_sat[i, SA_V] + physical_acc[i] * dt
            sat[i, SA_Q] = quat_normalize(old_sat[i, SA_Q] + quat_dot(old_sat[i, SA_Q], old_sat[i, SA_W]) * dt)
            sat[i, SA_W] = old_sat[i, SA_W] + physical_alpha[i] * dt

        coord_hist[k + 1] = coord
        if (k + 1) % save_stride == 0 or k + 1 == steps:
            collect((k + 1) * dt, last_force, last_torque)
        if not np.isfinite(coord).all() or not np.isfinite(sat).all():
            raise FloatingPointError(f"Non-finite state at t={(k + 1) * dt:.2f} s in case {case_number}.")

    output = {k: np.asarray(v, dtype=float) for k, v in records.items()}
    out_csv = output_dir / f"metrics_case_{case_number}.csv"
    keys = list(output)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(keys)
        for row in zip(*(output[key] for key in keys)):
            writer.writerow(row)
    print(f"Case {case_number} complete: wrote {out_csv}")
    return output


def save_geometry(output_dir: Path) -> None:
    slots, _ = form_slots()
    base = nominal_coordination_state()[0, CO_R]
    pos = base + slots
    circle = np.linspace(0, 2 * np.pi, 300)
    fig = plt.figure(figsize=(12, 9), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(500 * np.cos(circle), 500 * np.sin(circle), np.zeros_like(circle), label="daughter ring plane")
    ax.scatter(pos[0, 0], pos[0, 1], pos[0, 2], s=90, marker="*", label="mothership #1")
    ax.scatter(pos[1:, 0], pos[1:, 1], pos[1:, 2], s=45, label="daughter spacecraft #2–#9")
    for i, p in enumerate(pos):
        ax.text(p[0], p[1], p[2], f"  #{i+1}", fontsize=8)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
    ax.set_title("Nine-spacecraft geometry (paper §4.2.4 configuration)", fontsize=15, pad=18)
    ax.legend(loc="upper right")
    ax.set_box_aspect((1, 1, 1))
    fig.savefig(output_dir / "figure_4_5_geometry.png", dpi=220, bbox_inches="tight", pad_inches=0.30)



def plot_results(case_data: list[dict[str, np.ndarray]], output_dir: Path) -> None:
    labels = ["Case 1: no saturation, no formation feedback",
              "Case 2: saturation, no formation feedback",
              "Case 3: saturation and formation feedback"]
    times = [d["time_s"] / 60.0 for d in case_data]

    # Figure 4.6 analogue: average coordination error.
    # In the dissertation, Cases 1 and 2 are expected to be identical because
    # saturation does not feed back into the coordination copies in these cases.
    # Use a dashed orange line over the blue line so BOTH are visibly represented.
    fig, ax = plt.subplots(figsize=(12, 8), constrained_layout=True)
    case_styles = [
        dict(color="tab:blue", linestyle="-", linewidth=2.3, zorder=3),
        dict(color="tab:orange", linestyle=(0, (5, 2)), linewidth=1.8,
             marker="o", markersize=3, markevery=max(1, len(times[1]) // 18), zorder=4),
        dict(color="tab:green", linestyle="-.", linewidth=2.0, zorder=2),
    ]
    for d, t, label, style in zip(case_data, times, labels, case_styles):
        ax.plot(t, d["coord_error"], label=label, **style)
    ax.set_xlabel("Time (min)"); ax.set_ylabel("Average coordination-vector error")
    ax.set_title("Figure 4.6 analogue — coordination error", fontsize=15, pad=16)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    fig.savefig(output_dir / "figure_4_6_coordination_error.png", dpi=220, bbox_inches="tight", pad_inches=0.30)

    # Figure 4.7 analogue: absolute position and attitude tracking errors. 
    # Colors are fixed to the legend convention: #1 blue, #4 orange, #7 green.
    fig, axes = plt.subplots(3, 2, figsize=(16, 13), sharex=True)
    spacecraft_specs = [
        ("rerr_1", "qerr_1", "spacecraft #1", "tab:blue", "-", "o"),
        ("rerr_4", "qerr_4", "spacecraft #4", "tab:orange", "--", "s"),
        ("rerr_7", "qerr_7", "spacecraft #7", "tab:green", "-.", "^"),
    ]
    for row, (d, t, label) in enumerate(zip(case_data, times, labels)):
        markevery = max(1, len(t) // 24)
        for rkey, qkey, sc_label, color, linestyle, marker in spacecraft_specs:
            axes[row, 0].plot(t, d[rkey], label=sc_label, color=color,
                              linestyle=linestyle, linewidth=1.9, marker=marker,
                              markersize=3, markevery=markevery)
            axes[row, 1].plot(t, d[qkey], label=sc_label, color=color,
                              linestyle=linestyle, linewidth=1.9, marker=marker,
                              markersize=3, markevery=markevery)
        axes[row, 0].set_ylabel(f"{label}\nPosition error (m)")
        axes[row, 1].set_ylabel("Quaternion error norm")
        axes[row, 0].grid(True, alpha=0.3); axes[row, 1].grid(True, alpha=0.3)
        axes[row, 0].legend(fontsize=8); axes[row, 1].legend(fontsize=8)
    axes[-1, 0].set_xlabel("Time (min)"); axes[-1, 1].set_xlabel("Time (min)")
    fig.suptitle("Figure 4.7 analogue — absolute tracking errors", fontsize=17, y=0.995)
    fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.955], h_pad=2.4, w_pad=2.0)
    fig.savefig(output_dir / "figure_4_7_absolute_errors.png", dpi=220, bbox_inches="tight", pad_inches=0.30)

    # Figure 4.8 analogue: relative position and attitude errors.
    fig, axes = plt.subplots(3, 2, figsize=(16, 13), sharex=True)
    relative_position_specs = [
        ("relpos_12_16", "|‖r1-r2‖ − ‖r1-r6‖|", "tab:blue", "-", "o"),
        ("relpos_37_59", "|‖r3-r7‖ − ‖r5-r9‖|", "tab:orange", "--", "s"),
    ]
    relative_attitude_specs = [
        ("relq_14", "‖q1-q4‖", "tab:blue", "-", "o"),
        ("relq_47", "‖q4-q7‖", "tab:orange", "--", "s"),
        ("relq_71", "‖q7-q1‖", "tab:green", "-.", "^"),
    ]
    for row, (d, t, label) in enumerate(zip(case_data, times, labels)):
        markevery = max(1, len(t) // 24)
        for key, trace_label, color, linestyle, marker in relative_position_specs:
            axes[row, 0].plot(t, d[key], label=trace_label, color=color,
                              linestyle=linestyle, linewidth=1.9,
                              marker=marker, markersize=3, markevery=markevery)
        for key, trace_label, color, linestyle, marker in relative_attitude_specs:
            axes[row, 1].plot(t, d[key], label=trace_label, color=color,
                              linestyle=linestyle, linewidth=1.9,
                              marker=marker, markersize=3, markevery=markevery)
        axes[row, 0].set_ylabel(f"{label}\nRelative position error (m)")
        axes[row, 1].set_ylabel("Relative attitude error")
        axes[row, 0].grid(True, alpha=0.3); axes[row, 1].grid(True, alpha=0.3)
        axes[row, 0].legend(fontsize=8); axes[row, 1].legend(fontsize=8)
    axes[-1, 0].set_xlabel("Time (min)"); axes[-1, 1].set_xlabel("Time (min)")
    fig.suptitle("Figure 4.8 analogue — relative formation errors", fontsize=17, y=0.995)
    fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.955], h_pad=2.4, w_pad=2.0)
    fig.savefig(output_dir / "figure_4_8_relative_errors.png", dpi=220, bbox_inches="tight", pad_inches=0.30)

    # Figure 4.9 analogue: force and torque for spacecraft #1.
    # Distinct line styles help reveal overlapping or near-zero channels.
    fig, axes = plt.subplots(3, 2, figsize=(16, 13), sharex=True)
    input_specs = [
        (("fx1", "Fx"), ("tx1", "τx"), "tab:blue", "-", "o"),
        (("fy1", "Fy"), ("ty1", "τy"), "tab:orange", "--", "s"),
        (("fz1", "Fz"), ("tz1", "τz"), "tab:green", "-.", "^"),
    ]
    for row, (d, t, label) in enumerate(zip(case_data, times, labels)):
        markevery = max(1, len(t) // 24)
        for (fkey, fname), (tkey, tname), color, linestyle, marker in input_specs:
            axes[row, 0].plot(t, d[fkey], label=fname, color=color,
                              linestyle=linestyle, linewidth=1.8,
                              marker=marker, markersize=3, markevery=markevery)
            axes[row, 1].plot(t, d[tkey], label=tname, color=color,
                              linestyle=linestyle, linewidth=1.8,
                              marker=marker, markersize=3, markevery=markevery)
        axes[row, 0].set_ylabel(f"{label}\nForce (N)")
        axes[row, 1].set_ylabel("Torque (N·m)")
        axes[row, 0].grid(True, alpha=0.3); axes[row, 1].grid(True, alpha=0.3)
        axes[row, 0].legend(fontsize=8); axes[row, 1].legend(fontsize=8)
    axes[-1, 0].set_xlabel("Time (min)"); axes[-1, 1].set_xlabel("Time (min)")
    fig.suptitle("Figure 4.9 analogue — control effort for spacecraft #1", fontsize=17, y=0.995)
    fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.955], h_pad=2.4, w_pad=2.0)
    fig.savefig(output_dir / "figure_4_9_control_effort.png", dpi=220, bbox_inches="tight", pad_inches=0.30)


def write_combined_csv(case_data: list[dict[str, np.ndarray]], output_dir: Path) -> None:
    path = output_dir / "metrics_all_cases.csv"
    keys = [k for k in case_data[0].keys() if k != "time_s"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "time_s", *keys])
        for case_no, d in enumerate(case_data, start=1):
            for i in range(len(d["time_s"])):
                writer.writerow([case_no, d["time_s"][i], *[d[k][i] for k in keys]])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-min", type=float, default=150.0,
                        help="simulation duration in minutes (paper graph horizon: 150; default 150)")
    parser.add_argument("--dt", type=float, default=0.2,
                        help="integration step in seconds (default 0.2; sample periods are approximated on this grid)")
    parser.add_argument("--out", type=Path, default=Path("paper_ch4_results"), help="output directory")
    parser.add_argument("--no-show", action="store_true",
                        help="save graphs and CSV files without opening interactive graph windows")
    args = parser.parse_args()
    if args.duration_min <= 0 or args.dt <= 0:
        parser.error("--duration-min and --dt must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    save_geometry(args.out)
    data = []
    for case in (1, 2, 3):
        data.append(run_case(case, args.duration_min, args.dt, args.out))
    plot_results(data, args.out)
    write_combined_csv(data, args.out)
    print("\nSimulation finished.")
    print(f"Plots and CSV files are in: {args.out.resolve()}")
    print("Reminder: this is a paper-informed reproduction; undisclosed parameters remain assumptions.")
    print("Figure 4.6 Cases 1 and 2 overlap by design; dashed orange marks Case 2 and blue marks Case 1.")
    if args.no_show:
        plt.close("all")
        print("Interactive graph windows disabled (--no-show).")
    else:
        print("Opening the five graph windows. Close the graph windows to finish.")
        plt.show()


if __name__ == "__main__":
    main()
