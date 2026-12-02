"""
crazyflie_swarm_mpc_consensus_converge.py

Mission: N Crazyflies start at different distances from the origin and
converge simultaneously to a small target radius around the origin,
using:

  - CONSENSUS for coordination: each drone's belief of the "formation
    center" converges via average consensus + a pull toward the true
    origin (pinning). Min-consensus bits gate takeoff and landing so
    the whole group moves together with no central coordinator.

  - MPC for control: each drone solves a receding-horizon QP to pick
    its velocity, tracking its consensus target while treating every
    other drone's predicted position as a collision-avoidance
    constraint (with a soft slack so the solver can never go
    infeasible).

IMPORTANT DESIGN CHANGE from the earlier version: solving and sending
are now DECOUPLED. Each drone runs two loops:
  - a background SOLVER loop that repeatedly re-solves the MPC problem
    and stores the latest answer
  - the main SENDER loop that sends a velocity setpoint at a steady
    10Hz, always using whatever the latest solved velocity is -- even
    if the solver is still working on a fresher one
This means a slow solve (which gets slower as the number of drones or
the horizon grows) never starves the firmware's setpoint stream, which
was the most likely cause of dropped connections in the earlier
combined-loop version.

Requires: pip install cvxpy osqp --break-system-packages

Works with CrazySim SITL the same way as the previous scripts -- just
change URI_LIST for real hardware.
"""

import math
import time
import threading

import numpy as np
import cvxpy as cp

import cflib.crtp
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.swarm import CachedCfFactory, Swarm
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

URI_LIST = [
    'udp://0.0.0.0:19850',
    'udp://0.0.0.0:19851',
    'udp://0.0.0.0:19852',
    'udp://0.0.0.0:19853',
    'udp://0.0.0.0:19854',
]
NUM_DRONES = len(URI_LIST)

START_RADII = [1.5, 2.0, 2.5, 3.0, 3.5]   # m, one per URI, same order
TARGET_RADIUS = 0.5                        # m, small distance from origin to converge to

FLIGHT_ALTITUDE = 1.0
TAKEOFF_DURATION = 3.0

SAFE_DIST = 0.5             # m, min separation between drones
CRITICAL_DIST = 0.4
MAX_SPEED = 0.5
SEND_HZ = 10                # setpoint send rate -- steady, never blocked by solving
SOLVE_HZ = 5                 # how often the background solver re-solves
POS_TOLERANCE = 0.08
CONVERGE_TIMEOUT = 30.0

# --- MPC tuning ---
MPC_HORIZON = 5
Q_TRACK = 5.0
R_SMOOTH = 1.0
SLACK_PENALTY = 5000.0
SLACK_PENALTY_CRITICAL = 50000.0

# --- rendezvous consensus tuning ---
CONSENSUS_EPS = 0.15
CONSENSUS_LEADER_GAIN = 0.05

HOLD_DURATION = 5.0

# --- smooth landing tuning ---
LAND_SLOW_ALT = 0.3
TOUCHDOWN_ALT = 0.06
LAND_SPEED_FAST = 0.35
LAND_SPEED_SLOW = 0.12
LAND_TIMEOUT = 12.0

CONSENSUS_SETTLE_TICKS = 5

assert len(START_RADII) == NUM_DRONES

_min_safe_radius = SAFE_DIST / (2 * math.sin(math.pi / NUM_DRONES))
if TARGET_RADIUS < _min_safe_radius:
    print(f'WARNING: raising TARGET_RADIUS to {_min_safe_radius:.2f} for safe spacing.')
    TARGET_RADIUS = _min_safe_radius

SEND_DT = 1.0 / SEND_HZ
SOLVE_DT = 1.0 / SOLVE_HZ

# --- shared state ---
positions = {uri: None for uri in URI_LIST}       # (x, y, z, vx, vy)
positions_lock = threading.Lock()

centers = {uri: None for uri in URI_LIST}          # consensus belief of formation center
centers_lock = threading.Lock()

latest_velocity = {uri: (0.0, 0.0) for uri in URI_LIST}   # latest MPC solution per drone
velocity_lock = threading.Lock()

takeoff_bits = {uri: 0 for uri in URI_LIST}
takeoff_lock = threading.Lock()
land_bits = {uri: 0 for uri in URI_LIST}
land_lock = threading.Lock()
_rendezvous_bits = {uri: 0 for uri in URI_LIST}
_rendezvous_lock = threading.Lock()

# cvxpy is not reliably thread-safe -- serialize the ENTIRE solve (variable
# creation through problem.solve()) across drones with this lock.
mpc_solve_lock = threading.Lock()


def angle_for_index(i, n=NUM_DRONES):
    return 2 * math.pi * i / n


def start_position(i):
    theta = angle_for_index(i)
    r = START_RADII[i]
    return r * math.cos(theta), r * math.sin(theta)


def offset_for_index(i):
    theta = angle_for_index(i)
    return TARGET_RADIUS * math.cos(theta), TARGET_RADIUS * math.sin(theta)


# ---------------------------------------------------------------------------
# Position + velocity logging
# ---------------------------------------------------------------------------

def start_position_logging(scf: SyncCrazyflie, uri):
    log_conf = LogConfig(name='PosVel', period_in_ms=1000 // SEND_HZ)
    log_conf.add_variable('stateEstimate.x', 'float')
    log_conf.add_variable('stateEstimate.y', 'float')
    log_conf.add_variable('stateEstimate.z', 'float')
    log_conf.add_variable('stateEstimate.vx', 'float')
    log_conf.add_variable('stateEstimate.vy', 'float')

    def on_data(timestamp, data, logconf):
        with positions_lock:
            positions[uri] = (data['stateEstimate.x'],
                               data['stateEstimate.y'],
                               data['stateEstimate.z'],
                               data['stateEstimate.vx'],
                               data['stateEstimate.vy'])

    scf.cf.log.add_config(log_conf)
    log_conf.data_received_cb.add_callback(on_data)
    log_conf.start()
    return log_conf


# ---------------------------------------------------------------------------
# Consensus
# ---------------------------------------------------------------------------

def consensus_update_center(uri):
    with centers_lock:
        my_r = centers[uri]
        neighbor_rs = [r for u, r in centers.items() if u != uri and r is not None]
    if my_r is None:
        return
    rx, ry = my_r
    if neighbor_rs:
        avg_dx = sum(nr[0] - rx for nr in neighbor_rs) / len(neighbor_rs)
        avg_dy = sum(nr[1] - ry for nr in neighbor_rs) / len(neighbor_rs)
    else:
        avg_dx = avg_dy = 0.0
    new_rx = rx + CONSENSUS_EPS * avg_dx - CONSENSUS_LEADER_GAIN * rx
    new_ry = ry + CONSENSUS_EPS * avg_dy - CONSENSUS_LEADER_GAIN * ry
    with centers_lock:
        centers[uri] = (new_rx, new_ry)


def min_consensus_step(uri, own_condition_met: bool, bits: dict, lock: threading.Lock):
    with lock:
        bits[uri] = 1 if own_condition_met else 0
        all_agree = all(v == 1 for v in bits.values())
    return 1 if all_agree else 0


# ---------------------------------------------------------------------------
# MPC solve (locked as a whole -- see mpc_solve_lock above)
# ---------------------------------------------------------------------------

def solve_mpc_velocity(uri, my_pos, my_vel, target):
    mx, my = my_pos
    mvx, mvy = my_vel
    tx, ty = target

    with positions_lock:
        neighbors = [(u, p) for u, p in positions.items()
                     if u != uri and p is not None]

    with mpc_solve_lock:
        N = MPC_HORIZON
        V = cp.Variable((N, 2))
        P = cp.vstack([
            cp.sum(V[:k, :], axis=0) if k > 0 else np.zeros(2)
            for k in range(N)
        ]) * SOLVE_DT + np.array([mx, my])

        cost = 0
        constraints = [cp.norm(V[k, :], 2) <= MAX_SPEED for k in range(N)]
        prev_v = np.array([mvx, mvy])
        for k in range(N):
            cost += Q_TRACK * cp.sum_squares(P[k, :] - np.array([tx, ty]))
            cost += R_SMOOTH * cp.sum_squares(V[k, :] - (prev_v if k == 0 else V[k - 1, :]))

        for other_uri, (ox, oy, oz, ovx, ovy) in neighbors:
            rel = np.array([mx - ox, my - oy])
            dist_now = np.linalg.norm(rel)
            n_hat = rel / dist_now if dist_now > 1e-6 else np.array([1.0, 0.0])
            penalty = SLACK_PENALTY_CRITICAL if dist_now < CRITICAL_DIST else SLACK_PENALTY
            for k in range(N):
                t_k = (k + 1) * SOLVE_DT
                neighbor_pred = np.array([ox + ovx * t_k, oy + ovy * t_k])
                slack = cp.Variable(nonneg=True)
                constraints.append(n_hat @ (P[k, :] - neighbor_pred) >= SAFE_DIST - slack)
                cost += penalty * cp.square(slack)

        problem = cp.Problem(cp.Minimize(cost), constraints)
        try:
            problem.solve(solver=cp.CLARABEL, warm_start=True, verbose=False)
            if V.value is None:
                raise ValueError('no solution')
            vx, vy = V.value[0]
            return float(vx), float(vy)
        except Exception as e:
            dx, dy = tx - mx, ty - my
            dist = math.hypot(dx, dy)
            if dist < 1e-6:
                return 0.0, 0.0
            speed = min(MAX_SPEED, dist)
            print(f'[{uri}] MPC solve failed ({e}), using fallback command')
            return speed * dx / dist, speed * dy / dist


# ---------------------------------------------------------------------------
# Background solver loop -- runs continuously, decoupled from sending
# ---------------------------------------------------------------------------

def solver_loop(uri, ox, oy, stop_event: threading.Event):
    """Repeatedly: update consensus belief, solve MPC, publish the
    result to latest_velocity. Runs on its own thread per drone, at
    SOLVE_HZ, independent of how fast the sender loop is running."""
    while not stop_event.is_set():
        consensus_update_center(uri)
        with centers_lock:
            c = centers[uri]
        if c is None:
            time.sleep(SOLVE_DT)
            continue
        cx, cy = c
        target = (cx + ox, cy + oy)

        with positions_lock:
            my_pos = positions.get(uri)
        if my_pos is None:
            time.sleep(SOLVE_DT)
            continue

        mx, my, mz, mvx, mvy = my_pos
        vx, vy = solve_mpc_velocity(uri, (mx, my), (mvx, mvy), target)

        with velocity_lock:
            latest_velocity[uri] = (vx, vy)

        time.sleep(SOLVE_DT)


# ---------------------------------------------------------------------------
# Per-drone flight sequence
# ---------------------------------------------------------------------------

def run_sequence(scf: SyncCrazyflie, uri):
    idx = URI_LIST.index(uri)
    ox, oy = offset_for_index(idx)

    cf = scf.cf
    hl_commander = cf.high_level_commander

    log_conf = start_position_logging(scf, uri)
    time.sleep(0.5)

    print(f'[{uri}] target offset from origin=({ox:.2f}, {oy:.2f})')

    sx, sy = start_position(idx)
    with centers_lock:
        centers[uri] = (sx, sy)

    hl_commander.takeoff(FLIGHT_ALTITUDE, TAKEOFF_DURATION)
    time.sleep(TAKEOFF_DURATION)

    # --- takeoff handshake ---
    settle = 0
    while settle < CONSENSUS_SETTLE_TICKS:
        bit = min_consensus_step(uri, True, takeoff_bits, takeoff_lock)
        settle = settle + 1 if bit == 1 else 0
        time.sleep(SEND_DT)

    # --- start the background solver thread for the converge phase ---
    stop_solver = threading.Event()
    solver_thread = threading.Thread(target=solver_loop, args=(uri, ox, oy, stop_solver))
    solver_thread.start()

    # --- sender loop: steady SEND_HZ, always uses latest solved velocity ---
    elapsed = 0.0
    own_converged = False
    settle = 0
    while elapsed < CONVERGE_TIMEOUT:
        with centers_lock:
            c = centers[uri]
        with positions_lock:
            my_pos = positions.get(uri)

        if c is not None and my_pos is not None:
            cx, cy = c
            target = (cx + ox, cy + oy)
            mx, my = my_pos[0], my_pos[1]
            dist_to_target = math.hypot(target[0] - mx, target[1] - my)
            own_converged = dist_to_target < POS_TOLERANCE

            if own_converged:
                vx, vy = 0.0, 0.0
            else:
                with velocity_lock:
                    vx, vy = latest_velocity[uri]

            cf.commander.send_velocity_world_setpoint(vx, vy, 0.0, 0.0)

        bit = min_consensus_step(uri, own_converged, _rendezvous_bits, _rendezvous_lock)
        settle = settle + 1 if bit == 1 else 0
        if settle >= CONSENSUS_SETTLE_TICKS:
            break

        time.sleep(SEND_DT)
        elapsed += SEND_DT

    stop_solver.set()
    solver_thread.join(timeout=1.0)

    # --- landing handshake ---
    settle = 0
    while settle < CONSENSUS_SETTLE_TICKS:
        bit = min_consensus_step(uri, True, land_bits, land_lock)
        settle = settle + 1 if bit == 1 else 0
        cf.commander.send_velocity_world_setpoint(0.0, 0.0, 0.0, 0.0)
        time.sleep(SEND_DT)

    time.sleep(HOLD_DURATION)

    # --- smooth landing (synchronous MPC calls are fine here -- drones
    # are already stationary/converged, much less time pressure) ---
    with centers_lock:
        cx, cy = centers[uri]
    target = (cx + ox, cy + oy)

    land_elapsed = 0.0
    while land_elapsed < LAND_TIMEOUT:
        with positions_lock:
            my_pos = positions.get(uri)
        if my_pos is None:
            time.sleep(SEND_DT)
            land_elapsed += SEND_DT
            continue

        mx, my, mz, mvx, mvy = my_pos
        if mz <= TOUCHDOWN_ALT:
            break

        vx, vy = solve_mpc_velocity(uri, (mx, my), (mvx, mvy), target)
        vz = -LAND_SPEED_SLOW if mz < LAND_SLOW_ALT else -LAND_SPEED_FAST

        cf.commander.send_velocity_world_setpoint(vx, vy, vz, 0.0)
        time.sleep(SEND_DT)
        land_elapsed += SEND_DT

    cf.commander.send_stop_setpoint()
    log_conf.stop()
    hl_commander.stop()


def main():
    cflib.crtp.init_drivers()
    factory = CachedCfFactory(rw_cache='./cache')

    with Swarm(URI_LIST, factory=factory) as swarm:
        print('Connected to all drones. Resetting estimators...')
        swarm.reset_estimators()

        threads = []
        for uri in URI_LIST:
            scf = swarm._cfs[uri]
            t = threading.Thread(target=run_sequence, args=(scf, uri))
            t.start()
            threads.append(t)

        for t in threads:
            t.join()

    print('Sequence complete -- MPC + consensus converge mission finished.')


if __name__ == '__main__':
    main()
