"""
crazyflie_swarm_consensus.py

Same mission as before (5 Crazyflies at different start radii converge
simultaneously to a formation around the origin, then land together) --
but now driven by actual DISTRIBUTED CONSENSUS ALGORITHMS instead of a
central coordinator dictating what happens when:

1) RENDEZVOUS VIA AVERAGE CONSENSUS
   Each drone keeps its own belief r_i of where the "formation center"
   is. Every control tick, it nudges r_i toward the average of every
   other drone's belief (classic average-consensus update), plus a
   small pull toward the true origin (a "pinning" / virtual-leader
   term -- without it, pure averaging only makes everyone agree on
   *some* point, not necessarily (0,0)).

       r_i(t+1) = r_i(t) + eps * sum_j (r_j(t) - r_i(t)) - eps_leader * r_i(t)

   All 5 beliefs mathematically converge to (0,0). Each drone's actual
   flight target = r_i(t) + its own fixed offset on the target circle,
   so the group converges into the formation, not a single point.

2) SYNCHRONIZED TAKEOFF/LANDING VIA MIN-CONSENSUS
   Each drone holds a local readiness bit b_i in {0,1}. Every tick:

       b_i(t+1) = min( own_condition_met, min_j b_j(t) )

   This is the standard distributed-agreement primitive: b_i can only
   become 1 once EVERY drone's bit is 1 -- so "all agree" propagates
   through the group with no single thread acting as boss. Used here
   for both the takeoff-complete handshake and the landing handshake.

Collision avoidance (potential-field repulsion) is unchanged from the
previous version and still runs continuously, including during the
smooth landing descent.

Works with CrazySim SITL (cf2 firmware over UDP) the same way it would
with real Crazyflies over a Crazyradio -- just change URI_LIST. On real
hardware, replace the shared in-process dicts with actual inter-drone
messaging (e.g. ESP-NOW, UDP broadcast, or a shared MQTT topic) and the
exact same update equations apply -- that's the point of consensus
algorithms: they don't require a central authority, only communication
with some set of neighbors.
"""

import math
import time
import threading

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

START_RADII = [1.5, 2.0, 2.5, 3.0, 3.5]     # m, one per URI, same order
TARGET_RADIUS = 0.4                          # m, converge-to radius

FLIGHT_ALTITUDE = 1.0      # m
TAKEOFF_DURATION = 3.0     # s

# --- collision avoidance tuning ---
SAFE_DIST = 0.4
CRITICAL_DIST = 0.2
REPULSE_GAIN = 1.4
ATTRACT_GAIN = 0.6
MAX_SPEED = 0.5
CONTROL_HZ = 10
POS_TOLERANCE = 0.08
CONVERGE_TIMEOUT = 25.0    # s -- overall safety cutoff for the whole mission phase

# --- rendezvous consensus tuning ---
CONSENSUS_EPS = 0.15       # averaging gain toward neighbors' beliefs (0-1)
CONSENSUS_LEADER_GAIN = 0.05  # pull-toward-origin gain (the "pinning" term)

HOLD_DURATION = 5.0

# --- smooth landing tuning ---
LAND_SLOW_ALT = 0.3
TOUCHDOWN_ALT = 0.06
LAND_SPEED_FAST = 0.35
LAND_SPEED_SLOW = 0.12
LAND_TIMEOUT = 12.0

# how many consecutive ticks a min-consensus bit must stay at 1 before we
# trust it -- guards against a single stale/racy read flipping it early
CONSENSUS_SETTLE_TICKS = 5

assert len(START_RADII) == NUM_DRONES

_min_safe_radius = SAFE_DIST / (2 * math.sin(math.pi / NUM_DRONES))
if TARGET_RADIUS < _min_safe_radius:
    print(f'WARNING: TARGET_RADIUS={TARGET_RADIUS} puts final positions closer '
          f'than SAFE_DIST={SAFE_DIST} apart. Raising TARGET_RADIUS to '
          f'{_min_safe_radius:.2f}.')
    TARGET_RADIUS = _min_safe_radius

# --- shared state (stand-ins for inter-drone messages) ---
positions = {uri: None for uri in URI_LIST}
positions_lock = threading.Lock()

# each drone's current belief of the formation center (consensus state)
centers = {uri: None for uri in URI_LIST}     # filled in once start positions known
centers_lock = threading.Lock()

# min-consensus bits for the two group handshakes
takeoff_bits = {uri: 0 for uri in URI_LIST}
takeoff_lock = threading.Lock()
land_bits = {uri: 0 for uri in URI_LIST}
land_lock = threading.Lock()


def angle_for_index(i, n=NUM_DRONES):
    return 2 * math.pi * i / n


def start_position(i):
    theta = angle_for_index(i)
    r = START_RADII[i]
    return r * math.cos(theta), r * math.sin(theta)


def offset_for_index(i):
    """Drone i's fixed position within the formation, relative to the
    (consensus-agreed) formation center."""
    theta = angle_for_index(i)
    return TARGET_RADIUS * math.cos(theta), TARGET_RADIUS * math.sin(theta)


# ---------------------------------------------------------------------------
# Position logging
# ---------------------------------------------------------------------------

def start_position_logging(scf: SyncCrazyflie, uri):
    log_conf = LogConfig(name='Position', period_in_ms=1000 // CONTROL_HZ)
    log_conf.add_variable('stateEstimate.x', 'float')
    log_conf.add_variable('stateEstimate.y', 'float')
    log_conf.add_variable('stateEstimate.z', 'float')

    def on_data(timestamp, data, logconf):
        with positions_lock:
            positions[uri] = (data['stateEstimate.x'],
                               data['stateEstimate.y'],
                               data['stateEstimate.z'])

    scf.cf.log.add_config(log_conf)
    log_conf.data_received_cb.add_callback(on_data)
    log_conf.start()
    return log_conf


# ---------------------------------------------------------------------------
# 1) Average-consensus rendezvous update
# ---------------------------------------------------------------------------

def consensus_update_center(uri):
    """One discrete-time average-consensus step for this drone's belief
    of the formation center, pinned toward the true origin. Reads every
    other drone's current belief (its 'neighbors' -- here, all-to-all;
    on real distributed hardware this would be whichever drones are in
    radio range) and nudges its own belief toward their average, with a
    small extra pull toward (0,0) so the group doesn't just agree on an
    arbitrary point."""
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


# ---------------------------------------------------------------------------
# 2) Min-consensus group-agreement primitive (reused for takeoff & landing)
# ---------------------------------------------------------------------------

def min_consensus_step(uri, own_condition_met: bool, bits: dict, lock: threading.Lock):
    """Publish this drone's own reading, then check whether the whole
    group agrees. Each drone ALWAYS writes its own true/false reading --
    it does not wait for others before publishing. Agreement (return 1)
    only happens once every drone's published bit is 1, but publishing
    is never gated behind that -- otherwise nobody can ever go first and
    the group deadlocks at all-zero forever."""
    with lock:
        bits[uri] = 1 if own_condition_met else 0
        all_agree = all(v == 1 for v in bits.values())
    return 1 if all_agree else 0


# ---------------------------------------------------------------------------
# Potential-field collision avoidance (unchanged)
# ---------------------------------------------------------------------------

def compute_velocity(uri, my_pos, target):
    mx, my, mz = my_pos
    tx, ty = target

    dx, dy = tx - mx, ty - my
    dist_to_target = math.hypot(dx, dy)
    vx = ATTRACT_GAIN * dx if dist_to_target > 1e-6 else 0.0
    vy = ATTRACT_GAIN * dy if dist_to_target > 1e-6 else 0.0

    with positions_lock:
        others = [(u, p) for u, p in positions.items() if u != uri and p is not None]

    for other_uri, (ox, oy, oz) in others:
        sep_x, sep_y = mx - ox, my - oy
        dist = math.hypot(sep_x, sep_y)
        if dist < 1e-6:
            dist = 1e-6
        if dist < SAFE_DIST:
            strength = REPULSE_GAIN * (SAFE_DIST - dist) / SAFE_DIST
            vx += strength * (sep_x / dist)
            vy += strength * (sep_y / dist)
        if dist < CRITICAL_DIST:
            vx = strength * (sep_x / dist) * 2.0
            vy = strength * (sep_y / dist) * 2.0

    speed = math.hypot(vx, vy)
    if speed > MAX_SPEED:
        vx = vx / speed * MAX_SPEED
        vy = vy / speed * MAX_SPEED

    return vx, vy, dist_to_target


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

    print(f'[{uri}] formation offset=({ox:.2f}, {oy:.2f})')

    # Initialize this drone's consensus belief to its own starting point,
    # since that's the only thing it "knows" before any exchange happens.
    sx, sy = start_position(idx)
    with centers_lock:
        centers[uri] = (sx, sy)

    hl_commander.takeoff(FLIGHT_ALTITUDE, TAKEOFF_DURATION)
    time.sleep(TAKEOFF_DURATION)

    # --- min-consensus handshake: don't move inward until every drone
    # agrees it has finished takeoff ---
    dt = 1.0 / CONTROL_HZ
    settle = 0
    while settle < CONSENSUS_SETTLE_TICKS:
        bit = min_consensus_step(uri, True, takeoff_bits, takeoff_lock)
        settle = settle + 1 if bit == 1 else 0
        time.sleep(dt)

    # --- rendezvous: consensus-driven convergence to the formation ---
    elapsed = 0.0
    own_converged = False
    settle = 0
    while elapsed < CONVERGE_TIMEOUT:
        consensus_update_center(uri)

        with centers_lock:
            cx, cy = centers[uri]
        target = (cx + ox, cy + oy)

        with positions_lock:
            my_pos = positions.get(uri)

        if my_pos is not None:
            vx, vy, dist_to_target = compute_velocity(uri, my_pos, target)
            own_converged = dist_to_target < POS_TOLERANCE
            if own_converged:
                vx = vy = 0.0
            cf.commander.send_velocity_world_setpoint(vx, vy, 0.0, 0.0)

        # feed this drone's own convergence status into the same
        # min-consensus primitive used for takeoff -- reusing land_bits
        # here would be wrong (different phase), so use a fresh table
        # scoped to this phase via closure-free shared dict below.
        bit = min_consensus_step(uri, own_converged, _rendezvous_bits, _rendezvous_lock)
        settle = settle + 1 if bit == 1 else 0
        if settle >= CONSENSUS_SETTLE_TICKS:
            break

        time.sleep(dt)
        elapsed += dt

    # --- min-consensus handshake: don't land until every drone agrees
    # the group has converged ---
    settle = 0
    while settle < CONSENSUS_SETTLE_TICKS:
        bit = min_consensus_step(uri, True, land_bits, land_lock)
        settle = settle + 1 if bit == 1 else 0
        with positions_lock:
            my_pos = positions.get(uri)
        if my_pos is not None:
            cf.commander.send_velocity_world_setpoint(0.0, 0.0, 0.0, 0.0)
        time.sleep(dt)

    time.sleep(HOLD_DURATION)

    # --- smooth, staged landing (collision avoidance still active) ---
    land_elapsed = 0.0
    while land_elapsed < LAND_TIMEOUT:
        with positions_lock:
            my_pos = positions.get(uri)
        if my_pos is None:
            time.sleep(dt)
            land_elapsed += dt
            continue

        z = my_pos[2]
        if z <= TOUCHDOWN_ALT:
            break

        with centers_lock:
            cx, cy = centers[uri]
        vx, vy, _ = compute_velocity(uri, my_pos, (cx + ox, cy + oy))
        vz = -LAND_SPEED_SLOW if z < LAND_SLOW_ALT else -LAND_SPEED_FAST

        cf.commander.send_velocity_world_setpoint(vx, vy, vz, 0.0)
        time.sleep(dt)
        land_elapsed += dt

    cf.commander.send_stop_setpoint()
    log_conf.stop()
    hl_commander.stop()


# rendezvous-phase min-consensus bits (separate table from takeoff/land)
_rendezvous_bits = {uri: 0 for uri in URI_LIST}
_rendezvous_lock = threading.Lock()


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

    print('Sequence complete -- all drones landed via consensus agreement.')


if __name__ == '__main__':
    main()
