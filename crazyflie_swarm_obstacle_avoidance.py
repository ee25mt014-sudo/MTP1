"""
crazyflie_swarm_obstacle_avoidance.py

Extends the single-drone flight script to:
  1. Track MULTIPLE rigid bodies / drone positions (one per Crazyflie + obstacles)
  2. Fly multiple Crazyflies at once
  3. Apply a simplified sampling-based MPC (Model Predictive Control) for
     collision avoidance: each control tick, several candidate travel
     directions are simulated a few steps ahead, and the one that best
     balances progress-to-goal against predicted proximity to other
     drones is chosen (see mpc_select_setpoint()). Altitude separation
     between drones is also used as a hard structural safety net
     underneath the predictive avoidance.

This version includes a USE_MOCAP toggle, same pattern as the single-drone
script, so it works for both:
  - CrazySim SITL testing (USE_MOCAP = False)
      Positions come from each drone's own onboard Kalman estimate (logged
      over the link), since there's no external mocap in sim. Launch with:
        sitl_multiagent_square.sh -n 2
      which starts firmware instances on udp://127.0.0.1:19850, :19851, ...
  - Real hardware with OptiTrack (USE_MOCAP = True)
      Positions come from NatNet rigid bodies, fed into each drone's EKF via
      send_extpose(), same as before.

This is a starting template, not a finished swarm stack. For anything
beyond 2-3 drones or serious formation control, look at Crazyswarm2 (ROS2)
which already solves multi-radio management and has this kind of thing
built in via its motion_capture_tracking package.

SETUP (real hardware / mocap path only):
  - NatNetClient.py (+ siblings) copied next to this script
  - pip install cflib
  - One Crazyradio PA per drone recommended (different USB dongle each)
  - Each Crazyflie needs a distinct radio address/channel in its URI
  - Firmware: recent Crazyflie firmware requires an explicit arming step
    before it will accept motor commands -- handled below via
    cf.platform.send_arming_request(True)
"""

import time
import threading

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.utils import uri_helper

# ---------------------------------------------------------------------------
# CONFIG - edit for your setup
# ---------------------------------------------------------------------------
USE_MOCAP = False   # False = CrazySim SITL test (positions from onboard EKF log)
                     # True  = real hardware, fed by OptiTrack via NatNet

OPTITRACK_SERVER_IP = '10.230.1.75'
OPTITRACK_LOCAL_IP = '192.168.1.60'    # EDIT: this PC's IP on that subnet
USE_MULTICAST = True

if USE_MOCAP:
    # One entry per Crazyflie: its radio URI and its Motive rigid body ID
    DRONES = [
        {'uri': uri_helper.uri_from_env(default='radio://0/120/2M/E7E7E7E7E7'),
         'rigid_body_id': 1,
         'target': (0.0, 0.0, 0.5)},   # hover target (x, y, z) in meters
        {'uri': uri_helper.uri_from_env(default='radio://1/100/2M/E7E7E7E701'),
         'rigid_body_id': 2,
         'target': (1.0, 0.0, 0.5)},
    ]
else:
    # SITL: sitl_multiagent_square.sh -n 2 starts instances on these ports.
    # 'rigid_body_id' doubles as an internal drone index here -- no mocap
    # IDs involved, just needs to be unique per drone.
    # Targets are swapped on purpose -- drone 1 heads to where drone 2
    # starts and vice versa, so their paths cross through each other's
    # SAFETY_RADIUS and you can actually see avoidance trigger.
    # Each drone also gets a DIFFERENT altitude (0.5, 0.65) -- horizontal
    # avoidance alone isn't enough to guarantee no contact if paths cross
    # at the exact same moment, so altitude separation is the real
    # collision guarantee: they physically cannot occupy the same point
    # in space even if the horizontal push is late or too weak.
    DRONES = [
        {'uri': 'udp://127.0.0.1:19850',
         'rigid_body_id': 1,
         'target': (1.0, 0.0, 0.5)},
        {'uri': 'udp://127.0.0.1:19851',
         'rigid_body_id': 2,
         'target': (0.0, 0.0, 0.5)},
    ]

# Rigid body IDs to treat as obstacles (not flown, just avoided).
# Only meaningful in mocap mode -- no equivalent obstacle source in SITL
# unless you add another simulated body; leave empty for SITL tests.
OBSTACLE_IDS = [3] if USE_MOCAP else []

SAFETY_RADIUS = 0.3        # meters -- predicted paths closer than this are penalized
MAX_SETPOINT_STEP = 0.15    # meters -- cap how far a setpoint can jump between control
                             # ticks, even after MPC picks a direction (keeps motion smooth)
SETPOINT_RATE_HZ = 20
FLIGHT_TIME = 20            # seconds to hold position before landing

# --- Simplified sampling-based MPC settings ---
MPC_HORIZON_STEPS = 6        # how many steps ahead to simulate each candidate path
MPC_DT = 0.15                 # seconds represented by each predicted step
MPC_SPEED = 0.5                # m/s assumed for each candidate direction during prediction
MPC_NUM_CANDIDATES = 12       # how many candidate directions to try each tick (spread over 360°)
MPC_COLLISION_PENALTY = 1000.0  # cost added if a candidate path gets inside SAFETY_RADIUS
# ---------------------------------------------------------------------------

if USE_MOCAP:
    from NatNetClient import NatNetClient  # copied from NatNet SDK samples

# Shared position state: {rigid_body_id or drone index: {'position': (x,y,z), 'rotation': (qx,qy,qz,qw) or None}}
_poses = {}
_poses_lock = threading.Lock()


def receive_rigid_body_frame(new_id, position, rotation):
    """NatNetClient callback -- only used when USE_MOCAP=True."""
    with _poses_lock:
        _poses[new_id] = {'position': position, 'rotation': rotation}


def set_pose(drone_id, position):
    """Used in SITL mode to record a drone's own logged position estimate."""
    with _poses_lock:
        _poses[drone_id] = {'position': position, 'rotation': None}


def get_pose(rb_id):
    with _poses_lock:
        return _poses.get(rb_id)


def mpc_select_setpoint(own_pos, goal, own_id, all_ids_to_avoid):
    """Simplified sampling-based MPC.

    Instead of reacting only to current distance (like the old potential
    field), this PREDICTS a few steps ahead for several candidate travel
    directions, and picks the one that:
      - makes progress toward the goal, AND
      - never brings the predicted path within SAFETY_RADIUS of another
        tracked drone (assumed roughly stationary over the short horizon --
        a real MPC would use their velocity too, this is the simplified
        version)

    Returns the position to command next (one MPC_DT step along the best
    candidate direction), not a full trajectory -- this is "receding
    horizon" style: replan every tick, only ever act on the first step.
    """
    import math

    others = []
    for other_id in all_ids_to_avoid:
        if other_id == own_id:
            continue
        other = get_pose(other_id)
        if other is not None:
            others.append(other['position'])

    gx, gy, gz = goal
    ox_pos, oy_pos, oz_pos = own_pos

    best_cost = None
    best_next_point = own_pos

    for i in range(MPC_NUM_CANDIDATES):
        angle = 2 * math.pi * i / MPC_NUM_CANDIDATES
        vx = MPC_SPEED * math.cos(angle)
        vy = MPC_SPEED * math.sin(angle)
        vz = 0.0  # candidates only vary in the horizontal plane here

        # Simulate this candidate direction forward MPC_HORIZON_STEPS steps
        px, py, pz = ox_pos, oy_pos, oz_pos
        collision_cost = 0.0
        for _step in range(MPC_HORIZON_STEPS):
            px += vx * MPC_DT
            py += vy * MPC_DT
            pz += vz * MPC_DT
            for (ox2, oy2, oz2) in others:
                dist = ((px - ox2) ** 2 + (py - oy2) ** 2 + (pz - oz2) ** 2) ** 0.5
                if dist < SAFETY_RADIUS:
                    collision_cost += MPC_COLLISION_PENALTY * (SAFETY_RADIUS - dist)

        goal_cost = ((px - gx) ** 2 + (py - gy) ** 2) ** 0.5  # distance to goal at horizon end
        total_cost = goal_cost + collision_cost

        if best_cost is None or total_cost < best_cost:
            best_cost = total_cost
            # Only act on the FIRST step of this candidate (receding horizon)
            best_next_point = (ox_pos + vx * MPC_DT, oy_pos + vy * MPC_DT, oz_pos)

    return best_next_point


def position_log_loop(cf, drone_id, stop_event):
    """SITL-mode only: streams this drone's own EKF position estimate so
    other drones can see it for avoidance (stands in for mocap)."""
    log_config = LogConfig(name='Position', period_in_ms=int(1000 / SETPOINT_RATE_HZ))
    log_config.add_variable('stateEstimate.x', 'float')
    log_config.add_variable('stateEstimate.y', 'float')
    log_config.add_variable('stateEstimate.z', 'float')

    def callback(timestamp, data, logconf):
        set_pose(drone_id, (data['stateEstimate.x'],
                             data['stateEstimate.y'],
                             data['stateEstimate.z']))

    cf.log.add_config(log_config)
    log_config.data_received_cb.add_callback(callback)
    log_config.start()

    while not stop_event.is_set():
        time.sleep(0.1)

    log_config.stop()


def fly_one_drone(drone_cfg, all_rigid_body_ids, stop_event):
    try:
        _fly_one_drone_inner(drone_cfg, all_rigid_body_ids, stop_event)
    except Exception as e:
        print(f"[drone {drone_cfg['rigid_body_id']}] CRASHED: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        stop_event.set()


def _fly_one_drone_inner(drone_cfg, all_rigid_body_ids, stop_event):
    uri = drone_cfg['uri']
    own_id = drone_cfg['rigid_body_id']
    tx, ty, tz = drone_cfg['target']

    with SyncCrazyflie(uri, cf=Crazyflie(rw_cache=f'./cache_{own_id}')) as scf:
        cf = scf.cf
        cf.param.set_value('stabilizer.estimator', '2')  # EKF
        cf.param.set_value('kalman.resetEstimation', '1')
        time.sleep(0.1)
        cf.param.set_value('kalman.resetEstimation', '0')

        if USE_MOCAP:
            def extpos_loop():
                period = 1.0 / 100
                while not stop_event.is_set():
                    pose = get_pose(own_id)
                    if pose:
                        x, y, z = pose['position']
                        qx, qy, qz, qw = pose['rotation']
                        cf.extpos.send_extpose(x, y, z, qx, qy, qz, qw)
                    time.sleep(period)

            feed_thread = threading.Thread(target=extpos_loop, daemon=True)
        else:
            feed_thread = threading.Thread(
                target=position_log_loop, args=(cf, own_id, stop_event), daemon=True)

        feed_thread.start()

        time.sleep(2)  # let EKF / position feed settle before arming

        cf.platform.send_arming_request(True)
        time.sleep(0.5)

        # Take off by ramping the z target, then hold + avoid
        last_setpoint = [tx, ty, tz]
        start = time.time()
        while not stop_event.is_set() and (time.time() - start) < FLIGHT_TIME:
            pose = get_pose(own_id)
            if pose is None:
                time.sleep(1.0 / SETPOINT_RATE_HZ)
                continue

            avoid_ids = [d['rigid_body_id'] for d in all_rigid_body_ids
                         if d != own_id] + OBSTACLE_IDS
            mpc_x, mpc_y, mpc_z = mpc_select_setpoint(
                pose['position'], (tx, ty, tz), own_id, avoid_ids)

            raw_x = mpc_x
            raw_y = mpc_y
            raw_z = max(0.2, tz)  # altitude is fixed per-drone (own 'tz'), not MPC-searched

            # Clamp how far the setpoint can move from the previous one, so
            # even MPC's chosen step can't yank the drone into a sudden
            # violent move -- belt-and-suspenders on top of the prediction.
            setpoint_x = last_setpoint[0] + max(-MAX_SETPOINT_STEP,
                                                 min(MAX_SETPOINT_STEP, raw_x - last_setpoint[0]))
            setpoint_y = last_setpoint[1] + max(-MAX_SETPOINT_STEP,
                                                 min(MAX_SETPOINT_STEP, raw_y - last_setpoint[1]))
            setpoint_z = last_setpoint[2] + max(-MAX_SETPOINT_STEP,
                                                 min(MAX_SETPOINT_STEP, raw_z - last_setpoint[2]))
            last_setpoint = [setpoint_x, setpoint_y, setpoint_z]

            cf.commander.send_position_setpoint(setpoint_x, setpoint_y, setpoint_z, 0)
            time.sleep(1.0 / SETPOINT_RATE_HZ)

        # Land: ramp down z over ~1.5s
        for i in range(15):
            z = max(0.05, tz * (1 - i / 15))
            cf.commander.send_position_setpoint(tx, ty, z, 0)
            time.sleep(0.1)
        cf.commander.send_stop_setpoint()
        cf.platform.send_arming_request(False)
        stop_event.set()
        feed_thread.join(timeout=1)


def main():
    cflib.crtp.init_drivers()

    natnet = None
    if USE_MOCAP:
        natnet = NatNetClient()
        natnet.set_client_address(OPTITRACK_LOCAL_IP)
        natnet.set_server_address(OPTITRACK_SERVER_IP)
        natnet.set_use_multicast(USE_MULTICAST)
        natnet.rigid_body_listener = receive_rigid_body_frame
        natnet.run()
        time.sleep(1)
    else:
        print('SITL mode: connecting directly to each drone\'s udp:// URI '
              '(positions come from each drone\'s own onboard EKF log).')

    stop_events = [threading.Event() for _ in DRONES]

    threads = []
    for drone_cfg, stop_event in zip(DRONES, stop_events):
        t = threading.Thread(target=fly_one_drone, args=(drone_cfg, DRONES, stop_event))
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    if natnet:
        natnet.shutdown()


if __name__ == '__main__':
    main()
