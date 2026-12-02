"""
crazyflie_optitrack_flight.py

Autonomous stable flight of a Crazyflie 2.1 using OptiTrack Motive as the
external position/pose reference, fed into the Crazyflie's onboard Extended
Kalman Filter (EKF) over the Crazyradio PA link.

This version includes a USE_MOCAP toggle so the same script works for both:
  - CrazySim SITL testing (USE_MOCAP = False, URI = udp://127.0.0.1:19850)
  - Real hardware with OptiTrack (USE_MOCAP = True, URI = radio://...)

SETUP (real hardware / mocap path only):
  1. Find `NatNetClient.py` inside your NatNet SDK install, typically under:
       NatNet SDK\\Samples\\PythonClient\\NatNetClient.py
     Copy it (and any sibling .py files it imports, e.g. DataDescriptions.py,
     MoCapData.py) into the same folder as this script.
  2. pip install cflib
  3. In Motive: Data Streaming pane -> enable "Broadcast Frame Data",
     set Local Interface to the NIC on the same network as this PC,
     set Up Axis to Z-up.

NOTE: If a Flow deck v2 is physically mounted on real hardware, its
optical-flow velocity aiding can fight the mocap position updates in the
EKF. For mocap flights, either remove the Flow deck or treat it as
passive/backup only -- don't expect flow + mocap to combine cleanly.
"""

import time
import threading

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.syncLogger import SyncLogger
from cflib.positioning.motion_commander import MotionCommander
from cflib.utils import uri_helper

# ---------------------------------------------------------------------------
# CONFIG - edit these for your setup
# ---------------------------------------------------------------------------
USE_MOCAP = False   # False = CrazySim SITL test (no external pose needed)
                     # True  = real hardware, fed by OptiTrack via NatNet

if USE_MOCAP:
    URI = uri_helper.uri_from_env(default='radio://0/120/2M/E7E7E7E7E7')
else:
    URI = uri_helper.uri_from_env(default='udp://127.0.0.1:19850')

OPTITRACK_SERVER_IP = '10.230.1.75'    # IP of the PC running Motive
OPTITRACK_LOCAL_IP = '10.230.1.75'    # IP of THIS PC, on the same subnet as above -- EDIT ME
USE_MULTICAST = True                    # match Motive's Transmission Type setting

RIGID_BODY_NAME_ID = None               # set to the streaming ID of your rigid
                                         # body asset (see Motive > asset properties,
                                         # or print IDs on first run -- see below)

SEND_FULL_POSE = True                   # True: send_extpose (pos+quat), avoids yaw drift
TAKEOFF_HEIGHT = 0.4                     # meters
FLIGHT_TIME = 5                          # seconds to hover before the path
POSITION_VAR_THRESHOLD = 0.001           # EKF convergence threshold
# ---------------------------------------------------------------------------

# Only import the NatNet client when we're actually going to use mocap --
# this way SITL testing works even if NatNetClient.py isn't present yet.
if USE_MOCAP:
    from NatNetClient import NatNetClient  # copied from NatNet SDK samples

# Shared mocap state, updated by the NatNet callback thread
_latest_pose = {'set': False}
_pose_lock = threading.Lock()

def fly_one_side(mcmd, distance):
    mcmd.forward(distance)
    mcmd.turn_left(90)

def receive_rigid_body_frame(new_id, position, rotation):
    """NatNetClient callback -- fires once per rigid body per frame."""
    if RIGID_BODY_NAME_ID is not None and new_id != RIGID_BODY_NAME_ID:
        return
    with _pose_lock:
        _latest_pose['id'] = new_id
        _latest_pose['position'] = position          # (x, y, z)
        _latest_pose['rotation'] = rotation           # (qx, qy, qz, qw)
        _latest_pose['set'] = True


def wait_for_position_estimator(scf):
    """Blocks until the Kalman filter's position variance has settled,
    meaning it has converged on the position estimate (mocap-fed on
    hardware, sim ground truth in SITL)."""
    print('Waiting for estimator to converge...')
    log_config = LogConfig(name='Kalman Variance', period_in_ms=200)
    log_config.add_variable('kalman.varPX', 'float')
    log_config.add_variable('kalman.varPY', 'float')
    log_config.add_variable('kalman.varPZ', 'float')

    var_history = {'x': [1000] * 10, 'y': [1000] * 10, 'z': [1000] * 10}

    with SyncLogger(scf, log_config) as logger:
        for log_entry in logger:
            data = log_entry[1]
            var_history['x'] = var_history['x'][1:] + [data['kalman.varPX']]
            var_history['y'] = var_history['y'][1:] + [data['kalman.varPY']]
            var_history['z'] = var_history['z'][1:] + [data['kalman.varPZ']]

            spread = {k: max(v) - min(v) for k, v in var_history.items()}
            if all(s < POSITION_VAR_THRESHOLD for s in spread.values()):
                print('Estimator converged.')
                break


def activate_kalman_estimator(cf):
    cf.param.set_value('stabilizer.estimator', '2')  # 2 = EKF


def reset_estimator(cf):
    cf.param.set_value('kalman.resetEstimation', '1')
    time.sleep(0.1)
    cf.param.set_value('kalman.resetEstimation', '0')


def extpos_feed_loop(cf, stop_event, full_pose, rate_hz=100):
    """Reads the latest pose written by the NatNet callback and forwards it
    to the Crazyflie's EKF at a steady rate. Only runs when USE_MOCAP=True."""
    period = 1.0 / rate_hz
    while not stop_event.is_set():
        with _pose_lock:
            ready = _latest_pose.get('set', False)
            if ready:
                x, y, z = _latest_pose['position']
                qx, qy, qz, qw = _latest_pose['rotation']

        if ready:
            if full_pose:
                cf.extpos.send_extpose(x, y, z, qx, qy, qz, qw)
            else:
                cf.extpos.send_extpos(x, y, z)
        time.sleep(period)


def main():
    cflib.crtp.init_drivers()

    natnet = None
    feed_thread = None
    stop_event = threading.Event()

    if USE_MOCAP:
        print(f'Connecting to Motive/NatNet server at {OPTITRACK_SERVER_IP} ...')
        natnet = NatNetClient()
        natnet.set_client_address(OPTITRACK_LOCAL_IP)
        natnet.set_server_address(OPTITRACK_SERVER_IP)
        natnet.set_use_multicast(USE_MULTICAST)
        natnet.rigid_body_listener = receive_rigid_body_frame
        natnet.run()

        time.sleep(1)
        with _pose_lock:
            if _latest_pose.get('set'):
                print(f"Receiving rigid body id={_latest_pose['id']}  "
                      f"pos={_latest_pose['position']}")
            else:
                print('WARNING: no rigid body frames received yet -- check '
                      'Motive streaming settings, IPs, and multicast setting.')
    else:
        print(f'SITL mode: connecting directly to {URI} (no external mocap feed).')

    with SyncCrazyflie(URI, cf=Crazyflie(rw_cache='./cache')) as scf:
        cf = scf.cf

        activate_kalman_estimator(cf)
        reset_estimator(cf)

        if USE_MOCAP:
            feed_thread = threading.Thread(
                target=extpos_feed_loop,
                args=(cf, stop_event, SEND_FULL_POSE),
                daemon=True,
            )
            feed_thread.start()

        # Let the EKF settle before arming/flying
        time.sleep(2)
        wait_for_position_estimator(scf)

        try:
            with MotionCommander(scf, default_height=TAKEOFF_HEIGHT) as mcmd:
                time.sleep(FLIGHT_TIME)  # stable hover

                # Example simple square path -- replace with your own
                # waypoint sequence or a trajectory generator.
                for _ in range(4):
                    fly_one_side(mcmd, 0.4)
        finally:
            if USE_MOCAP:
                stop_event.set()
                if feed_thread:
                    feed_thread.join(timeout=2)
                if natnet:
                    natnet.shutdown()


if __name__ == '__main__':
    main()
