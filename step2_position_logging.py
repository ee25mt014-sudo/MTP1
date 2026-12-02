import time
import cflib.crtp

from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.log import LogConfig


URI = "udp://127.0.0.1:19850"


# --------------------------------------------------
# Position variables
# --------------------------------------------------

position = {
    "x": 0.0,
    "y": 0.0,
    "z": 0.0
}


# --------------------------------------------------
# Logging callback
# --------------------------------------------------

def log_position(timestamp, data, logconf):

    position["x"] = data["stateEstimate.x"]
    position["y"] = data["stateEstimate.y"]
    position["z"] = data["stateEstimate.z"]

    print(
        f"Position: "
        f"x={position['x']:.3f} m, "
        f"y={position['y']:.3f} m, "
        f"z={position['z']:.3f} m"
    )


# --------------------------------------------------
# Logging error callback
# --------------------------------------------------

def log_error(logconf, msg):
    print("Logging error:", msg)


# --------------------------------------------------
# Initialize cflib
# --------------------------------------------------

cflib.crtp.init_drivers()

print("Connecting...")

cf = Crazyflie(rw_cache="./cache")


# --------------------------------------------------
# Connect
# --------------------------------------------------

with SyncCrazyflie(URI, cf=cf) as scf:

    print("Connected!")

    # --------------------------------------------------
    # Enable High-Level Commander
    # --------------------------------------------------

    scf.cf.param.set_value(
        "commander.enHighLevel",
        "1"
    )

    time.sleep(1)

    # --------------------------------------------------
    # Create position logging configuration
    # --------------------------------------------------

    log_config = LogConfig(
        name="Position",
        period_in_ms=100
    )

    log_config.add_variable(
        "stateEstimate.x",
        "float"
    )

    log_config.add_variable(
        "stateEstimate.y",
        "float"
    )

    log_config.add_variable(
        "stateEstimate.z",
        "float"
    )

    log_config.data_received_cb.add_callback(
        log_position
    )

    log_config.error_cb.add_callback(
        log_error
    )

    # --------------------------------------------------
    # Start logging
    # --------------------------------------------------

    scf.cf.log.add_config(log_config)

    log_config.start()

    print("Position logging started.")

    # --------------------------------------------------
    # Take off
    # --------------------------------------------------

    print("Taking off...")

    scf.cf.high_level_commander.takeoff(
        1.0,
        2.0
    )

    time.sleep(3)

    # --------------------------------------------------
    # Hover
    # --------------------------------------------------

    print("Hovering...")

    time.sleep(5)

    # --------------------------------------------------
    # Land
    # --------------------------------------------------

    print("Landing...")

    scf.cf.high_level_commander.land(
        0.0,
        2.0
    )

    time.sleep(3)

    # --------------------------------------------------
    # Stop logging
    # --------------------------------------------------

    log_config.stop()

    print("Position logging stopped.")


print("Disconnected.")
