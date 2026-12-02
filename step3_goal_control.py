import time
import cflib.crtp

from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.log import LogConfig


URI = "udp://127.0.0.1:19850"

# --------------------------------------------------
# Controller parameters
# --------------------------------------------------

K_GOAL = 0.5

GOAL_X = 1.0
GOAL_Y = 0.0
GOAL_Z = 1.0

POSITION_TOLERANCE = 0.08

position = {
    "x": 0.0,
    "y": 0.0,
    "z": 0.0
}


# --------------------------------------------------
# Position callback
# --------------------------------------------------

def log_position(timestamp, data, logconf):

    position["x"] = data["stateEstimate.x"]
    position["y"] = data["stateEstimate.y"]
    position["z"] = data["stateEstimate.z"]


def log_error(logconf, msg):

    print("Logging error:", msg)


# --------------------------------------------------
# Initialize cflib
# --------------------------------------------------

cflib.crtp.init_drivers()

print("Connecting...")

cf = Crazyflie(rw_cache="./cache")


with SyncCrazyflie(URI, cf=cf) as scf:

    print("Connected!")

    # Enable High-Level Commander
    scf.cf.param.set_value(
        "commander.enHighLevel",
        "1"
    )

    time.sleep(1)

    # --------------------------------------------------
    # Position logging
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

    scf.cf.log.add_config(log_config)

    log_config.start()

    time.sleep(1)

    # --------------------------------------------------
    # Takeoff
    # --------------------------------------------------

    print("Taking off...")

    scf.cf.high_level_commander.takeoff(
        GOAL_Z,
        2.0
    )

    time.sleep(3)

    # --------------------------------------------------
    # Goal position
    # --------------------------------------------------

    print("Moving toward goal...")

    goal_reached = False

    while not goal_reached:

        # Current position
        x = position["x"]
        y = position["y"]
        z = position["z"]

        # Position vector
        current_position = [
            x,
            y,
            z
        ]

        # Goal vector
        goal_position = [
            GOAL_X,
            GOAL_Y,
            GOAL_Z
        ]

        # --------------------------------------------------
        # Calculate position error
        # --------------------------------------------------

        error_x = GOAL_X - x
        error_y = GOAL_Y - y
        error_z = GOAL_Z - z

        # --------------------------------------------------
        # Calculate distance to goal
        # --------------------------------------------------

        distance = (
            error_x**2 +
            error_y**2 +
            error_z**2
        ) ** 0.5

        print(
            f"Position: "
            f"x={x:.2f}, "
            f"y={y:.2f}, "
            f"z={z:.2f} | "
            f"Distance={distance:.2f}"
        )

        # --------------------------------------------------
        # Check goal
        # --------------------------------------------------

        if distance < POSITION_TOLERANCE:

            goal_reached = True

            print("Goal reached!")

            break

        # --------------------------------------------------
        # Calculate proportional control
        # --------------------------------------------------

        vx = K_GOAL * error_x
        vy = K_GOAL * error_y
        vz = K_GOAL * error_z

        print(
            f"Controller: "
            f"vx={vx:.2f}, "
            f"vy={vy:.2f}, "
            f"vz={vz:.2f}"
        )

        # --------------------------------------------------
        # Move toward target
        # --------------------------------------------------

        scf.cf.high_level_commander.go_to(
            GOAL_X,
            GOAL_Y,
            GOAL_Z,
            0.0,
            1.0
        )

        time.sleep(1)

    # --------------------------------------------------
    # Hover
    # --------------------------------------------------

    print("Hovering at goal...")

    time.sleep(3)

    # --------------------------------------------------
    # Land
    # --------------------------------------------------

    print("Landing...")

    scf.cf.high_level_commander.land(
        0.0,
        2.0
    )

    time.sleep(3)

    log_config.stop()

    print("Finished.")


print("Disconnected.")
