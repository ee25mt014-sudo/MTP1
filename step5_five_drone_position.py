import time
import cflib.crtp

from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.log import LogConfig


# ============================================================
# FIVE CRAZYFLIE URIs
# ============================================================

URIS = [
    "udp://127.0.0.1:19850",
    "udp://127.0.0.1:19851",
    "udp://127.0.0.1:19852",
    "udp://127.0.0.1:19853",
    "udp://127.0.0.1:19854"
]

NUM_DRONES = 5


# ============================================================
# POSITION STORAGE
# ============================================================

positions = [
    {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0
    }
    for _ in range(NUM_DRONES)
]


# ============================================================
# CALLBACK FACTORY
# ============================================================

def create_position_callback(drone_id):

    def log_position(timestamp, data, logconf):

        positions[drone_id]["x"] = data["stateEstimate.x"]
        positions[drone_id]["y"] = data["stateEstimate.y"]
        positions[drone_id]["z"] = data["stateEstimate.z"]

    return log_position


# ============================================================
# LOGGING ERROR CALLBACK
# ============================================================

def log_error(logconf, msg):

    print("Logging error:", msg)


# ============================================================
# INITIALIZE CFLIB
# ============================================================

cflib.crtp.init_drivers()

print("Connecting to 5 Crazyflies...")


# ============================================================
# CONNECTIONS
# ============================================================

connections = []


for i in range(NUM_DRONES):

    print(
        f"Connecting Drone {i + 1}..."
    )

    cf = Crazyflie(
        rw_cache="./cache"
    )

    scf = SyncCrazyflie(
        URIS[i],
        cf=cf
    )

    scf.open_link()

    connections.append(scf)

    print(
        f"Drone {i + 1} connected."
    )


# ============================================================
# CREATE LOGGING FOR EACH DRONE
# ============================================================

log_configs = []


for i, scf in enumerate(connections):

    log_config = LogConfig(
        name=f"Position{i + 1}",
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
        create_position_callback(i)
    )

    log_config.error_cb.add_callback(
        log_error
    )

    scf.cf.log.add_config(log_config)

    log_config.start()

    log_configs.append(log_config)


print()
print("======================================")
print("Position logging started for 5 drones")
print("======================================")


# ============================================================
# PRINT POSITIONS
# ============================================================

try:

    for step in range(100):

        print()
        print(
            f"Step {step + 1}"
        )

        for i in range(NUM_DRONES):

            x = positions[i]["x"]
            y = positions[i]["y"]
            z = positions[i]["z"]

            print(
                f"Drone {i + 1}: "
                f"x={x:.3f} m, "
                f"y={y:.3f} m, "
                f"z={z:.3f} m"
            )

        time.sleep(0.1)


finally:

    # ========================================================
    # STOP LOGGING
    # ========================================================

    for log_config in log_configs:

        log_config.stop()


    # ========================================================
    # DISCONNECT
    # ========================================================

    for i, scf in enumerate(connections):

        print(
            f"Disconnecting Drone {i + 1}..."
        )

        scf.close_link()


print()
print("All drones disconnected.")
