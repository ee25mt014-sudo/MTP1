import time
import numpy as np
import cflib.crtp

from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.log import LogConfig


# ============================================================
# PARAMETERS
# ============================================================

NUM_DRONES = 5

K_CONSENSUS = 0.2

URIS = [
    "udp://127.0.0.1:19850",
    "udp://127.0.0.1:19851",
    "udp://127.0.0.1:19852",
    "udp://127.0.0.1:19853",
    "udp://127.0.0.1:19854"
]


# ============================================================
# COMMUNICATION GRAPH
# ============================================================

A = np.array([
    [0, 1, 0, 0, 1],
    [1, 0, 1, 0, 0],
    [0, 1, 0, 1, 0],
    [0, 0, 1, 0, 1],
    [1, 0, 0, 1, 0]
], dtype=float)


# ============================================================
# VELOCITY STORAGE
# ============================================================

velocities = np.zeros(
    (NUM_DRONES, 3)
)


# ============================================================
# CALLBACK FACTORY
# ============================================================

def create_velocity_callback(drone_id):

    def log_velocity(timestamp, data, logconf):

        velocities[drone_id][0] = data["stateEstimate.vx"]
        velocities[drone_id][1] = data["stateEstimate.vy"]
        velocities[drone_id][2] = data["stateEstimate.vz"]

    return log_velocity


# ============================================================
# LOGGING ERROR
# ============================================================

def log_error(logconf, msg):

    print("Logging error:", msg)


# ============================================================
# CONSENSUS CALCULATION
# ============================================================

def calculate_consensus(i):

    u_consensus = np.zeros(3)

    for j in range(NUM_DRONES):

        if A[i, j] == 1:

            velocity_difference = (
                velocities[j]
                -
                velocities[i]
            )

            u_consensus += (
                A[i, j] *
                velocity_difference
            )

    u_consensus *= K_CONSENSUS

    return u_consensus


# ============================================================
# INITIALIZE CFLIB
# ============================================================

cflib.crtp.init_drivers()

print("Connecting to 5 Crazyflies...")


# ============================================================
# CONNECT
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
# CREATE VELOCITY LOGGING
# ============================================================

log_configs = []


for i, scf in enumerate(connections):

    log_config = LogConfig(
        name=f"Velocity{i + 1}",
        period_in_ms=100
    )

    log_config.add_variable(
        "stateEstimate.vx",
        "float"
    )

    log_config.add_variable(
        "stateEstimate.vy",
        "float"
    )

    log_config.add_variable(
        "stateEstimate.vz",
        "float"
    )

    log_config.data_received_cb.add_callback(
        create_velocity_callback(i)
    )

    log_config.error_cb.add_callback(
        log_error
    )

    scf.cf.log.add_config(log_config)

    log_config.start()

    log_configs.append(log_config)


print()
print("======================================")
print("Velocity logging started")
print("======================================")


# ============================================================
# WAIT FOR LOG DATA
# ============================================================

time.sleep(2)


# ============================================================
# CALCULATE REAL CONSENSUS
# ============================================================

try:

    for step in range(50):

        print()
        print("----------------------------------------")
        print(f"Step {step + 1}")
        print("----------------------------------------")

        # -----------------------------------------------
        # Print velocities
        # -----------------------------------------------

        for i in range(NUM_DRONES):

            print(
                f"Drone {i + 1}: "
                f"vx={velocities[i][0]:.3f}, "
                f"vy={velocities[i][1]:.3f}, "
                f"vz={velocities[i][2]:.3f}"
            )


        # -----------------------------------------------
        # Calculate consensus for each drone
        # -----------------------------------------------

        print()
        print("Consensus control:")

        for i in range(NUM_DRONES):

            u = calculate_consensus(i)

            print(
                f"Drone {i + 1}: "
                f"ux={u[0]:.3f}, "
                f"uy={u[1]:.3f}, "
                f"uz={u[2]:.3f}"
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
