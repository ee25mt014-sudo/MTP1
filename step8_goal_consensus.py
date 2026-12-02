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

K_GOAL = 0.5
K_CONSENSUS = 0.2

GOAL = np.array([
    0.0,
    0.0,
    1.0
])

GOAL_TOLERANCE = 0.10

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
# STATE STORAGE
# ============================================================

positions = np.zeros(
    (NUM_DRONES, 3)
)

velocities = np.zeros(
    (NUM_DRONES, 3)
)


# ============================================================
# LOG CALLBACK FACTORY
# ============================================================

def create_log_callback(drone_id):

    def log_data(timestamp, data, logconf):

        positions[drone_id][0] = data["stateEstimate.x"]
        positions[drone_id][1] = data["stateEstimate.y"]
        positions[drone_id][2] = data["stateEstimate.z"]

        velocities[drone_id][0] = data["stateEstimate.vx"]
        velocities[drone_id][1] = data["stateEstimate.vy"]
        velocities[drone_id][2] = data["stateEstimate.vz"]

    return log_data


# ============================================================
# LOG ERROR
# ============================================================

def log_error(logconf, msg):

    print("Logging error:", msg)


# ============================================================
# GOAL CONTROLLER
# ============================================================

def calculate_goal_control(i):

    error = GOAL - positions[i]

    u_goal = K_GOAL * error

    return u_goal


# ============================================================
# CONSENSUS CONTROLLER
# ============================================================

def calculate_consensus_control(i):

    u_consensus = np.zeros(3)

    for j in range(NUM_DRONES):

        if A[i, j] == 1:

            velocity_difference = (
                velocities[j]
                -
                velocities[i]
            )

            u_consensus += velocity_difference

    u_consensus *= K_CONSENSUS

    return u_consensus


# ============================================================
# TOTAL CONTROL
# ============================================================

def calculate_total_control(i):

    u_goal = calculate_goal_control(i)

    u_consensus = calculate_consensus_control(i)

    u_total = (
        u_goal +
        u_consensus
    )

    return (
        u_goal,
        u_consensus,
        u_total
    )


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

    # Enable high-level commander
    scf.cf.param.set_value(
        "commander.enHighLevel",
        "1"
    )

    print(
        f"Drone {i + 1} connected."
    )


# ============================================================
# POSITION + VELOCITY LOGGING
# ============================================================

log_configs = []


for i, scf in enumerate(connections):

    log_config = LogConfig(
        name=f"State{i + 1}",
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
        create_log_callback(i)
    )

    log_config.error_cb.add_callback(
        log_error
    )

    scf.cf.log.add_config(log_config)

    log_config.start()

    log_configs.append(log_config)


# Give logging time to initialize
time.sleep(2)


# ============================================================
# TAKEOFF
# ============================================================

print()
print("Taking off...")

for scf in connections:

    scf.cf.high_level_commander.takeoff(
        1.0,
        2.0
    )

time.sleep(3)


# ============================================================
# SEND ALL DRONES TOWARD ORIGIN
# ============================================================

print()
print("Starting goal + consensus calculation...")


try:

    for step in range(30):

        print()
        print(
            "========================================"
        )
        print(
            f"STEP {step + 1}"
        )
        print(
            "========================================"
        )


        for i in range(NUM_DRONES):

            (
                u_goal,
                u_consensus,
                u_total
            ) = calculate_total_control(i)


            print(
                f"\nDrone {i + 1}"
            )

            print(
                f"Position = "
                f"[{positions[i][0]:.3f}, "
                f"{positions[i][1]:.3f}, "
                f"{positions[i][2]:.3f}]"
            )

            print(
                f"Velocity = "
                f"[{velocities[i][0]:.3f}, "
                f"{velocities[i][1]:.3f}, "
                f"{velocities[i][2]:.3f}]"
            )

            print(
                f"Goal control = "
                f"[{u_goal[0]:.3f}, "
                f"{u_goal[1]:.3f}, "
                f"{u_goal[2]:.3f}]"
            )

            print(
                f"Consensus control = "
                f"[{u_consensus[0]:.3f}, "
                f"{u_consensus[1]:.3f}, "
                f"{u_consensus[2]:.3f}]"
            )

            print(
                f"Total control = "
                f"[{u_total[0]:.3f}, "
                f"{u_total[1]:.3f}, "
                f"{u_total[2]:.3f}]"
            )


        # ----------------------------------------------------
        # Send the common target command
        # ----------------------------------------------------

        for scf in connections:

            scf.cf.high_level_commander.go_to(
                GOAL[0],
                GOAL[1],
                GOAL[2],
                0.0,
                2.0
            )

        time.sleep(0.5)


        # ----------------------------------------------------
        # Check whether all drones reached goal
        # ----------------------------------------------------

        distances = []

        for i in range(NUM_DRONES):

            error = GOAL - positions[i]

            distance = np.linalg.norm(error)

            distances.append(distance)


        print()

        print(
            "Distances to goal:",
            [
                round(d, 3)
                for d in distances
            ]
        )

        if all(
            d < GOAL_TOLERANCE
            for d in distances
        ):

            print()
            print("All drones reached the goal.")

            break


finally:

    # ========================================================
    # LAND
    # ========================================================

    print()
    print("Landing...")

    for scf in connections:

        scf.cf.high_level_commander.land(
            0.0,
            2.0
        )

    time.sleep(3)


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
print("Experiment finished.")
