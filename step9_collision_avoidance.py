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
K_AVOID = 0.15

SAFE_DISTANCE = 0.8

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
# STATE
# ============================================================

positions = np.zeros(
    (NUM_DRONES, 3)
)

velocities = np.zeros(
    (NUM_DRONES, 3)
)


# ============================================================
# CALLBACK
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


def log_error(logconf, msg):

    print("Logging error:", msg)


# ============================================================
# GOAL CONTROL
# ============================================================

def calculate_goal_control(i):

    error = GOAL - positions[i]

    return K_GOAL * error


# ============================================================
# CONSENSUS CONTROL
# ============================================================

def calculate_consensus_control(i):

    u_consensus = np.zeros(3)

    for j in range(NUM_DRONES):

        if A[i, j] == 1:

            difference = (
                velocities[j]
                -
                velocities[i]
            )

            u_consensus += difference

    return K_CONSENSUS * u_consensus


# ============================================================
# COLLISION AVOIDANCE
# ============================================================

def calculate_avoidance_control(i):

    u_avoid = np.zeros(3)

    for j in range(NUM_DRONES):

        # Do not compare drone with itself
        if i == j:
            continue

        # Only consider graph neighbors
        if A[i, j] == 0:
            continue

        difference = (
            positions[i]
            -
            positions[j]
        )

        distance = np.linalg.norm(
            difference
        )

        # Avoid division by zero
        if distance < 1e-6:
            continue

        # Activate only inside safe distance
        if distance < SAFE_DISTANCE:

            direction = (
                difference /
                distance
            )

            strength = K_AVOID * (
                (1.0 / distance)
                -
                (1.0 / SAFE_DISTANCE)
            )

            repulsion = (
                strength *
                direction
            )

            u_avoid += repulsion

    return u_avoid


# ============================================================
# TOTAL CONTROLLER
# ============================================================

def calculate_total_control(i):

    u_goal = calculate_goal_control(i)

    u_consensus = calculate_consensus_control(i)

    u_avoid = calculate_avoidance_control(i)

    u_total = (
        u_goal
        +
        u_consensus
        +
        u_avoid
    )

    return (
        u_goal,
        u_consensus,
        u_avoid,
        u_total
    )


# ============================================================
# INITIALIZE
# ============================================================

cflib.crtp.init_drivers()

print("Connecting to 5 Crazyflies...")


connections = []


# ============================================================
# CONNECT
# ============================================================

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

    scf.cf.param.set_value(
        "commander.enHighLevel",
        "1"
    )

    connections.append(scf)

    print(
        f"Drone {i + 1} connected."
    )


# ============================================================
# LOGGING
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

    scf.cf.log.add_config(
        log_config
    )

    log_config.start()

    log_configs.append(
        log_config
    )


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
# CONTROL LOOP
# ============================================================

try:

    for step in range(40):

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


        # ----------------------------------------------------
        # Calculate control for every drone
        # ----------------------------------------------------

        controls = []


        for i in range(NUM_DRONES):

            (
                u_goal,
                u_consensus,
                u_avoid,
                u_total
            ) = calculate_total_control(i)

            controls.append(
                u_total
            )


            # ------------------------------------------------
            # Find minimum neighbor distance
            # ------------------------------------------------

            min_distance = float("inf")

            for j in range(NUM_DRONES):

                if i == j:
                    continue

                if A[i, j] == 0:
                    continue

                distance = np.linalg.norm(
                    positions[i]
                    -
                    positions[j]
                )

                min_distance = min(
                    min_distance,
                    distance
                )


            print(
                f"\nDrone {i + 1}"
            )

            print(
                f"Position = "
                f"[{positions[i][0]:.2f}, "
                f"{positions[i][1]:.2f}, "
                f"{positions[i][2]:.2f}]"
            )

            print(
                f"Goal = "
                f"[{u_goal[0]:.3f}, "
                f"{u_goal[1]:.3f}, "
                f"{u_goal[2]:.3f}]"
            )

            print(
                f"Consensus = "
                f"[{u_consensus[0]:.3f}, "
                f"{u_consensus[1]:.3f}, "
                f"{u_consensus[2]:.3f}]"
            )

            print(
                f"Avoidance = "
                f"[{u_avoid[0]:.3f}, "
                f"{u_avoid[1]:.3f}, "
                f"{u_avoid[2]:.3f}]"
            )

            print(
                f"Total = "
                f"[{u_total[0]:.3f}, "
                f"{u_total[1]:.3f}, "
                f"{u_total[2]:.3f}]"
            )

            print(
                f"Minimum neighbor distance = "
                f"{min_distance:.3f} m"
            )


        # ----------------------------------------------------
        # Move toward the goal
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
        # Check goal
        # ----------------------------------------------------

        distances_to_goal = []

        for i in range(NUM_DRONES):

            error = (
                GOAL
                -
                positions[i]
            )

            distance = np.linalg.norm(
                error
            )

            distances_to_goal.append(
                distance
            )


        print()
        print(
            "Goal distances:",
            [
                round(d, 3)
                for d in distances_to_goal
            ]
        )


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
