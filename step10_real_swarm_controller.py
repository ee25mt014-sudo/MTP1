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

# Goal controller gain
K_GOAL = 0.5

# Consensus gain
K_CONSENSUS = 0.2

# Collision avoidance gain
K_AVOID = 0.35

# Minimum desired separation
SAFE_DISTANCE = 0.8

# Maximum commanded velocity
MAX_VELOCITY = 0.5

# Target position
GOAL = np.array([
    0.0,
    0.0,
    1.0
])

# Goal tolerance
GOAL_TOLERANCE = 0.12

# Control-loop period
CONTROL_PERIOD = 0.1


# ============================================================
# CRAZYFLIE URIs
# ============================================================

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
# LOG CALLBACK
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
# GOAL CONTROL
# ============================================================

def calculate_goal_control(i):

    # Position error
    error = GOAL - positions[i]

    # Proportional controller
    u_goal = K_GOAL * error

    return u_goal


# ============================================================
# CONSENSUS CONTROL
# ============================================================

def calculate_consensus_control(i):

    u_consensus = np.zeros(3)

    for j in range(NUM_DRONES):

        # Check whether j is a neighbor of i
        if A[i, j] == 1:

            # Difference between neighbor velocity
            # and current drone velocity
            velocity_difference = (
                velocities[j]
                -
                velocities[i]
            )

            u_consensus += velocity_difference

    u_consensus *= K_CONSENSUS

    return u_consensus


# ============================================================
# COLLISION AVOIDANCE
# ============================================================

def calculate_avoidance_control(i):

    u_avoid = np.zeros(3)

    for j in range(NUM_DRONES):

        # Never compare drone with itself
        if i == j:
            continue

        # Only use communication neighbors
        if A[i, j] == 0:
            continue

        # Vector from drone j to drone i
        difference = (
            positions[i]
            -
            positions[j]
        )

        # Distance between drones
        distance = np.linalg.norm(
            difference
        )

        # Prevent division by zero
        if distance < 0.001:
            continue

        # Collision avoidance becomes active
        # only inside safe distance
        if distance < SAFE_DISTANCE:

            # Direction away from drone j
            direction = (
                difference /
                distance
            )

            # Repulsive magnitude
            strength = K_AVOID * (
                (1.0 / distance)
                -
                (1.0 / SAFE_DISTANCE)
            )

            # Repulsive velocity
            repulsion = (
                strength *
                direction
            )

            u_avoid += repulsion

    return u_avoid


# ============================================================
# LIMIT VELOCITY
# ============================================================

def limit_velocity(velocity):

    magnitude = np.linalg.norm(
        velocity
    )

    if magnitude > MAX_VELOCITY:

        velocity = (
            velocity /
            magnitude
        ) * MAX_VELOCITY

    return velocity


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

    # Limit final velocity
    u_total = limit_velocity(
        u_total
    )

    return (
        u_goal,
        u_consensus,
        u_avoid,
        u_total
    )


# ============================================================
# INITIALIZE CFLIB
# ============================================================

cflib.crtp.init_drivers()

print()
print("========================================")
print("5-DRONE REAL SWARM CONTROLLER")
print("========================================")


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

    connections.append(
        scf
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

    scf.cf.log.add_config(
        log_config
    )

    log_config.start()

    log_configs.append(
        log_config
    )


# ============================================================
# WAIT FOR STATE ESTIMATE
# ============================================================

print()
print("Waiting for state estimates...")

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
# MAIN CONTROL LOOP
# ============================================================

try:

    for step in range(150):

        print()
        print(
            "========================================"
        )

        print(
            f"CONTROL STEP {step + 1}"
        )

        print(
            "========================================"
        )


        # ----------------------------------------------------
        # Calculate control for all drones
        # ----------------------------------------------------

        commands = []


        for i in range(NUM_DRONES):

            (
                u_goal,
                u_consensus,
                u_avoid,
                u_total
            ) = calculate_total_control(i)

            commands.append(
                u_total
            )


            # ------------------------------------------------
            # Calculate distance to goal
            # ------------------------------------------------

            goal_error = (
                GOAL
                -
                positions[i]
            )

            goal_distance = np.linalg.norm(
                goal_error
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
                f"Drone {i + 1}: "
                f"pos="
                f"[{positions[i][0]:.2f}, "
                f"{positions[i][1]:.2f}, "
                f"{positions[i][2]:.2f}]"
            )

            print(
                f"  goal     = "
                f"[{u_goal[0]:.3f}, "
                f"{u_goal[1]:.3f}, "
                f"{u_goal[2]:.3f}]"
            )

            print(
                f"  consensus= "
                f"[{u_consensus[0]:.3f}, "
                f"{u_consensus[1]:.3f}, "
                f"{u_consensus[2]:.3f}]"
            )

            print(
                f"  avoid    = "
                f"[{u_avoid[0]:.3f}, "
                f"{u_avoid[1]:.3f}, "
                f"{u_avoid[2]:.3f}]"
            )

            print(
                f"  COMMAND  = "
                f"[{u_total[0]:.3f}, "
                f"{u_total[1]:.3f}, "
                f"{u_total[2]:.3f}]"
            )

            print(
                f"  goal distance = "
                f"{goal_distance:.3f} m"
            )

            print(
                f"  min neighbor distance = "
                f"{min_distance:.3f} m"
            )


        # ----------------------------------------------------
        # SEND ACTUAL VELOCITY COMMAND
        # ----------------------------------------------------

        for i, scf in enumerate(connections):

            command = commands[i]

            vx = float(command[0])
            vy = float(command[1])
            vz = float(command[2])

            scf.cf.commander.send_velocity_world_setpoint(
                vx,
                vy,
                vz,
                0.0
            )


        # ----------------------------------------------------
        # Check whether all drones reached goal
        # ----------------------------------------------------

        all_at_goal = True

        for i in range(NUM_DRONES):

            distance = np.linalg.norm(
                GOAL
                -
                positions[i]
            )

            if distance > GOAL_TOLERANCE:

                all_at_goal = False

                break


        if all_at_goal:

            print()
            print(
                "All drones reached the goal."
            )

            # Stop horizontal/vertical movement
            for scf in connections:

                scf.cf.commander.send_velocity_world_setpoint(
                    0.0,
                    0.0,
                    0.0,
                    0.0
                )

            time.sleep(2)

            break


        time.sleep(
            CONTROL_PERIOD
        )


finally:

    # ========================================================
    # STOP MOTION
    # ========================================================

    print()
    print("Stopping velocity commands...")

    for scf in connections:

        scf.cf.commander.send_velocity_world_setpoint(
            0.0,
            0.0,
            0.0,
            0.0
        )


    time.sleep(1)


    # ========================================================
    # LAND
    # ========================================================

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
print("========================================")
print("Experiment finished.")
print("========================================")
