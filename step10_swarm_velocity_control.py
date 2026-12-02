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

MAX_VELOCITY = 0.5

GOAL = np.array([
    0.0,
    0.0,
    1.0
])

GOAL_TOLERANCE = 0.15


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

positions = np.zeros((NUM_DRONES, 3))
velocities = np.zeros((NUM_DRONES, 3))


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
# GOAL CONTROLLER
# ============================================================

def calculate_goal_control(i):

    error = GOAL - positions[i]

    return K_GOAL * error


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

    return K_CONSENSUS * u_consensus


# ============================================================
# COLLISION AVOIDANCE
# ============================================================

def calculate_avoidance_control(i):

    u_avoid = np.zeros(3)

    for j in range(NUM_DRONES):

        if i == j:
            continue

        if A[i, j] == 0:
            continue

        difference = (
            positions[i]
            -
            positions[j]
        )

        distance = np.linalg.norm(difference)

        if distance < 1e-6:
            continue

        if distance < SAFE_DISTANCE:

            direction = (
                difference / distance
            )

            strength = K_AVOID * (
                (1.0 / distance)
                -
                (1.0 / SAFE_DISTANCE)
            )

            u_avoid += (
                strength * direction
            )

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
# LIMIT VELOCITY
# ============================================================

def limit_velocity(vector, maximum):

    magnitude = np.linalg.norm(vector)

    if magnitude > maximum:

        return (
            vector / magnitude
        ) * maximum

    return vector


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


# ============================================================
# WAIT FOR STATE ESTIMATE
# ============================================================

print("Waiting for state estimates...")

time.sleep(2)


# ============================================================
# TAKEOFF
# ============================================================

print("Taking off...")

for scf in connections:

    scf.cf.high_level_commander.takeoff(
        1.0,
        2.0
    )

time.sleep(3)


# ============================================================
# SWARM CONTROL LOOP
# ============================================================

print()
print("========================================")
print("STARTING SWARM CONTROLLER")
print("========================================")


try:

    dt = 0.1

    for step in range(300):

        controls = []

        # ----------------------------------------------------
        # Calculate control for each drone
        # ----------------------------------------------------

        for i in range(NUM_DRONES):

            (
                u_goal,
                u_consensus,
                u_avoid,
                u_total
            ) = calculate_total_control(i)

            # Limit total commanded velocity
            u_total = limit_velocity(
                u_total,
                MAX_VELOCITY
            )

            controls.append(
                u_total
            )

            print(
                f"D{i + 1} "
                f"P=["
                f"{positions[i][0]:.2f},"
                f"{positions[i][1]:.2f},"
                f"{positions[i][2]:.2f}"
                f"] "
                f"U=["
                f"{u_total[0]:.2f},"
                f"{u_total[1]:.2f},"
                f"{u_total[2]:.2f}"
                f"]"
            )


        # ----------------------------------------------------
        # Send velocity commands
        # ----------------------------------------------------

        for i, scf in enumerate(connections):

            velocity = controls[i]

            scf.cf.commander.send_velocity_world_setpoint(
                velocity[0],
                velocity[1],
                velocity[2],
                0.0
            )


        # ----------------------------------------------------
        # Check goal distance
        # ----------------------------------------------------

        goal_distances = []

        for i in range(NUM_DRONES):

            error = (
                GOAL
                -
                positions[i]
            )

            distance = np.linalg.norm(
                error
            )

            goal_distances.append(
                distance
            )


        print(
            "Goal distances:",
            [
                round(d, 2)
                for d in goal_distances
            ]
        )

        # ----------------------------------------------------
        # Stop if all drones are near target
        # ----------------------------------------------------

        if all(
            d < GOAL_TOLERANCE
            for d in goal_distances
        ):

            print()
            print("All drones reached the goal.")

            break


        time.sleep(dt)


finally:

    # ========================================================
    # STOP MOTION
    # ========================================================

    print()
    print("Stopping swarm...")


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
print("Experiment finished.")
