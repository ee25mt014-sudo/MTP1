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

# ------------------------------------------------------------
# Goal controller
# ------------------------------------------------------------

K_GOAL = 0.5


# ------------------------------------------------------------
# Consensus controller
# ------------------------------------------------------------

K_CONSENSUS = 0.2


# ------------------------------------------------------------
# Collision avoidance
# ------------------------------------------------------------

K_AVOID = 0.50

SAFE_DISTANCE = 0.8

MAX_AVOID_VELOCITY = 0.30


# ------------------------------------------------------------
# Maximum total velocity
# ------------------------------------------------------------

MAX_VELOCITY = 0.5


# ------------------------------------------------------------
# Goal
# ------------------------------------------------------------

GOAL = np.array([
    0.0,
    0.0,
    1.0
])


# ------------------------------------------------------------
# Goal tolerance
# ------------------------------------------------------------

GOAL_TOLERANCE = 0.12


# ------------------------------------------------------------
# Control loop
# ------------------------------------------------------------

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
#
# This graph is ONLY used for consensus.
#
# Collision avoidance does NOT use this graph.
#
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

        positions[drone_id][0] = data[
            "stateEstimate.x"
        ]

        positions[drone_id][1] = data[
            "stateEstimate.y"
        ]

        positions[drone_id][2] = data[
            "stateEstimate.z"
        ]

        velocities[drone_id][0] = data[
            "stateEstimate.vx"
        ]

        velocities[drone_id][1] = data[
            "stateEstimate.vy"
        ]

        velocities[drone_id][2] = data[
            "stateEstimate.vz"
        ]

    return log_data


# ============================================================
# LOGGING ERROR
# ============================================================

def log_error(logconf, msg):

    print(
        "Logging error:",
        msg
    )


# ============================================================
# GOAL CONTROLLER
# ============================================================

def calculate_goal_control(i):

    # --------------------------------------------------------
    # Position error
    # --------------------------------------------------------

    error = (
        GOAL
        -
        positions[i]
    )

    # --------------------------------------------------------
    # Proportional control
    # --------------------------------------------------------

    u_goal = (
        K_GOAL
        *
        error
    )

    return u_goal


# ============================================================
# CONSENSUS CONTROLLER
# ============================================================

def calculate_consensus_control(i):

    u_consensus = np.zeros(3)

    # --------------------------------------------------------
    # Consensus only considers graph neighbors
    # --------------------------------------------------------

    for j in range(NUM_DRONES):

        if A[i, j] == 1:

            # ------------------------------------------------
            # Velocity difference
            # ------------------------------------------------

            velocity_difference = (
                velocities[j]
                -
                velocities[i]
            )

            # ------------------------------------------------
            # Add neighbor contribution
            # ------------------------------------------------

            u_consensus += (
                velocity_difference
            )

    # --------------------------------------------------------
    # Apply consensus gain
    # --------------------------------------------------------

    u_consensus *= K_CONSENSUS

    return u_consensus


# ============================================================
# COLLISION AVOIDANCE
# ============================================================

def calculate_avoidance_control(i):

    u_avoid = np.zeros(3)

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Check ALL drones.
    #
    # We do NOT use A[i, j] here.
    # --------------------------------------------------------

    for j in range(NUM_DRONES):

        # Do not compare drone with itself
        if i == j:
            continue


        # ----------------------------------------------------
        # Position difference
        #
        # Vector points from drone j toward drone i
        # ----------------------------------------------------

        difference = (
            positions[i]
            -
            positions[j]
        )


        # ----------------------------------------------------
        # Distance between drones
        # ----------------------------------------------------

        distance = np.linalg.norm(
            difference
        )


        # ----------------------------------------------------
        # Prevent division by zero
        # ----------------------------------------------------

        if distance < 0.001:

            continue


        # ----------------------------------------------------
        # Check safe distance
        # ----------------------------------------------------

        if distance < SAFE_DISTANCE:


            # ------------------------------------------------
            # Direction away from drone j
            # ------------------------------------------------

            direction = (
                difference
                /
                distance
            )


            # ------------------------------------------------
            # Normalized penetration
            #
            # d = SAFE_DISTANCE
            # penetration = 0
            #
            # d -> 0
            # penetration -> 1
            # ------------------------------------------------

            penetration = (
                SAFE_DISTANCE
                -
                distance
            ) / SAFE_DISTANCE


            # ------------------------------------------------
            # Repulsive velocity
            # ------------------------------------------------

            repulsion = (
                K_AVOID
                *
                penetration
                *
                direction
            )


            # ------------------------------------------------
            # Add contribution from this drone
            # ------------------------------------------------

            u_avoid += repulsion


    # ========================================================
    # LIMIT TOTAL AVOIDANCE VELOCITY
    # ========================================================

    magnitude = np.linalg.norm(
        u_avoid
    )


    if magnitude > MAX_AVOID_VELOCITY:

        u_avoid = (
            u_avoid
            /
            magnitude
        ) * MAX_AVOID_VELOCITY


    return u_avoid


# ============================================================
# LIMIT TOTAL VELOCITY
# ============================================================

def limit_velocity(velocity):

    magnitude = np.linalg.norm(
        velocity
    )


    if magnitude > MAX_VELOCITY:

        velocity = (
            velocity
            /
            magnitude
        ) * MAX_VELOCITY


    return velocity


# ============================================================
# TOTAL CONTROLLER
# ============================================================

def calculate_total_control(i):

    # --------------------------------------------------------
    # Goal
    # --------------------------------------------------------

    u_goal = (
        calculate_goal_control(i)
    )


    # --------------------------------------------------------
    # Consensus
    # --------------------------------------------------------

    u_consensus = (
        calculate_consensus_control(i)
    )


    # --------------------------------------------------------
    # Collision avoidance
    # --------------------------------------------------------

    u_avoid = (
        calculate_avoidance_control(i)
    )


    # --------------------------------------------------------
    # Total control
    # --------------------------------------------------------

    u_total = (
        u_goal
        +
        u_consensus
        +
        u_avoid
    )


    # --------------------------------------------------------
    # Limit final velocity
    # --------------------------------------------------------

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
# FIND CLOSEST PAIR
# ============================================================

def find_closest_pair():

    minimum_distance = float("inf")

    closest_i = -1
    closest_j = -1


    for i in range(NUM_DRONES):

        for j in range(i + 1, NUM_DRONES):

            distance = np.linalg.norm(
                positions[i]
                -
                positions[j]
            )


            if distance < minimum_distance:

                minimum_distance = distance

                closest_i = i

                closest_j = j


    return (
        minimum_distance,
        closest_i,
        closest_j
    )


# ============================================================
# INITIALIZE CFLIB
# ============================================================

cflib.crtp.init_drivers()


print()
print("================================================")
print(" STEP 12")
print(" ALL-DRONE COLLISION AVOIDANCE")
print("================================================")

print()
print(
    f"K_GOAL              = {K_GOAL}"
)

print(
    f"K_CONSENSUS         = {K_CONSENSUS}"
)

print(
    f"K_AVOID             = {K_AVOID}"
)

print(
    f"SAFE_DISTANCE       = {SAFE_DISTANCE} m"
)

print(
    f"MAX_AVOID_VELOCITY  = "
    f"{MAX_AVOID_VELOCITY} m/s"
)

print(
    f"MAX_VELOCITY        = "
    f"{MAX_VELOCITY} m/s"
)


# ============================================================
# CONNECT
# ============================================================

connections = []


for i in range(NUM_DRONES):

    print()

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
# STATE LOGGING
# ============================================================

log_configs = []


for i, scf in enumerate(connections):

    log_config = LogConfig(
        name=f"State{i + 1}",
        period_in_ms=100
    )


    # --------------------------------------------------------
    # Position
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Velocity
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Callbacks
    # --------------------------------------------------------

    log_config.data_received_cb.add_callback(
        create_log_callback(i)
    )


    log_config.error_cb.add_callback(
        log_error
    )


    # --------------------------------------------------------
    # Add configuration
    # --------------------------------------------------------

    scf.cf.log.add_config(
        log_config
    )


    # --------------------------------------------------------
    # Start logging
    # --------------------------------------------------------

    log_config.start()


    log_configs.append(
        log_config
    )


# ============================================================
# WAIT FOR STATE ESTIMATE
# ============================================================

print()
print(
    "Waiting for state estimates..."
)

time.sleep(2)


# ============================================================
# INITIAL POSITIONS
# ============================================================

print()
print(
    "Initial positions:"
)


for i in range(NUM_DRONES):

    print(
        f"Drone {i + 1}: "
        f"x={positions[i][0]:.3f}, "
        f"y={positions[i][1]:.3f}, "
        f"z={positions[i][2]:.3f}"
    )


# ============================================================
# TAKEOFF
# ============================================================

print()
print(
    "Taking off..."
)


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

    for step in range(200):

        print()
        print(
            "================================================"
        )

        print(
            f"CONTROL STEP {step + 1}"
        )

        print(
            "================================================"
        )


        # ----------------------------------------------------
        # Store commands
        # ----------------------------------------------------

        commands = []


        # ====================================================
        # CALCULATE CONTROL FOR EACH DRONE
        # ====================================================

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
            # Goal distance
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
            # Minimum distance from this drone
            # ------------------------------------------------

            minimum_distance = float(
                "inf"
            )


            closest_drone = -1


            for j in range(NUM_DRONES):

                if i == j:
                    continue


                distance = np.linalg.norm(
                    positions[i]
                    -
                    positions[j]
                )


                if distance < minimum_distance:

                    minimum_distance = distance

                    closest_drone = j


            # ------------------------------------------------
            # Print information
            # ------------------------------------------------

            print()

            print(
                f"Drone {i + 1}"
            )


            print(
                f"  Position: "
                f"[{positions[i][0]:.3f}, "
                f"{positions[i][1]:.3f}, "
                f"{positions[i][2]:.3f}]"
            )


            print(
                f"  Velocity: "
                f"[{velocities[i][0]:.3f}, "
                f"{velocities[i][1]:.3f}, "
                f"{velocities[i][2]:.3f}]"
            )


            print(
                f"  Goal: "
                f"[{u_goal[0]:.3f}, "
                f"{u_goal[1]:.3f}, "
                f"{u_goal[2]:.3f}]"
            )


            print(
                f"  Consensus: "
                f"[{u_consensus[0]:.3f}, "
                f"{u_consensus[1]:.3f}, "
                f"{u_consensus[2]:.3f}]"
            )


            print(
                f"  Avoidance: "
                f"[{u_avoid[0]:.3f}, "
                f"{u_avoid[1]:.3f}, "
                f"{u_avoid[2]:.3f}]"
            )


            print(
                f"  TOTAL COMMAND: "
                f"[{u_total[0]:.3f}, "
                f"{u_total[1]:.3f}, "
                f"{u_total[2]:.3f}]"
            )


            print(
                f"  Goal distance: "
                f"{goal_distance:.3f} m"
            )


            if closest_drone >= 0:

                print(
                    f"  Closest drone: "
                    f"Drone {closest_drone + 1}"
                )

                print(
                    f"  Closest distance: "
                    f"{minimum_distance:.3f} m"
                )


        # ====================================================
        # FIND GLOBAL CLOSEST PAIR
        # ====================================================

        (
            closest_distance,
            closest_i,
            closest_j
        ) = find_closest_pair()


        print()
        print(
            "------------------------------------------------"
        )

        print(
            f"CLOSEST PAIR: "
            f"Drone {closest_i + 1} "
            f"<-> "
            f"Drone {closest_j + 1}"
        )

        print(
            f"CLOSEST DISTANCE: "
            f"{closest_distance:.3f} m"
        )


        if closest_distance < SAFE_DISTANCE:

            print(
                "WARNING: "
                "Inside avoidance distance!"
            )

        else:

            print(
                "Status: "
                "Safe separation."
            )


        # ====================================================
        # SEND VELOCITY COMMANDS
        # ====================================================

        for i, scf in enumerate(connections):

            command = commands[i]


            vx = float(
                command[0]
            )

            vy = float(
                command[1]
            )

            vz = float(
                command[2]
            )


            scf.cf.commander.send_velocity_world_setpoint(
                vx,
                vy,
                vz,
                0.0
            )


        # ====================================================
        # CHECK WHETHER ALL DRONES REACHED GOAL
        # ====================================================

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
                "================================================"
            )

            print(
                "ALL DRONES REACHED THE GOAL"
            )

            print(
                "================================================"
            )


            # Stop
            for scf in connections:

                scf.cf.commander.send_velocity_world_setpoint(
                    0.0,
                    0.0,
                    0.0,
                    0.0
                )


            time.sleep(2)

            break


        # ====================================================
        # CONTROL PERIOD
        # ====================================================

        time.sleep(
            CONTROL_PERIOD
        )


finally:

    # ========================================================
    # STOP VELOCITY COMMAND
    # ========================================================

    print()
    print(
        "Stopping velocity commands..."
    )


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

    print(
        "Landing..."
    )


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
print(
    "================================================"
)

print(
    "Experiment finished."
)

print(
    "================================================"
)
