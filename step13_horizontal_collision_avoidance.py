
import time
import numpy as np
import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.log import LogConfig

NUM_DRONES = 5

K_GOAL = 0.5
K_CONSENSUS = 0.2
K_AVOID = 0.50

SAFE_DISTANCE = 0.8
MAX_AVOID_VELOCITY = 0.30
MAX_VELOCITY = 0.5

GOAL_Z = 1.0
GOAL = np.array([0.0, 0.0, GOAL_Z])

GOAL_TOLERANCE = 0.12
ALTITUDE_TOLERANCE = 0.08
CONTROL_PERIOD = 0.1

URIS = [
    "udp://127.0.0.1:19850",
    "udp://127.0.0.1:19851",
    "udp://127.0.0.1:19852",
    "udp://127.0.0.1:19853",
    "udp://127.0.0.1:19854"
]

# Communication graph: used only for consensus
A = np.array([
    [0, 1, 0, 0, 1],
    [1, 0, 1, 0, 0],
    [0, 1, 0, 1, 0],
    [0, 0, 1, 0, 1],
    [1, 0, 0, 1, 0]
], dtype=float)

positions = np.zeros((NUM_DRONES, 3))
velocities = np.zeros((NUM_DRONES, 3))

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

def calculate_goal_control(i):
    error = GOAL - positions[i]
    return K_GOAL * error

def calculate_consensus_control(i):
    u_consensus = np.zeros(3)

    for j in range(NUM_DRONES):
        if A[i, j] == 1:
            velocity_difference = velocities[j] - velocities[i]
            u_consensus += velocity_difference

    return K_CONSENSUS * u_consensus

def calculate_avoidance_control(i):
    u_avoid = np.zeros(3)

    for j in range(NUM_DRONES):
        if i == j:
            continue

        dx = positions[i][0] - positions[j][0]
        dy = positions[i][1] - positions[j][1]

        distance = np.sqrt(dx**2 + dy**2)

        if distance < 0.001:
            continue

        if distance < SAFE_DISTANCE:
            direction_x = dx / distance
            direction_y = dy / distance

            penetration = (SAFE_DISTANCE - distance) / SAFE_DISTANCE

            u_avoid[0] += K_AVOID * penetration * direction_x
            u_avoid[1] += K_AVOID * penetration * direction_y

    magnitude = np.sqrt(
        u_avoid[0]**2 +
        u_avoid[1]**2
    )

    if magnitude > MAX_AVOID_VELOCITY:
        scale = MAX_AVOID_VELOCITY / magnitude
        u_avoid[0] *= scale
        u_avoid[1] *= scale

    u_avoid[2] = 0.0

    return u_avoid

def limit_velocity(velocity):
    magnitude = np.linalg.norm(velocity)

    if magnitude > MAX_VELOCITY:
        velocity = (velocity / magnitude) * MAX_VELOCITY

    return velocity

def calculate_total_control(i):
    u_goal = calculate_goal_control(i)
    u_consensus = calculate_consensus_control(i)
    u_avoid = calculate_avoidance_control(i)

    u_total = u_goal + u_consensus + u_avoid
    u_total = limit_velocity(u_total)

    return u_goal, u_consensus, u_avoid, u_total

def find_closest_pair():
    minimum_distance = float("inf")
    closest_i = -1
    closest_j = -1

    for i in range(NUM_DRONES):
        for j in range(i + 1, NUM_DRONES):
            dx = positions[i][0] - positions[j][0]
            dy = positions[i][1] - positions[j][1]

            distance = np.sqrt(dx**2 + dy**2)

            if distance < minimum_distance:
                minimum_distance = distance
                closest_i = i
                closest_j = j

    return minimum_distance, closest_i, closest_j

cflib.crtp.init_drivers()

print("Starting 5-drone swarm...")
print(f"Safe distance: {SAFE_DISTANCE} m")
print(f"Target altitude: {GOAL_Z} m")

connections = []
log_configs = []

try:
    # Connect to all drones
    for i in range(NUM_DRONES):
        print(f"Connecting Drone {i + 1}...")

        cf = Crazyflie(rw_cache="./cache")
        scf = SyncCrazyflie(URIS[i], cf=cf)
        scf.open_link()

        connections.append(scf)
        print(f"Drone {i + 1} connected.")

    # Start logging
    for i, scf in enumerate(connections):
        log_config = LogConfig(
            name=f"State{i + 1}",
            period_in_ms=100
        )

        log_config.add_variable("stateEstimate.x", "float")
        log_config.add_variable("stateEstimate.y", "float")
        log_config.add_variable("stateEstimate.z", "float")
        log_config.add_variable("stateEstimate.vx", "float")
        log_config.add_variable("stateEstimate.vy", "float")
        log_config.add_variable("stateEstimate.vz", "float")

        log_config.data_received_cb.add_callback(
            create_log_callback(i)
        )
        log_config.error_cb.add_callback(log_error)

        scf.cf.log.add_config(log_config)
        log_config.start()

        log_configs.append(log_config)

    print("Waiting for state estimates...")
    time.sleep(2)

    # Takeoff
    print("Taking off...")
    for scf in connections:
        scf.cf.high_level_commander.takeoff(GOAL_Z, 2.0)

    time.sleep(3)

    # Main control loop
    for step in range(200):
        commands = []

        for i in range(NUM_DRONES):
            u_goal, u_consensus, u_avoid, u_total = \
                calculate_total_control(i)

            commands.append(u_total)

        closest_distance, closest_i, closest_j = \
            find_closest_pair()

        print(
            f"Step {step + 1:03d} | "
            f"Closest: D{closest_i + 1}-D{closest_j + 1} | "
            f"Distance: {closest_distance:.3f} m"
        )

        # Send velocity commands
        for i, scf in enumerate(connections):
            command = commands[i]

            scf.cf.commander.send_velocity_world_setpoint(
                float(command[0]),
                float(command[1]),
                float(command[2]),
                0.0
            )

        # Check whether all drones reached the goal
        all_at_goal = True

        for i in range(NUM_DRONES):
            horizontal_error = np.sqrt(
                (GOAL[0] - positions[i][0])**2 +
                (GOAL[1] - positions[i][1])**2
            )

            altitude_error = abs(
                GOAL_Z - positions[i][2]
            )

            if (
                horizontal_error > GOAL_TOLERANCE
                or
                altitude_error > ALTITUDE_TOLERANCE
            ):
                all_at_goal = False
                break

        if all_at_goal:
            print("All drones reached the target.")
            break

        time.sleep(CONTROL_PERIOD)

finally:
    print("Stopping drones...")

    for scf in connections:
        scf.cf.commander.send_velocity_world_setpoint(
            0.0, 0.0, 0.0, 0.0
        )

    time.sleep(1)

    print("Landing...")

    for scf in connections:
        scf.cf.high_level_commander.land(0.0, 2.0)

    time.sleep(3)

    for log_config in log_configs:
        try:
            log_config.stop()
        except Exception:
            pass

    for i, scf in enumerate(connections):
        try:
            scf.close_link()
            print(f"Drone {i + 1} disconnected.")
        except Exception as e:
            print(f"Drone {i + 1} disconnect error: {e}")

print("Experiment finished.")