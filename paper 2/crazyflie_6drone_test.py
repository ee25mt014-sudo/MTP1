import time
import math
import threading
import numpy as np
import cflib.crtp

from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.log import LogConfig
from contextlib import ExitStack


N = 6
URIS = [f"udp://127.0.0.1:{19850+i}" for i in range(N)]

DT = 0.1
FORMATION_TIME = 120.0
TARGET_HEIGHT = 1.0
TAKEOFF_SPEED = 0.25
HEIGHT_TOLERANCE = 0.08
MAX_VELOCITY = 1.0
VELOCITY_RESPONSE = DT

UBAR = 10.0
LAMBDA1 = 0.5
LAMBDA2 = 0.5
A = 2.0

EDGES = [
    (0,1,A), (0,2,A), (0,4,np.sqrt(3)*A),
    (1,2,A), (1,3,A), (1,4,A), (1,5,np.sqrt(3)*A),
    (2,3,np.sqrt(3)*A), (2,4,A), (2,5,A),
    (3,4,A), (4,5,A)
]

NEIGHBORS = [[] for _ in range(N)]

for i, j, d in EDGES:
    NEIGHBORS[i].append((j, d))
    NEIGHBORS[j].append((i, d))

state = np.zeros((N, 5))
state_received = [False] * N
state_lock = threading.Lock()


def sigma1(x):
    return x / math.sqrt(1 + x*x)


def sigma2(v):
    return v / math.sqrt(1 + np.dot(v, v))


def limit_vector(v, maximum):
    norm = np.linalg.norm(v)

    if norm < 1e-12:
        return np.zeros_like(v)

    return v if norm <= maximum else v * maximum / norm


def make_log_config(scf, i):
    log = LogConfig(name=f"State{i}", period_in_ms=50)

    for var in ["x", "y", "z", "vx", "vy"]:
        log.add_variable(f"stateEstimate.{var}", "float")

    def callback(timestamp, data, logconf):
        with state_lock:
            state[i] = [
                data["stateEstimate.x"],
                data["stateEstimate.y"],
                data["stateEstimate.z"],
                data["stateEstimate.vx"],
                data["stateEstimate.vy"]
            ]
            state_received[i] = True

    log.data_received_cb.add_callback(callback)
    return log


def get_state():
    with state_lock:
        return state.copy(), state_received.copy()


def calculate_control(q, p):
    u = np.zeros((N, 2))

    for i in range(N):
        formation = np.zeros(2)

        for j, d_des in NEIGHBORS[i]:
            r = q[j] - q[i]
            d = np.linalg.norm(r)

            if d < 1e-8:
                continue

            formation += (
                UBAR * LAMBDA1 / len(NEIGHBORS[i])
                * sigma1(d - d_des)
                * r / d
            )

        damping = UBAR * LAMBDA2 * sigma2(p[i])
        u[i] = limit_vector(formation - damping, UBAR)

    return u


def send_velocity(scf, vx, vy, vz):
    scf.cf.commander.send_velocity_world_setpoint(
        float(vx), float(vy), float(vz), 0.0
    )


def stop_drone(scf):
    try:
        send_velocity(scf, 0, 0, 0)
        time.sleep(0.05)
        scf.cf.commander.send_stop_setpoint()
    except Exception:
        pass


def wait_for_states(timeout=10):
    print("Waiting for state estimates...")
    start = time.perf_counter()

    while time.perf_counter() - start <= timeout:
        current, received = get_state()

        if all(received):
            print("State estimates received from all drones.")
            return True

        time.sleep(0.1)

    print("ERROR: Did not receive all state estimates.")

    for i in range(N):
        if not received[i]:
            print(f"Drone {i+1}: no state estimate")

    return False


def takeoff(drones):
    print("\nTAKEOFF")
    start = time.perf_counter()

    while True:
        current, received = get_state()

        if not all(received):
            time.sleep(DT)
            continue

        if np.all(current[:,2] >= TARGET_HEIGHT - HEIGHT_TOLERANCE):
            break

        for i, scf in enumerate(drones):
            vz = TAKEOFF_SPEED if current[i,2] < TARGET_HEIGHT else 0
            send_velocity(scf, 0, 0, vz)

        if time.perf_counter() - start > 15:
            print("Takeoff timeout.")
            break

        time.sleep(DT)

    for scf in drones:
        send_velocity(scf, 0, 0, 0)

    current, _ = get_state()
    print("Heights:", np.round(current[:,2], 2))
    print("Takeoff complete.")


def formation_controller(drones):
    print("\nFORMATION CONTROL STARTED")

    start = time.perf_counter()
    next_time = start

    for _ in range(int(FORMATION_TIME / DT)):
        current, received = get_state()

        if not all(received):
            for scf in drones:
                send_velocity(scf, 0, 0, 0)
            time.sleep(DT)
            continue

        q = current[:,0:2]
        p = current[:,3:5]

        u = calculate_control(q, p)

        velocity = p + u * VELOCITY_RESPONSE

        for i in range(N):
            velocity[i] = limit_vector(velocity[i], MAX_VELOCITY)

        for i, scf in enumerate(drones):
            send_velocity(
                scf,
                velocity[i,0],
                velocity[i,1],
                0
            )

        next_time += DT
        sleep_time = next_time - time.perf_counter()

        if sleep_time > 0:
            time.sleep(sleep_time)

    for scf in drones:
        send_velocity(scf, 0, 0, 0)

    print("Formation controller finished.")


def print_formation_error():
    current, received = get_state()

    if not all(received):
        print("Cannot calculate final formation error.")
        return

    q = current[:,0:2]

    print("\nFINAL FORMATION")

    for i in range(N):
        print(
            f"D{i+1}: x={q[i,0]:.3f}, "
            f"y={q[i,1]:.3f}, "
            f"z={current[i,2]:.3f}"
        )

    errors = []

    print("\nEDGE ERRORS")

    for i, j, desired in EDGES:
        actual = np.linalg.norm(q[j] - q[i])
        error = actual - desired
        errors.append(abs(error))

        print(
            f"D{i+1}-D{j+1}: "
            f"desired={desired:.3f}, "
            f"actual={actual:.3f}, "
            f"error={error:+.3f}"
        )

    print(f"\nMean absolute error: {np.mean(errors):.4f} m")
    print(f"Maximum absolute error: {np.max(errors):.4f} m")


def main():
    print("\n6-DRONE CLOSED-LOOP FORMATION")

    cflib.crtp.init_drivers()

    with ExitStack() as stack:
        drones = []

        for i, uri in enumerate(URIS):
            cf = Crazyflie(rw_cache="./cache")
            scf = stack.enter_context(SyncCrazyflie(uri, cf=cf))
            drones.append(scf)

        print("All 6 drones connected.")

        logs = []

        try:
            for i, scf in enumerate(drones):
                log = make_log_config(scf, i)
                scf.cf.log.add_config(log)
                log.start()
                logs.append(log)

            if not wait_for_states():
                return

            takeoff(drones)
            formation_controller(drones)
            print_formation_error()

        except KeyboardInterrupt:
            print("\nStopped by user.")

        except Exception as e:
            print(f"\nController error: {e}")

        finally:
            print("\nStopping drones...")

            for scf in drones:
                stop_drone(scf)

            for log in logs:
                try:
                    log.stop()
                except Exception:
                    pass

    print("All connections closed.")
    print("Program finished.")


if __name__ == "__main__":
    main()