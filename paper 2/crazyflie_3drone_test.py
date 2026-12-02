import time
import numpy as np
import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.log import LogConfig

URIS = [
    "udp://127.0.0.1:19850",
    "udp://127.0.0.1:19851",
    "udp://127.0.0.1:19852"
]

N = 3
HEIGHT = 1.0
DT = 0.05
LOG_PERIOD = 50

UBAR = 3.0
LAMBDA1 = 0.5
LAMBDA2 = 0.5
DESIRED_DISTANCE = 5.0

states = [{"x": 0, "y": 0, "z": 0} for _ in range(N)]


def make_log(scf, i):
    log = LogConfig(name=f"State{i}", period_in_ms=LOG_PERIOD)
    log.add_variable("stateEstimate.x", "float")
    log.add_variable("stateEstimate.y", "float")
    log.add_variable("stateEstimate.z", "float")

    def callback(ts, data, logconf):
        states[i]["x"] = data["stateEstimate.x"]
        states[i]["y"] = data["stateEstimate.y"]
        states[i]["z"] = data["stateEstimate.z"]

    log.data_received_cb.add_callback(callback)
    scf.cf.log.add_config(log)
    log.start()
    return log


def connect(uri, i):
    scf = SyncCrazyflie(uri, Crazyflie(rw_cache="./cache"))
    scf.open_link()
    print(f"Drone {i+1} connected")
    return scf, make_log(scf, i)


def send_position(scf, pos):
    scf.cf.commander.send_position_setpoint(
        float(pos[0]), float(pos[1]), float(pos[2]), 0.0
    )


def sigma1(x):
    return x / np.sqrt(1 + x * x)


def sigma2(v):
    return v / np.sqrt(1 + np.dot(v, v))


def formation_control(q, p):
    u = np.zeros((N, 2))

    for i in range(N):
        formation = np.zeros(2)

        for j in range(N):
            if i == j:
                continue

            r = q[j] - q[i]
            d = np.linalg.norm(r)

            if d < 1e-6:
                continue

            phi = d - DESIRED_DISTANCE
            formation += sigma1(phi) * r / d

        u[i] = (UBAR * LAMBDA1 / (N - 1)) * formation \
               - UBAR * LAMBDA2 * sigma2(p[i])

    return u


def print_distances(q):
    print(
        f"d12={np.linalg.norm(q[0]-q[1]):.3f}, "
        f"d23={np.linalg.norm(q[1]-q[2]):.3f}, "
        f"d31={np.linalg.norm(q[2]-q[0]):.3f}"
    )


def main():
    cflib.crtp.init_drivers()

    drones, logs = [], []

    for i, uri in enumerate(URIS):
        scf, log = connect(uri, i)
        drones.append(scf)
        logs.append(log)

    print("\nAll drones connected")
    time.sleep(2)

    q = np.array([[states[i]["x"], states[i]["y"]] for i in range(N)])
    p = np.zeros((N, 2))

    print("\nInitial positions:")
    for i in range(N):
        print(f"Drone {i+1}: x={q[i,0]:.3f}, y={q[i,1]:.3f}")

    print("\nInitial distances:")
    print_distances(q)

    print("\nTaking off...")

    start = time.time()
    while time.time() - start < 5:
        for i, scf in enumerate(drones):
            send_position(scf, [q[i,0], q[i,1], HEIGHT])
        time.sleep(DT)

    print("Starting formation control...")

    start = time.time()
    last_print = 0

    while time.time() - start < 30:
        u = formation_control(q, p)

        p += u * DT
        q += p * DT

        for i, scf in enumerate(drones):
            send_position(scf, [q[i,0], q[i,1], HEIGHT])

        elapsed = time.time() - start

        if elapsed - last_print >= 1:
            print(f"\nTime = {elapsed:.1f} s")
            print_distances(q)

            for i in range(N):
                print(
                    f"D{i+1}: q=({q[i,0]:.3f},{q[i,1]:.3f}) "
                    f"u=({u[i,0]:.3f},{u[i,1]:.3f})"
                )

            last_print = elapsed

        time.sleep(DT)

    print("\nFormation control finished.")
    print("Final distances:")
    print_distances(q)

    for _ in range(100):
        for i, scf in enumerate(drones):
            send_position(scf, [q[i,0], q[i,1], HEIGHT])
        time.sleep(DT)

    print("\nLanding...")

    start = time.time()
    while time.time() - start < 3:
        for i, scf in enumerate(drones):
            send_position(scf, [q[i,0], q[i,1], 0.1])
        time.sleep(DT)

    for log in logs:
        log.stop()

    for scf in drones:
        scf.close_link()

    print("\nSimulation finished")


if __name__ == "__main__":
    main()