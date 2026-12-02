#!/usr/bin/env python3
"""Three Crazyflie packet-loss formation experiment for CrazySim/MuJoCo.

Run one strategy per experiment by changing STRATEGY:
    "zero", "hold", or "blue_estimate"

CrazySim must already be running with drones on UDP ports 19850-19852.
SITL only. This is a velocity-setpoint adaptation of the formation law.
"""
from __future__ import annotations
import csv, math, time
from pathlib import Path
import numpy as np

try:
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    from cflib.crazyflie.log import LogConfig
except ImportError as exc:
    raise SystemExit("cflib missing. Activate your CrazySim virtual environment.") from exc

# ----------------------- EXPERIMENT SETTINGS -----------------------
URIS = [
    "udp://127.0.0.1:19850",  # D1
    "udp://127.0.0.1:19851",  # D2
    "udp://127.0.0.1:19852",  # D3
]
STRATEGY = "blue_estimate"   # "zero" | "hold" | "blue_estimate"

DT = 0.02
SIM_TIME = 20.0
K_CONTROL = 0.50             # conservative CrazySim tuning gain
MAX_XY_SPEED = 0.20          # m/s
MAX_Z_SPEED = 0.15            # m/s
TAKEOFF_Z = 0.60              # m
TAKEOFF_TIME = 4.0            # s
LAND_TIME = 4.0               # s
ALTITUDE_GAIN = 0.8
LOG_PERIOD_MS = 20
STATUS_PERIOD = 1.0

LOSS_PERIOD_STEPS = 10        # 0.20 s
LOSS_DURATION_STEPS = 3       # 0.06 s; 30% packet loss
MEASUREMENT_STD = 0.015       # m
RNG = np.random.default_rng(7)

# Desired equilateral triangle; each side is 2 metres.
# These are relative offsets, not absolute spawn positions.
DESIRED = np.array([
    [0.0, 0.0],
    [2.0, 0.0],
    [1.0, math.sqrt(3.0)],
], dtype=float)
EDGES = [(0, 1), (0, 2), (1, 2)]
FAILED_EDGE = (0, 1)           # D1-D2

OUT = Path("packet_loss_results")
OUT.mkdir(exist_ok=True)
if STRATEGY not in ("zero", "hold", "blue_estimate"):
    raise ValueError("STRATEGY must be zero, hold, or blue_estimate")

# ----------------------- SHARED STATE -----------------------
connections = []
logs = []
state = [{"x": None, "y": None, "z": None, "stamp": 0.0} for _ in URIS]
received = [False] * 3


def connect_all():
    cflib.crtp.init_drivers(enable_debug_driver=False)
    for i, uri in enumerate(URIS):
        print(f"Connecting D{i+1}: {uri}")
        scf = SyncCrazyflie(uri, cf=Crazyflie(rw_cache="./cache"))
        scf.open_link()
        connections.append(scf)
        print(f"D{i+1} connected")


def start_logging():
    for i, scf in enumerate(connections):
        cfg = LogConfig(name=f"PositionD{i+1}", period_in_ms=LOG_PERIOD_MS)
        for variable in ("stateEstimate.x", "stateEstimate.y", "stateEstimate.z"):
            cfg.add_variable(variable, "float")

        def data_cb(timestamp, data, logconf, idx=i):
            state[idx]["x"] = float(data["stateEstimate.x"])
            state[idx]["y"] = float(data["stateEstimate.y"])
            state[idx]["z"] = float(data["stateEstimate.z"])
            state[idx]["stamp"] = time.monotonic()
            received[idx] = True

        def error_cb(logconf, message, idx=i):
            print(f"\nLOG ERROR D{idx+1}: {message}")

        cfg.data_received_cb.add_callback(data_cb)
        cfg.error_cb.add_callback(error_cb)
        scf.cf.log.add_config(cfg)
        cfg.start()
        logs.append(cfg)


def wait_for_logs(timeout=15.0):
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if all(received):
            print("Position estimates received from all 3 drones.")
            return
        time.sleep(0.1)
    missing = [f"D{i+1}" for i, ok in enumerate(received) if not ok]
    raise TimeoutError("No position estimate from " + ", ".join(missing))


def positions_xy():
    p = np.array([[s["x"], s["y"]] for s in state], dtype=float)
    if not np.isfinite(p).all():
        raise RuntimeError("Invalid position estimate")
    return p


def check_fresh():
    now = time.monotonic()
    for i, s in enumerate(state):
        if s["stamp"] == 0 or now - s["stamp"] > 0.5:
            raise RuntimeError(f"D{i+1} position log is stale; stopping safely")


def takeoff_all():
    for scf in connections:
        scf.cf.param.set_value("commander.enHighLevel", "1")
    time.sleep(1.0)
    print(f"Taking off to {TAKEOFF_Z:.2f} m")
    for scf in connections:
        scf.cf.high_level_commander.takeoff(TAKEOFF_Z, TAKEOFF_TIME)
    time.sleep(TAKEOFF_TIME + 1.0)
    for scf in connections:
        scf.cf.commander.send_notify_setpoint_stop()
    time.sleep(0.2)


def send_velocity(i, vx, vy, vz):
    connections[i].cf.commander.send_velocity_world_setpoint(
        float(vx), float(vy), float(vz), 0.0
    )


def send_zero():
    for i in range(len(connections)):
        send_velocity(i, 0.0, 0.0, 0.0)


def land_all():
    if not connections:
        return
    print("Landing...")
    try:
        send_zero()
        time.sleep(0.2)
        for scf in connections:
            scf.cf.commander.send_notify_setpoint_stop()
        time.sleep(0.2)
        for scf in connections:
            scf.cf.high_level_commander.land(0.05, LAND_TIME)
        time.sleep(LAND_TIME + 1.0)
        for scf in connections:
            scf.cf.high_level_commander.stop()
    except Exception as exc:
        print(f"Landing warning: {exc}")


# ----------------------- COMMUNICATION MODEL -----------------------
def lost_link(step):
    return (step % LOSS_PERIOD_STEPS) < LOSS_DURATION_STEPS


def noisy_packets(p):
    packets = {}
    for i, j in EDGES:
        packets[(i, j)] = (
            p[i] - p[j] + RNG.normal(0.0, MEASUREMENT_STD, size=2)
        )
    return packets


def reconstruct_d1_d2(healthy):
    # r12 = (p1-p3) - (p2-p3); equal independent noise -> LS/BLUE here.
    return healthy[(0, 2)] - healthy[(1, 2)]


def build_edge_errors(healthy, is_lost, previous_error):
    packets = dict(healthy)
    if is_lost:
        if STRATEGY == "blue_estimate":
            packets[FAILED_EDGE] = reconstruct_d1_d2(healthy)
        elif STRATEGY == "hold" and previous_error is not None:
            packets[FAILED_EDGE] = (
                DESIRED[0] - DESIRED[1] + previous_error
            )
        # "zero": leave failed edge absent.

    errors = {}
    for i, j in EDGES:
        if (i, j) in packets:
            errors[(i, j)] = (
                packets[(i, j)] - (DESIRED[i] - DESIRED[j])
            )

    if not is_lost and FAILED_EDGE in healthy:
        previous_error = (
            healthy[FAILED_EDGE] - (DESIRED[0] - DESIRED[1])
        )
    return errors, previous_error


def controller(errors):
    u = np.zeros((3, 2))
    for (i, j), e in errors.items():
        u[i] -= K_CONTROL * e
        u[j] += K_CONTROL * e
    for i in range(3):
        speed = np.linalg.norm(u[i])
        if speed > MAX_XY_SPEED:
            u[i] *= MAX_XY_SPEED / speed
    return u


def shape_rmse(p):
    values = []
    for i, j in EDGES:
        actual = np.linalg.norm(p[i] - p[j])
        desired = np.linalg.norm(DESIRED[i] - DESIRED[j])
        values.append((actual - desired) ** 2)
    return float(np.sqrt(np.mean(values)))


def main_experiment():
    print("\n" + "=" * 62)
    print(f"THREE-DRONE PACKET-LOSS EXPERIMENT: {STRATEGY.upper()}")
    print("=" * 62)
    print("D1-D2 link: RED/LOST in terminal during packet-loss intervals")
    print(f"Packet loss: {LOSS_DURATION_STEPS}/{LOSS_PERIOD_STEPS} steps = 30%")
    print("Formation: equilateral triangle, desired side length = 2 m")
    connect_all()
    start_logging()
    wait_for_logs()

    csv_path = OUT / f"{STRATEGY}_crazyflie_log.csv"
    csv_file = csv_path.open("w", newline="", encoding="utf-8")
    writer = csv.writer(csv_file)
    writer.writerow([
        "time_s", "strategy", "D1_D2_lost",
        "D1_x", "D1_y", "D1_z", "D2_x", "D2_y", "D2_z",
        "D3_x", "D3_y", "D3_z",
        "distance_12", "distance_13", "distance_23", "shape_RMSE",
    ])

    try:
        takeoff_all()
        previous_error = None
        start = time.monotonic()
        next_status = 0.0
        step = 0
        print("\nController running at 50 Hz. Ctrl+C to stop and land.\n")

        while step * DT < SIM_TIME:
            tick = time.monotonic()
            check_fresh()
            p = positions_xy()
            is_lost = lost_link(step)

            all_packets = noisy_packets(p)
            healthy = dict(all_packets)
            if is_lost:
                healthy.pop(FAILED_EDGE, None)

            errors, previous_error = build_edge_errors(
                healthy, is_lost, previous_error
            )
            xy_velocity = controller(errors)

            # Altitude hold around the takeoff height.
            for i in range(3):
                z_error = TAKEOFF_Z - float(state[i]["z"])
                vz = float(np.clip(ALTITUDE_GAIN * z_error,
                                   -MAX_Z_SPEED, MAX_Z_SPEED))
                send_velocity(i, xy_velocity[i, 0], xy_velocity[i, 1], vz)

            elapsed = time.monotonic() - start
            rmse = shape_rmse(p)
            distances = [np.linalg.norm(p[i] - p[j]) for i, j in EDGES]
            row = [elapsed, STRATEGY, int(is_lost)]
            for i in range(3):
                row += [p[i, 0], p[i, 1], state[i]["z"]]
            row += distances + [rmse]
            writer.writerow(row)
            csv_file.flush()

            if elapsed >= next_status:
                link_text = "LOST" if is_lost else "ACTIVE"
                print(
                    f"\033[1;36m{STRATEGY.upper():13s}\033[0m | "
                    f"t={elapsed:5.2f}s | D1-D2={link_text:6s} | "
                    f"shape RMSE={rmse:.3f} m"
                )
                for i in range(3):
                    print(
                        f"  D{i+1}: ({p[i,0]: .2f}, {p[i,1]: .2f}, "
                        f"{state[i]['z']: .2f})"
                    )
                next_status += STATUS_PERIOD

            step += 1
            delay = DT - (time.monotonic() - tick)
            if delay > 0:
                time.sleep(delay)

    finally:
        csv_file.close()
        print(f"\nSaved data: {csv_path}")
        try:
            send_zero()
            time.sleep(0.3)
            land_all()
        except Exception as exc:
            print(f"Stop/land warning: {exc}")


def cleanup():
    for cfg in logs:
        try:
            cfg.stop()
        except Exception:
            pass
    for scf in connections:
        try:
            scf.close_link()
        except Exception:
            pass


if __name__ == "__main__":
    try:
        main_experiment()
    except KeyboardInterrupt:
        print("\nExperiment interrupted by user.")
    finally:
        cleanup()
        print("All connections closed.")
