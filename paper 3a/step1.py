"""Step 1: three-Crazyflie fixed formation baseline for Chapter 4 implementation.

This is an engineering adaptation for CrazySim/MuJoCo, not a direct implementation
of the dissertation's spacecraft force/torque dynamics or its robust-satisficing law.
It verifies position logging, individual position tracking, and a virtual-structure
triangle before adding formation feedback and the satisficing progress scheduler.

Run only against CrazySim SITL on localhost, not real aircraft.
"""
from __future__ import annotations

import csv
import math
import os
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Dict, List, Tuple

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

# CrazySim SITL endpoints. Change these only if your simulator uses other ports.
URIS = [
    "udp://127.0.0.1:19850",
    "udp://127.0.0.1:19851",
    "udp://127.0.0.1:19852",
]

FORMATION_FILE = Path(__file__).with_name("formation_offsets_3drones.txt")
LOG_FILE = Path(__file__).with_name("formation_log.csv")
LOG_PERIOD_MS = 50
CONTROL_PERIOD_S = 0.10
TAKEOFF_HEIGHT_M = 1.0
TAKEOFF_TIME_S = 4.0
MOVE_TO_FORMATION_TIME_S = 8.0
HOLD_TIME_S = 15.0
LAND_TIME_S = 4.0
YAW_DEG = 0.0

Position = Tuple[float, float, float]

state_lock = threading.Lock()
states: Dict[int, Dict[str, float | None]] = {
    i: {"x": None, "y": None, "z": None, "timestamp": None}
    for i in range(1, len(URIS) + 1)
}


def load_offsets(path: Path) -> List[Tuple[str, float, float]]:
    """Read rows: DRONE_ID dx dy, where offsets are meters around formation center."""
    offsets: List[Tuple[str, float, float]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 3:
            raise ValueError(
                f"{path.name}:{line_number}: expected 'DRONE_ID dx dy', got {raw!r}"
            )
        name = parts[0].upper()
        try:
            dx, dy = float(parts[1]), float(parts[2])
        except ValueError as exc:
            raise ValueError(f"{path.name}:{line_number}: dx and dy must be numbers") from exc
        offsets.append((name, dx, dy))

    expected = [f"D{i}" for i in range(1, len(URIS) + 1)]
    names = [row[0] for row in offsets]
    if names != expected:
        raise ValueError(f"Formation file must list {expected} in URI order; found {names}")
    return offsets


def snapshot() -> Dict[int, Dict[str, float | None]]:
    with state_lock:
        return {i: dict(s) for i, s in states.items()}


def wait_for_positions(timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        sample = snapshot()
        if all(sample[i]["x"] is not None and sample[i]["y"] is not None and sample[i]["z"] is not None
               for i in sample):
            return
        time.sleep(0.1)
    raise TimeoutError(
        "Did not receive stateEstimate.x/y/z for every drone. Check the MuJoCo SITL, "
        "UDP ports, estimator, and log variable names."
    )


def send_positions(cf_list, targets: List[Position], yaw_deg: float = YAW_DEG) -> None:
    for cf, (x, y, z) in zip(cf_list, targets):
        # Crazyflie's position setpoint is handled by its onboard position controller.
        cf.commander.send_position_setpoint(float(x), float(y), float(z), float(yaw_deg))


def interpolate_positions(start: List[Position], end: List[Position], alpha: float) -> List[Position]:
    alpha = max(0.0, min(1.0, alpha))
    return [tuple(a[k] + alpha * (b[k] - a[k]) for k in range(3)) for a, b in zip(start, end)]  # type: ignore


def current_positions() -> List[Position]:
    sample = snapshot()
    result: List[Position] = []
    for i in range(1, len(URIS) + 1):
        s = sample[i]
        if s["x"] is None or s["y"] is None or s["z"] is None:
            raise RuntimeError(f"Drone {i} has no state estimate yet")
        result.append((float(s["x"]), float(s["y"]), float(s["z"])))
    return result


def main() -> None:
    offsets = load_offsets(FORMATION_FILE)
    if len(URIS) != len(offsets):
        raise ValueError("Number of URIs and formation offsets must match")

    print("Chapter 4 implementation — Step 1: three-drone virtual-structure baseline")
    print("Target: take off vertically, form a triangle, hold, and land.")
    print("IMPORTANT: SITL only. Confirm each simulated drone starts at a distinct XY location.")
    cflib.crtp.init_drivers(enable_debug_driver=False)

    with ExitStack() as stack:
        scfs: List[SyncCrazyflie] = []
        cf_list = []
        log_configs: List[LogConfig] = []

        for idx, uri in enumerate(URIS, start=1):
            print(f"Connecting D{idx} -> {uri}")
            scf = stack.enter_context(
                SyncCrazyflie(uri, cf=Crazyflie(rw_cache=f"./cache_drone_{idx}"))
            )
            scfs.append(scf)
            cf_list.append(scf.cf)

            logconf = LogConfig(name=f"State{idx}", period_in_ms=LOG_PERIOD_MS)
            logconf.add_variable("stateEstimate.x", "float")
            logconf.add_variable("stateEstimate.y", "float")
            logconf.add_variable("stateEstimate.z", "float")
            scf.cf.log.add_config(logconf)
            if not logconf.valid:
                raise RuntimeError(f"Logging configuration for D{idx} is invalid")

            def make_callback(drone_id: int):
                def _callback(timestamp, data, _logconf):
                    with state_lock:
                        states[drone_id]["x"] = float(data["stateEstimate.x"])
                        states[drone_id]["y"] = float(data["stateEstimate.y"])
                        states[drone_id]["z"] = float(data["stateEstimate.z"])
                        states[drone_id]["timestamp"] = float(timestamp)
                return _callback

            logconf.data_received_cb.add_callback(make_callback(idx))
            logconf.error_cb.add_callback(
                lambda _logconf, msg, drone_id=idx: print(f"Logging error D{drone_id}: {msg}")
            )
            logconf.start()
            log_configs.append(logconf)

        try:
            print("Waiting for position estimates...")
            wait_for_positions()
            initial = current_positions()
            print("Initial measured positions (m):")
            for i, p in enumerate(initial, start=1):
                print(f"  D{i}: x={p[0]:.3f}, y={p[1]:.3f}, z={p[2]:.3f}")

            # Phase A: vertical takeoff at each drone's own measured XY location.
            takeoff_targets: List[Position] = [(p[0], p[1], TAKEOFF_HEIGHT_M) for p in initial]
            print(f"Taking off vertically to {TAKEOFF_HEIGHT_M:.2f} m...")
            t0 = time.monotonic()
            with LOG_FILE.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                header = ["time_s"]
                for i in range(1, len(URIS) + 1):
                    header += [f"D{i}_x", f"D{i}_y", f"D{i}_z", f"D{i}_target_x", f"D{i}_target_y", f"D{i}_target_z"]
                writer.writerow(header)

                def control_phase(duration_s: float, target_fn) -> None:
                    phase_start = time.monotonic()
                    while time.monotonic() - phase_start < duration_s:
                        elapsed = time.monotonic() - phase_start
                        targets = target_fn(elapsed, duration_s)
                        send_positions(cf_list, targets)
                        sample = current_positions()
                        row: List[float] = [time.monotonic() - t0]
                        for actual, target in zip(sample, targets):
                            row.extend([*actual, *target])
                        writer.writerow(row)
                        f.flush()
                        time.sleep(CONTROL_PERIOD_S)

                control_phase(TAKEOFF_TIME_S, lambda _t, _d: takeoff_targets)

                # Target triangle offsets are centered on the initial swarm centroid.
                center_x = sum(p[0] for p in initial) / len(initial)
                center_y = sum(p[1] for p in initial) / len(initial)
                formation_targets: List[Position] = [
                    (center_x + dx, center_y + dy, TAKEOFF_HEIGHT_M)
                    for _name, dx, dy in offsets
                ]
                start_move = current_positions()
                print("Moving to the fixed triangle formation...")
                control_phase(
                    MOVE_TO_FORMATION_TIME_S,
                    lambda t, d: interpolate_positions(
                        start_move, formation_targets, t / d
                    ),
                )
                print("Holding formation...")
                control_phase(HOLD_TIME_S, lambda _t, _d: formation_targets)

                # Phase D: land vertically above the final formation locations.
                print("Landing...")
                land_targets: List[Position] = [
                    (p[0], p[1], 0.05) for p in formation_targets
                ]
                control_phase(LAND_TIME_S, lambda t, d: interpolate_positions(
                    formation_targets, land_targets, t / d
                ))

            for cf in cf_list:
                try:
                    cf.commander.send_stop_setpoint()
                except Exception:
                    pass
            print(f"Finished. State/target log saved to: {LOG_FILE.resolve()}")
        finally:
            for logconf in log_configs:
                try:
                    logconf.stop()
                except Exception:
                    pass
            # If an exception occurs, issue a neutral stop command as a best-effort cleanup.
            for cf in cf_list:
                try:
                    cf.commander.send_stop_setpoint()
                except Exception:
                    pass


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted by user. SITL command loop stopped.")
    except Exception as exc:
        print(f"ERROR: {exc}")
        raise
