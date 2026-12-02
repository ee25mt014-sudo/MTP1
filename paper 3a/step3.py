"""Chapter 4 implementation — Step 2: moving virtual structure for 3 CrazySim drones.

SITL/MuJoCo only. This is a practical Crazyflie position-setpoint adaptation of the
virtual-structure geometry in Wei Ren's Chapter 4, not the paper's full spacecraft
force/torque controller (Eqs. 4.6–4.11) and not the robust-satisficing law (Eqs. 4.20–4.31).

Implemented here:
  * position telemetry from stateEstimate.x/y/z;
  * fixed triangle offsets around a virtual center;
  * desired positions p_i^d = r_F^d + R(theta) rho_i;
  * translation of the virtual center and 45-degree rotation of the triangle;
  * an explicit, practical progress-slowdown heuristic based on RMS position tracking error;
  * CSV logging of actual/desired positions and progress feedback.

The Crazyflie low-level position controller tracks the setpoints. The Python process is
still a centralized coordinator; ring-neighbor coordination and the paper's exact CLF /
robust-satisficing construction are later milestones.
"""
from __future__ import annotations

import csv
import math
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie

# ---------- CrazySim endpoints: change only if your SITL ports differ ----------
URIS = [
    "udp://127.0.0.1:19850",
    "udp://127.0.0.1:19851",
    "udp://127.0.0.1:19852",
]

FORMATION_FILE = Path(__file__).with_name("formation_offsets_3drones.txt")
LOG_FILE = Path(__file__).with_name("formation_log_step3.csv")
LOG_PERIOD_MS = 50
CONTROL_PERIOD_S = 0.10
YAW_DEG = 0.0

# ---------- Mission parameters (meters, seconds, radians) ----------
FORMATION_HEIGHT_M = 1.0
TAKEOFF_TIME_S = 4.0
MOVE_TO_TRIANGLE_TIME_S = 8.0
HOLD_INITIAL_FORMATION_S = 3.0
NOMINAL_MANEUVER_TIME_S = 12.0
MAX_MANEUVER_TIME_S = 60.0
HOLD_FINAL_FORMATION_S = 5.0
LAND_TIME_S = 4.0

# Virtual-center maneuver: move the center by this amount while rotating the triangle.
CENTER_SHIFT_X_M = 0.80
CENTER_SHIFT_Y_M = 0.40
FORMATION_ROTATION_DEG = 45.0

# Scalar, implementation-level analogue of the paper's formation-feedback gain
#   Gamma_Gi = D_G + K_F * e_i^T
# where e_i^T in this SITL adaptation is only squared position-tracking error (m^2).
# D_G is positive and K_F is chosen with inverse-square-meter units so Gamma is
# dimensionless. The paper uses matrices and spacecraft coordination dynamics;
# this script uses Gamma only to slow a shared setpoint-maneuver progress variable.
D_G_SCALAR = 1.0
K_F_SCALAR_PER_M2 = 8.0
MIN_PROGRESS_SCALE = 0.20

Position = Tuple[float, float, float]
Offset = Tuple[str, float, float]

state_lock = threading.Lock()
states: Dict[int, Dict[str, float | None]] = {
    i: {"x": None, "y": None, "z": None, "timestamp": None}
    for i in range(1, len(URIS) + 1)
}


def load_offsets(path: Path) -> List[Offset]:
    """Read rows: DRONE_ID dx dy, with offsets in the formation frame."""
    offsets: List[Offset] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 3:
            raise ValueError(f"{path.name}:{line_number}: expected 'DRONE_ID dx dy'")
        try:
            offsets.append((parts[0].upper(), float(parts[1]), float(parts[2])))
        except ValueError as exc:
            raise ValueError(f"{path.name}:{line_number}: dx and dy must be numbers") from exc
    expected = [f"D{i}" for i in range(1, len(URIS) + 1)]
    found = [o[0] for o in offsets]
    if found != expected:
        raise ValueError(f"Formation file must list {expected} in URI order; found {found}")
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
        "No complete x/y/z estimates from every drone. Check SITL, UDP ports, estimator, "
        "and stateEstimate.x/y/z logging names."
    )


def current_positions() -> List[Position]:
    sample = snapshot()
    result: List[Position] = []
    for i in range(1, len(URIS) + 1):
        s = sample[i]
        if s["x"] is None or s["y"] is None or s["z"] is None:
            raise RuntimeError(f"D{i} has no position estimate")
        result.append((float(s["x"]), float(s["y"]), float(s["z"])))
    return result


def send_positions(cf_list, targets: Sequence[Position]) -> None:
    for cf, (x, y, z) in zip(cf_list, targets):
        cf.commander.send_position_setpoint(float(x), float(y), float(z), float(YAW_DEG))


def interpolate_positions(start: Sequence[Position], end: Sequence[Position], alpha: float) -> List[Position]:
    a = min(1.0, max(0.0, alpha))
    return [tuple(p[k] + a * (q[k] - p[k]) for k in range(3)) for p, q in zip(start, end)]  # type: ignore[list-item]


def smoothstep(s: float) -> float:
    """Cubic parameterization with zero slope at the endpoints."""
    s = min(1.0, max(0.0, s))
    return 3.0 * s * s - 2.0 * s * s * s


def virtual_structure_targets(
    center_start: Tuple[float, float],
    offsets: Sequence[Offset],
    progress: float,
) -> Tuple[List[Position], Tuple[float, float], float]:
    """Compute p_i^d = r_F^d + R(theta) rho_i for the moving triangular structure."""
    s = smoothstep(progress)
    cx = center_start[0] + CENTER_SHIFT_X_M * s
    cy = center_start[1] + CENTER_SHIFT_Y_M * s
    theta = math.radians(FORMATION_ROTATION_DEG) * s
    c, sn = math.cos(theta), math.sin(theta)
    targets: List[Position] = []
    for _name, dx, dy in offsets:
        # Rotate each fixed formation-frame offset into the world/inertial XY plane.
        rx = c * dx - sn * dy
        ry = sn * dx + c * dy
        targets.append((cx + rx, cy + ry, FORMATION_HEIGHT_M))
    return targets, (cx, cy), theta


def position_errors(actual: Sequence[Position], targets: Sequence[Position]) -> Tuple[List[float], float]:
    errors = [math.sqrt(sum((p[k] - q[k]) ** 2 for k in range(3))) for p, q in zip(actual, targets)]
    rms = math.sqrt(sum(e * e for e in errors) / max(1, len(errors)))
    return errors, rms


def formation_feedback(actual: Sequence[Position], targets: Sequence[Position]) -> Tuple[List[float], List[float], List[float], float]:
    """Compute paper-inspired per-drone gains and a shared progress scale.

    e_i^T = ||p_i - p_i^d||^2 in this position-only SITL adaptation.
    Gamma_i = D_G + K_F * e_i^T. A drone with the largest Gamma_i limits the
    shared progress, so the entire virtual structure slows when any member lags.
    This scheduling rule is an engineering adaptation, not Eq. (4.9) or Eq. (4.30).
    """
    errors_m, _rms = position_errors(actual, targets)
    errors_squared_m2 = [e * e for e in errors_m]
    gammas = [D_G_SCALAR + K_F_SCALAR_PER_M2 * e2 for e2 in errors_squared_m2]
    # D_G/Gamma_i is 1 for zero error and decreases as error grows. Use the
    # most conservative member so faster drones do not pull the group away.
    raw_scale = min((D_G_SCALAR / gamma for gamma in gammas), default=1.0)
    scale = min(1.0, max(MIN_PROGRESS_SCALE, raw_scale))
    return errors_m, errors_squared_m2, gammas, scale


def csv_header() -> List[str]:
    header = ["time_s", "phase", "progress", "center_x", "center_y", "theta_rad", "progress_scale", "rms_error_m"]
    for i in range(1, len(URIS) + 1):
        header += [f"D{i}_x", f"D{i}_y", f"D{i}_z", f"D{i}_target_x", f"D{i}_target_y", f"D{i}_target_z",
                   f"D{i}_error_m", f"D{i}_error_squared_m2", f"D{i}_Gamma"]
    return header


def write_sample(writer, t0: float, phase: str, progress: float, center: Tuple[float, float], theta: float,
                 scale: float, actual: Sequence[Position], targets: Sequence[Position]) -> None:
    errors, errors_squared, gammas, rms = formation_feedback(actual, targets)
    row: List[object] = [time.monotonic() - t0, phase, progress, center[0], center[1], theta, scale, rms]
    for actual_p, target_p, error, error_squared, gamma in zip(actual, targets, errors, errors_squared, gammas):
        row.extend([*actual_p, *target_p, error, error_squared, gamma])
    writer.writerow(row)


def main() -> None:
    offsets = load_offsets(FORMATION_FILE)
    if len(offsets) != len(URIS):
        raise ValueError("The number of formation offsets must match the number of URIs")

    print("Chapter 4 / Step 3: formation-feedback virtual structure — three CrazySim drones")
    print("Mission: vertical takeoff -> triangle -> translate + rotate 45 deg -> hold -> land")
    print(f"Feedback analogue: Gamma_i = {D_G_SCALAR:g} + {K_F_SCALAR_PER_M2:g} * squared_position_error_i")
    print("SITL ONLY. This script uses Crazyflie position setpoints, not spacecraft force/torque inputs.")
    cflib.crtp.init_drivers(enable_debug_driver=False)

    with ExitStack() as stack:
        cf_list = []
        log_configs: List[LogConfig] = []
        for idx, uri in enumerate(URIS, 1):
            print(f"Connecting D{idx}: {uri}")
            scf: SyncCrazyflie = stack.enter_context(
                SyncCrazyflie(uri, cf=Crazyflie(rw_cache=f"./cache_drone_{idx}"))
            )
            cf_list.append(scf.cf)
            logconf = LogConfig(name=f"State{idx}", period_in_ms=LOG_PERIOD_MS)
            for variable in ("stateEstimate.x", "stateEstimate.y", "stateEstimate.z"):
                logconf.add_variable(variable, "float")
            scf.cf.log.add_config(logconf)
            if not logconf.valid:
                raise RuntimeError(f"D{idx} logging config is invalid")

            def make_callback(drone_id: int):
                def callback(timestamp, data, _logconf):
                    with state_lock:
                        states[drone_id]["x"] = float(data["stateEstimate.x"])
                        states[drone_id]["y"] = float(data["stateEstimate.y"])
                        states[drone_id]["z"] = float(data["stateEstimate.z"])
                        states[drone_id]["timestamp"] = float(timestamp)
                return callback

            logconf.data_received_cb.add_callback(make_callback(idx))
            logconf.error_cb.add_callback(
                lambda _conf, msg, drone_id=idx: print(f"Log error D{drone_id}: {msg}")
            )
            logconf.start()
            log_configs.append(logconf)

        try:
            print("Waiting for state estimates...")
            wait_for_positions()
            initial = current_positions()
            print("Initial positions (m):")
            for i, p in enumerate(initial, 1):
                print(f"  D{i}: x={p[0]:.3f}, y={p[1]:.3f}, z={p[2]:.3f}")

            center_start = (
                sum(p[0] for p in initial) / len(initial),
                sum(p[1] for p in initial) / len(initial),
            )
            # Formation offsets in the formation frame around the initial centroid.
            initial_targets: List[Position] = [
                (center_start[0] + dx, center_start[1] + dy, FORMATION_HEIGHT_M)
                for _name, dx, dy in offsets
            ]
            takeoff_targets: List[Position] = [(p[0], p[1], FORMATION_HEIGHT_M) for p in initial]
            mission_start = time.monotonic()
            next_tick = time.monotonic()

            with LOG_FILE.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(csv_header())

                def tick(phase: str, progress: float, center: Tuple[float, float], theta: float, scale: float,
                         targets: Sequence[Position]) -> None:
                    nonlocal next_tick
                    send_positions(cf_list, targets)
                    actual = current_positions()
                    write_sample(writer, mission_start, phase, progress, center, theta, scale, actual, targets)
                    f.flush()
                    next_tick += CONTROL_PERIOD_S
                    time.sleep(max(0.0, next_tick - time.monotonic()))

                print("Phase 1/5: vertical takeoff")
                phase_start = time.monotonic()
                while time.monotonic() - phase_start < TAKEOFF_TIME_S:
                    tick("takeoff", 0.0, center_start, 0.0, 1.0, takeoff_targets)

                print("Phase 2/5: move to the triangle")
                start_positions = current_positions()
                phase_start = time.monotonic()
                while True:
                    elapsed = time.monotonic() - phase_start
                    if elapsed >= MOVE_TO_TRIANGLE_TIME_S:
                        break
                    targets = interpolate_positions(start_positions, initial_targets, elapsed / MOVE_TO_TRIANGLE_TIME_S)
                    tick("form_triangle", min(1.0, elapsed / MOVE_TO_TRIANGLE_TIME_S), center_start, 0.0, 1.0, targets)
                tick("form_triangle", 1.0, center_start, 0.0, 1.0, initial_targets)

                print("Phase 3/5: hold initial triangle")
                phase_start = time.monotonic()
                while time.monotonic() - phase_start < HOLD_INITIAL_FORMATION_S:
                    tick("hold_initial", 0.0, center_start, 0.0, 1.0, initial_targets)

                print("Phase 4/5: moving virtual structure (translation + 45-degree rotation)")
                progress = 0.0
                maneuver_start = time.monotonic()
                # Progress only advances after evaluating actual tracking error. A shared
                # progress variable keeps the geometric structure rigid while slowing all agents together.
                while progress < 1.0 and time.monotonic() - maneuver_start < MAX_MANEUVER_TIME_S:
                    targets, center, theta = virtual_structure_targets(center_start, offsets, progress)
                    send_positions(cf_list, targets)
                    actual = current_positions()
                    _errors, _errors_squared, _gammas, scale = formation_feedback(actual, targets)
                    write_sample(writer, mission_start, "virtual_maneuver", progress, center, theta, scale, actual, targets)
                    f.flush()
                    progress = min(1.0, progress + scale * CONTROL_PERIOD_S / NOMINAL_MANEUVER_TIME_S)
                    next_tick += CONTROL_PERIOD_S
                    time.sleep(max(0.0, next_tick - time.monotonic()))
                final_targets, final_center, final_theta = virtual_structure_targets(center_start, offsets, 1.0)
                if progress < 1.0:
                    print("WARNING: maneuver reached its time limit before full progress; holding current final target anyway.")
                tick("maneuver_end", 1.0, final_center, final_theta, 1.0, final_targets)

                print("Phase 5/5: hold final formation, then land")
                phase_start = time.monotonic()
                while time.monotonic() - phase_start < HOLD_FINAL_FORMATION_S:
                    tick("hold_final", 1.0, final_center, final_theta, 1.0, final_targets)

                land_targets: List[Position] = [(p[0], p[1], 0.05) for p in final_targets]
                phase_start = time.monotonic()
                while True:
                    elapsed = time.monotonic() - phase_start
                    if elapsed >= LAND_TIME_S:
                        break
                    targets = interpolate_positions(final_targets, land_targets, elapsed / LAND_TIME_S)
                    tick("landing", min(1.0, elapsed / LAND_TIME_S), final_center, final_theta, 1.0, targets)
                tick("landing", 1.0, final_center, final_theta, 1.0, land_targets)

            for cf in cf_list:
                try:
                    cf.commander.send_stop_setpoint()
                except Exception:
                    pass
            print(f"Completed. Log saved to: {LOG_FILE.resolve()}")
            print("Review per-drone error and Gamma columns, plus progress_scale in the CSV, before increasing speed or adding drones.")
        finally:
            for logconf in log_configs:
                try:
                    logconf.stop()
                except Exception:
                    pass
            for cf in cf_list:
                try:
                    cf.commander.send_stop_setpoint()
                except Exception:
                    pass


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Check/reset the CrazySim scene before retrying.")
    except Exception as exc:
        print(f"ERROR: {exc}")
        raise
