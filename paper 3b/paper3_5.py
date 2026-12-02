
"""
paper3_5.py

Five-drone formation in CrazySim/MuJoCo:
    Drone 0    : Mothership
    Drones 1-4 : Four daughter drones in a square formation

Sequence:
1. Connect to five Crazyflie SITL drones.
2. Read measured x, y, z positions.
3. Move to the desired formation.
4. Verify formation convergence.
5. Rotate the four daughter drones by 45 degrees.
6. Verify the final formation and hold.

Requirements:
- CrazySim/MuJoCo is running.
- Five drones are spawned on UDP ports 19850-19854.
- cflib and numpy are installed.

This is a scaled position-control demonstration, not an exact
reproduction of the dissertation's spacecraft dynamics/controller.
"""

import math
import time
import numpy as np

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.log import LogConfig


# ============================================================
# 1. CONFIGURATION
# ============================================================

N_DAUGHTERS = 4
N_DRONES = N_DAUGHTERS + 1

# Drone 0 -> port 19850
# Drone 1 -> port 19851
# ...
# Drone 4 -> port 19854
URIS = [
    f"udp://127.0.0.1:{port}"
    for port in range(19850, 19850 + N_DRONES)
]

# Scaled formation geometry in metres
RADIUS = 0.50
MOTHERSHIP_Z = 1.50
DAUGHTER_Z = 0.50

# Rotation of daughter formation about the z-axis
ROTATION_DEG = 45.0

# Movement durations
FORMATION_MOVE_TIME = 20.0
ROTATION_TIME = 45.0
ROTATION_STEPS = 30

# Position logging and convergence
LOG_PERIOD_MS = 100
POSITION_TOLERANCE = 0.15
CONVERGENCE_TIMEOUT_EXTRA = 20.0
STATUS_PERIOD = 1.0

connections = []
log_configs = []

states = [
    {"x": None, "y": None, "z": None}
    for _ in range(N_DRONES)
]

state_events = [False] * N_DRONES


# ============================================================
# 2. FORMATION GEOMETRY
# ============================================================

def smoothstep(s):
    """Smooth interpolation from 0 to 1."""
    s = float(np.clip(s, 0.0, 1.0))
    return 3.0 * s**2 - 2.0 * s**3


def make_formation(theta):
    """
    Return the target positions of all five drones.

    Drone 0: mothership
    Drones 1-4: four daughters equally spaced on a circle.

    theta is the formation rotation angle in radians.
    """

    targets = np.zeros((N_DRONES, 3), dtype=float)

    # Mothership remains fixed.
    targets[0] = [
        0.0,
        0.0,
        MOTHERSHIP_Z,
    ]

    # Four daughters spaced 90 degrees apart.
    for i in range(N_DAUGHTERS):
        angle = (
            2.0 * math.pi * i / N_DAUGHTERS
            + theta
        )

        targets[i + 1] = [
            RADIUS * math.cos(angle),
            RADIUS * math.sin(angle),
            DAUGHTER_Z,
        ]

    return targets


# ============================================================
# 3. CONNECT TO FIVE DRONES
# ============================================================

def connect_all():
    cflib.crtp.init_drivers(enable_debug_driver=False)

    for i, uri in enumerate(URIS):
        print(f"Connecting drone {i}: {uri}")

        scf = SyncCrazyflie(
            uri,
            cf=Crazyflie(rw_cache="./cache"),
        )

        scf.open_link()
        connections.append(scf)

        print(f"Drone {i}: connected")


# ============================================================
# 4. ENABLE HIGH-LEVEL COMMANDER
# ============================================================

def enable_high_level_commander():
    print("\nEnabling high-level commander...")

    for i, scf in enumerate(connections):
        try:
            scf.cf.param.set_value(
                "commander.enHighLevel",
                "1",
            )
        except Exception as exc:
            print(
                f"Could not set high-level commander "
                f"parameter on drone {i}: {exc}"
            )
            raise

    # Allow parameter changes to be applied.
    time.sleep(1.5)

    for i, scf in enumerate(connections):
        try:
            scf.cf.commander.send_notify_setpoint_stop()
        except Exception as exc:
            print(
                f"Warning: setpoint priority release failed "
                f"for drone {i}: {exc}"
            )

    time.sleep(0.5)
    print("High-level commander setup commands sent.")


# ============================================================
# 5. POSITION LOGGING
# ============================================================

def start_position_logging():
    for i, scf in enumerate(connections):
        cfg = LogConfig(
            name=f"Position{i}",
            period_in_ms=LOG_PERIOD_MS,
        )

        cfg.add_variable("stateEstimate.x", "float")
        cfg.add_variable("stateEstimate.y", "float")
        cfg.add_variable("stateEstimate.z", "float")

        def on_data(timestamp, data, logconf, drone_id=i):
            states[drone_id]["x"] = float(
                data["stateEstimate.x"]
            )
            states[drone_id]["y"] = float(
                data["stateEstimate.y"]
            )
            states[drone_id]["z"] = float(
                data["stateEstimate.z"]
            )
            state_events[drone_id] = True

        def on_error(logconf, message, drone_id=i):
            print(
                f"\n[LOG ERROR] Drone {drone_id}: {message}"
            )

        cfg.data_received_cb.add_callback(on_data)
        cfg.error_cb.add_callback(on_error)

        scf.cf.log.add_config(cfg)

        if not cfg.valid:
            raise RuntimeError(
                f"Invalid position log configuration for drone {i}"
            )

        cfg.start()
        log_configs.append(cfg)

    print("\nWaiting for position data...")

    deadline = time.monotonic() + 15.0

    while not all(state_events):
        if time.monotonic() > deadline:
            missing = [
                i for i, received in enumerate(state_events)
                if not received
            ]
            raise TimeoutError(
                f"No position data received from drones: {missing}"
            )

        time.sleep(0.1)

    print("Position data received from all five drones.")


def get_positions():
    """Read the latest measured world positions."""
    positions = []

    for i, state in enumerate(states):
        xyz = [
            state["x"],
            state["y"],
            state["z"],
        ]

        if any(value is None for value in xyz):
            raise RuntimeError(
                f"Position data missing for drone {i}"
            )

        positions.append(xyz)

    return np.asarray(positions, dtype=float)


# ============================================================
# 6. POSITION COMMANDS
# ============================================================

def command_go_to_all(targets, duration):
    """Command a smooth absolute-position trajectory for each drone."""

    for i, scf in enumerate(connections):
        x, y, z = targets[i]

        scf.cf.high_level_commander.go_to(
            float(x),
            float(y),
            float(z),
            0.0,              # yaw in radians
            float(duration),
            relative=False,
        )


def current_errors(targets):
    measured = get_positions()
    return np.linalg.norm(
        measured - targets,
        axis=1,
    )


def show_errors(targets, label):
    errors = current_errors(targets)

    print(
        f"\r{label}: "
        f"max error={np.max(errors):.3f} m, "
        f"mean error={np.mean(errors):.3f} m",
        end="",
        flush=True,
    )

    return errors


def wait_for_target(targets, motion_duration, label):
    """
    Verify convergence after a commanded movement.
    Return False if the measured positions do not converge.
    """

    start = time.monotonic()
    minimum_end_time = start + motion_duration
    deadline = minimum_end_time + CONVERGENCE_TIMEOUT_EXTRA

    next_status = start
    within_tolerance_since = None

    while time.monotonic() < deadline:
        now = time.monotonic()

        # Wait until the commanded motion should have finished.
        if now < minimum_end_time:
            time.sleep(0.1)
            continue

        errors = current_errors(targets)

        if now >= next_status:
            print(
                f"\r{label}: "
                f"max error={np.max(errors):.3f} m, "
                f"mean error={np.mean(errors):.3f} m",
                end="",
                flush=True,
            )
            next_status = now + STATUS_PERIOD

        if np.all(errors <= POSITION_TOLERANCE):
            if within_tolerance_since is None:
                within_tolerance_since = now

            if now - within_tolerance_since >= 2.0:
                print("\nConvergence verified.")
                return True
        else:
            within_tolerance_since = None

        time.sleep(0.1)

    errors = current_errors(targets)

    print("\n\nCONVERGENCE FAILED.")

    for i, error in enumerate(errors):
        print(
            f"  Drone {i}: "
            f"position error = {error:.3f} m"
        )

    return False


# ============================================================
# 7. PHASE 1: BUILD INITIAL SQUARE FORMATION
# ============================================================

def build_formation():
    measured_start = get_positions()
    target = make_formation(0.0)

    print("\nMeasured initial positions (metres):")

    for i, p in enumerate(measured_start):
        print(
            f"Drone {i}: "
            f"x={p[0]: .3f}, "
            f"y={p[1]: .3f}, "
            f"z={p[2]: .3f}"
        )

    print("\nMoving to initial formation...")

    command_go_to_all(
        target,
        FORMATION_MOVE_TIME,
    )

    return wait_for_target(
        target,
        FORMATION_MOVE_TIME,
        "Initial formation",
    )


# ============================================================
# 8. PHASE 2: ROTATE THE FOUR DAUGHTERS
# ============================================================

def rotate_formation():
    print(
        f"\nStarting {ROTATION_DEG:.1f}-degree rotation..."
    )

    final_angle = math.radians(ROTATION_DEG)
    segment_time = ROTATION_TIME / ROTATION_STEPS
    start_time = time.monotonic()

    for step in range(1, ROTATION_STEPS + 1):
        fraction = step / ROTATION_STEPS

        # Smooth angle progress.
        theta = final_angle * smoothstep(fraction)

        targets = make_formation(theta)

        command_go_to_all(
            targets,
            segment_time,
        )

        segment_end = start_time + step * segment_time

        while time.monotonic() < segment_end:
            show_errors(
                targets,
                f"Rotation {step}/{ROTATION_STEPS}",
            )
            time.sleep(0.2)

    print()

    final_target = make_formation(final_angle)

    return wait_for_target(
        final_target,
        0.0,
        "Final rotated formation",
    )


# ============================================================
# 9. PHASE 3: HOLD FINAL FORMATION
# ============================================================

def hold_final_formation():
    final_target = make_formation(
        math.radians(ROTATION_DEG)
    )

    print(
        "\nHolding final formation. "
        "Press Ctrl+C to stop."
    )

    while True:
        # The high-level commander holds its last target.
        # Continue reporting measured position errors.
        show_errors(
            final_target,
            "Final formation",
        )

        time.sleep(1.0)


# ============================================================
# 10. CLEANUP
# ============================================================

def cleanup():
    print("\n\nCleaning up connections...")

    # Best-effort controlled descent to a low altitude.
    # Verify this landing behaviour in your simulation first.
    try:
        measured = get_positions()

        for i, scf in enumerate(connections):
            x = float(measured[i, 0])
            y = float(measured[i, 1])

            scf.cf.high_level_commander.go_to(
                x,
                y,
                0.15,
                0.0,
                4.0,
                relative=False,
            )

        if connections:
            time.sleep(4.5)

    except Exception as exc:
        print(f"Controlled descent was not completed: {exc}")

    for cfg in reversed(log_configs):
        try:
            cfg.stop()
        except Exception:
            pass

    for scf in reversed(connections):
        try:
            scf.close_link()
        except Exception:
            pass

    print("Connections closed.")


# ============================================================
# 11. MAIN
# ============================================================

def main():
    try:
        connect_all()
        start_position_logging()
        enable_high_level_commander()

        if not build_formation():
            print(
                "\nStopping: initial formation did not converge. "
                "Check measured position errors before proceeding."
            )
            return

        if not rotate_formation():
            print(
                "\nStopping: final formation did not converge."
            )
            return

        hold_final_formation()

    except KeyboardInterrupt:
        print("\nCtrl+C received.")

    except Exception as exc:
        print(f"\nERROR: {exc}")
        raise

    finally:
        cleanup()


if __name__ == "__main__":
    main()
