#!/usr/bin/env python3
"""Two Crazyflie drones flying upward helical paths in CrazySim/MuJoCo.

Start CrazySim with drones listening on UDP ports 19850 and 19851 before running.
This script uses Crazyflie's high-level go_to command; MuJoCo simulates flight.
No Matplotlib dashboard or CSV output is used.
"""
import math
import time

try:
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
except ImportError as exc:
    raise SystemExit(
        "cflib was not found. Activate the same Python virtual environment you use for CrazySim."
    ) from exc

# ------------------------- Easy-to-change settings -------------------------
URIS = ["udp://127.0.0.1:19850", "udp://127.0.0.1:19851"]
RADIUS_M = 0.45             # horizontal radius of each drone's helix
START_ALTITUDE_M = 0.45     # starting height
END_ALTITUDE_M = 1.45       # final height
NUMBER_OF_TURNS = 2         # full upward spiral turns
S_PARAMETER_STEP = 0.08     # smaller = smoother path
WAYPOINT_TIME_S = 0.40      # time allowed for each waypoint
INITIAL_POSITION_TIME_S = 5.0
LAND_TIME_S = 3.0
YAW_DEG = 0.0

# The two drones are on opposite sides of the same vertical spiral axis.
# They both rise while orbiting; their nominal horizontal separation is 2*RADIUS_M.
S_START = 0.0
S_END = 2.0 * math.pi * NUMBER_OF_TURNS
CLIMB_PER_RADIAN = (END_ALTITUDE_M - START_ALTITUDE_M) / S_END

connections = []


def target_positions(s):
    """Return [x,y,z] targets for two drones at spiral parameter s."""
    z = START_ALTITUDE_M + CLIMB_PER_RADIAN * s
    angle1 = s
    angle2 = s + math.pi
    p1 = (RADIUS_M * math.cos(angle1), RADIUS_M * math.sin(angle1), z)
    p2 = (RADIUS_M * math.cos(angle2), RADIUS_M * math.sin(angle2), z)
    return (p1, p2)


def send_targets(targets, duration):
    for scf, (x, y, z) in zip(connections, targets):
        scf.cf.high_level_commander.go_to(
            float(x), float(y), float(z), YAW_DEG, float(duration), relative=False
        )


def main():
    cflib.crtp.init_drivers(enable_debug_driver=False)
    try:
        # Connect to both SITL drones.
        for i, uri in enumerate(URIS, start=1):
            print(f"Connecting to drone {i}: {uri}")
            scf = SyncCrazyflie(uri, cf=Crazyflie(rw_cache="./cache"))
            scf.open_link()
            connections.append(scf)
            print(f"Drone {i} connected.")

        # Enable high-level commands.
        for scf in connections:
            scf.cf.param.set_value("commander.enHighLevel", "1")
            try:
                scf.cf.commander.send_notify_setpoint_stop()
            except Exception:
                pass
        time.sleep(1.0)

        # Start on opposite sides of the circle at the starting altitude.
        initial = target_positions(S_START)
        print("Moving to initial positions...")
        send_targets(initial, INITIAL_POSITION_TIME_S)
        time.sleep(INITIAL_POSITION_TIME_S + 0.3)

        print("Starting upward spiral in MuJoCo.")
        print(f"Radius: {RADIUS_M:.2f} m | turns: {NUMBER_OF_TURNS} | "
              f"altitude: {START_ALTITUDE_M:.2f} -> {END_ALTITUDE_M:.2f} m")
        print("Press Ctrl+C to stop and land.")

        s = S_START
        while s < S_END:
            s_next = min(S_END, s + S_PARAMETER_STEP)
            targets = target_positions(s_next)
            send_targets(targets, WAYPOINT_TIME_S)
            time.sleep(WAYPOINT_TIME_S)
            s = s_next

        # Hold final position briefly, then land.
        send_targets(target_positions(S_END), 1.0)
        time.sleep(1.2)
        print("Upward spiral complete.")

    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        if connections:
            print("Landing drones...")
            for scf in connections:
                try:
                    scf.cf.high_level_commander.land(0.0, LAND_TIME_S)
                except Exception as exc:
                    print(f"Landing command warning: {exc}")
            time.sleep(LAND_TIME_S + 0.5)
        for scf in reversed(connections):
            try:
                scf.close_link()
            except Exception:
                pass
        print("CrazySim links closed.")


if __name__ == "__main__":
    main()
