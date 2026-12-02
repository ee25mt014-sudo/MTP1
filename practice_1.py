import time

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.log import LogConfig


# ============================================================
# CONFIGURATION
# ============================================================

URI = "udp://127.0.0.1:19850"

LOG_PERIOD_MS = 100
TEST_TIME = 10


# ============================================================
# MAIN
# ============================================================

def main():

    # --------------------------------------------------------
    # Initialize cflib drivers
    # --------------------------------------------------------

    cflib.crtp.init_drivers()

    print("Connecting...")

    # --------------------------------------------------------
    # Connect to CrazySim SITL
    # --------------------------------------------------------

    with SyncCrazyflie(
        URI,
        cf=Crazyflie(rw_cache="./cache")
    ) as scf:

        cf = scf.cf

        print("Connected")

        # ----------------------------------------------------
        # Store current position
        # ----------------------------------------------------

        position = {
            "x": 0.0,
            "y": 0.0,
            "z": 0.0
        }

        # ----------------------------------------------------
        # Create logging configuration
        # ----------------------------------------------------

        log_config = LogConfig(
            name="Position",
            period_in_ms=LOG_PERIOD_MS
        )

        # Add position variables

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

        # ----------------------------------------------------
        # Callback
        # ----------------------------------------------------

        def position_callback(timestamp, data, logconf):

            position["x"] = data["stateEstimate.x"]
            position["y"] = data["stateEstimate.y"]
            position["z"] = data["stateEstimate.z"]

            print(
                f"x = {position['x']:.3f} m | "
                f"y = {position['y']:.3f} m | "
                f"z = {position['z']:.3f} m"
            )

        # ----------------------------------------------------
        # Register callback
        # ----------------------------------------------------

        log_config.data_received_cb.add_callback(
            position_callback
        )

        # ----------------------------------------------------
        # Add LogConfig to Crazyflie
        # ----------------------------------------------------

        cf.log.add_config(log_config)

        # ----------------------------------------------------
        # Start logging
        # ----------------------------------------------------

        print("Starting position logging...")

        log_config.start()

        # ----------------------------------------------------
        # Read position for TEST_TIME seconds
        # ----------------------------------------------------

        start_time = time.time()

        try:

            while time.time() - start_time < TEST_TIME:

                time.sleep(0.1)

        finally:

            # ------------------------------------------------
            # Stop logging
            # ------------------------------------------------

            log_config.stop()

        print("Position logging finished.")

    # --------------------------------------------------------
    # Connection closed
    # --------------------------------------------------------

    print("Disconnected.")


# ============================================================
# PROGRAM START
# ============================================================

if __name__ == "__main__":
    main()
