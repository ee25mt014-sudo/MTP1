import time
import cflib.crtp

from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie


URI = "udp://127.0.0.1:19850"


# Initialize communication
cflib.crtp.init_drivers()

print("Connecting...")

cf = Crazyflie(rw_cache="./cache")

with SyncCrazyflie(URI, cf=cf) as scf:

    print("Connected!")

    # Enable High-Level Commander
    scf.cf.param.set_value(
        "commander.enHighLevel",
        "1"
    )

    time.sleep(1)

    # ------------------------------------------
    # Take off to 1 meter
    # ------------------------------------------

    print("Taking off...")

    scf.cf.high_level_commander.takeoff(
        1.0,
        2.0
    )

    time.sleep(3)

    # ------------------------------------------
    # Hover at 1 meter
    # ------------------------------------------

    print("Hovering...")

    time.sleep(5)

    # ------------------------------------------
    # Land
    # ------------------------------------------

    print("Landing...")

    scf.cf.high_level_commander.land(
        0.0,
        2.0
    )

    time.sleep(3)

    print("Finished.")


print("Disconnected.")
