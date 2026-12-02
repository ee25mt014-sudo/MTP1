import time
import cflib.crtp

from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie


URIS = [
    "udp://127.0.0.1:19850",
    "udp://127.0.0.1:19851",
    "udp://127.0.0.1:19852",
    "udp://127.0.0.1:19853",
    "udp://127.0.0.1:19854"
]


cflib.crtp.init_drivers()


print("Connecting to 5 Crazyflies...")


cfs = []
connections = []


for i, uri in enumerate(URIS):

    print(
        f"Connecting Drone {i + 1}: {uri}"
    )

    cf = Crazyflie(
        rw_cache="./cache"
    )

    scf = SyncCrazyflie(
        uri,
        cf=cf
    )

    scf.open_link()

    cfs.append(cf)
    connections.append(scf)

    print(
        f"Drone {i + 1} connected!"
    )


print()
print("================================")
print("All 5 Crazyflies connected!")
print("================================")


time.sleep(3)


# --------------------------------------------------
# Close all connections
# --------------------------------------------------

for i, scf in enumerate(connections):

    print(
        f"Disconnecting Drone {i + 1}"
    )

    scf.close_link()


print("All drones disconnected.")
