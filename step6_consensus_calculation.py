import time
import numpy as np
import cflib.crtp

from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.log import LogConfig


# ============================================================
# PARAMETERS
# ============================================================

NUM_DRONES = 5

K_CONSENSUS = 0.2

URIS = [
    "udp://127.0.0.1:19850",
    "udp://127.0.0.1:19851",
    "udp://127.0.0.1:19852",
    "udp://127.0.0.1:19853",
    "udp://127.0.0.1:19854"
]


# ============================================================
# COMMUNICATION GRAPH
# ============================================================

A = np.array([
    [0, 1, 0, 0, 1],
    [1, 0, 1, 0, 0],
    [0, 1, 0, 1, 0],
    [0, 0, 1, 0, 1],
    [1, 0, 0, 1, 0]
], dtype=float)


# ============================================================
# VELOCITY VALUES
#
# For this learning step we use example velocities.
# The next step will replace these with measured velocities.
# ============================================================

velocities = np.array([
    [1.0, 0.0, 0.0],
    [0.5, 0.0, 0.0],
    [0.2, 0.0, 0.0],
    [0.8, 0.0, 0.0],
    [0.0, 0.0, 0.0]
])


# ============================================================
# CONSENSUS CALCULATION
# ============================================================

def calculate_consensus(i):

    u_consensus = np.zeros(3)

    for j in range(NUM_DRONES):

        if A[i, j] == 1:

            difference = (
                velocities[j]
                -
                velocities[i]
            )

            u_consensus += (
                A[i, j] * difference
            )

    u_consensus *= K_CONSENSUS

    return u_consensus


# ============================================================
# PRINT CALCULATIONS
# ============================================================

print()
print("========================================")
print("CONSENSUS CALCULATION")
print("========================================")


for i in range(NUM_DRONES):

    u = calculate_consensus(i)

    print()
    print(f"Drone {i + 1}")

    print(
        "Velocity =",
        velocities[i]
    )

    print(
        "Consensus control =",
        u
    )


# ============================================================
# MATRIX FORM
# ============================================================

D = np.diag(
    np.sum(A, axis=1)
)

L = D - A


print()
print("========================================")
print("GRAPH MATRICES")
print("========================================")

print()
print("Adjacency matrix A:")
print(A)

print()
print("Degree matrix D:")
print(D)

print()
print("Laplacian matrix L:")
print(L)


# ============================================================
# END
# ============================================================

print()
print("Consensus calculation complete.")
