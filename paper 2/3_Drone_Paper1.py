import numpy as np
import matplotlib.pyplot as plt

dt = 0.01
T = 20.0

ubar = 3.0
lambda1 = 0.5
lambda2 = 0.5
desired_distance = 5.0

q = np.array([
    [-10.0, 14.0],
    [-7.0, -9.0],
    [20.0, 20.0]
])

p = np.zeros((3, 2))

neighbors = [[1, 2], [0, 2], [0, 1]]


def sigma1(x):
    return x / np.sqrt(1 + x**2)


def sigma2(v):
    return v / np.sqrt(1 + np.dot(v, v))


def control(i):
    formation = np.zeros(2)

    for j in neighbors[i]:
        r = q[j] - q[i]
        d = np.linalg.norm(r)
        phi = d - desired_distance
        formation += sigma1(phi) * r / d

    formation *= ubar * lambda1 / len(neighbors[i])
    damping = -ubar * lambda2 * sigma2(p[i])

    return formation + damping


steps = int(T / dt)
trajectory = np.zeros((steps, 3, 2))
distances = np.zeros((steps, 3))

for k in range(steps):
    trajectory[k] = q

    distances[k] = [
        np.linalg.norm(q[0] - q[1]),
        np.linalg.norm(q[1] - q[2]),
        np.linalg.norm(q[2] - q[0])
    ]

    u = np.array([control(i) for i in range(3)])

    if k == 0:
        for i in range(3):
            print(f"Drone {i+1} control = {u[i]}")

    # Double-integrator dynamics
    p += u * dt
    q += p * dt

time = np.arange(steps) * dt

# Trajectories
plt.figure(figsize=(8, 8))

for i in range(3):
    plt.plot(
        trajectory[:, i, 0],
        trajectory[:, i, 1],
        label=f"Drone {i+1}"
    )
    plt.scatter(*trajectory[0, i], marker="o")
    plt.scatter(*trajectory[-1, i], marker="x", s=100)

plt.xlabel("x position (m)")
plt.ylabel("y position (m)")
plt.title("3-Drone Formation Control")
plt.grid()
plt.axis("equal")
plt.legend()
plt.show()

# Distance convergence
plt.figure(figsize=(8, 5))

for i, label in enumerate(["d12", "d23", "d31"]):
    plt.plot(time, distances[:, i], label=label)

plt.axhline(
    desired_distance,
    linestyle="--",
    label="Desired distance = 5 m"
)

plt.xlabel("Time (s)")
plt.ylabel("Distance (m)")
plt.title("Distance Convergence")
plt.grid()
plt.legend()
plt.show()