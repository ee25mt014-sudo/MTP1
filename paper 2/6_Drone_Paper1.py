import numpy as np
import matplotlib.pyplot as plt

dt = 0.01
T = 100.0

ubar = 10.0
lambda1 = 0.5
lambda2 = 0.5
a = 5.0

q = np.array([
    [-30, 5], [-20, -5], [-10, 7],
    [0, -7], [10, 9], [20, -9]
], dtype=float)

p = np.zeros((6, 2))

edges = [
    (0,1,a), (0,2,a), (0,4,np.sqrt(3)*a),
    (1,2,a), (1,3,a), (1,4,a), (1,5,np.sqrt(3)*a),
    (2,3,np.sqrt(3)*a), (2,4,a), (2,5,a),
    (3,4,a), (4,5,a)
]

neighbors = [[] for _ in range(6)]

for i, j, d in edges:
    neighbors[i].append((j, d))
    neighbors[j].append((i, d))


def sigma1(x):
    return x / np.sqrt(1 + x**2)


def sigma2(v):
    return v / np.sqrt(1 + np.dot(v, v))


def control(i):
    formation = np.zeros(2)

    for j, d_des in neighbors[i]:
        r = q[j] - q[i]
        d = np.linalg.norm(r)
        formation += sigma1(d - d_des) * r / d

    formation *= ubar * lambda1 / len(neighbors[i])
    damping = -ubar * lambda2 * sigma2(p[i])

    return formation + damping


steps = int(T / dt)
trajectory = np.zeros((steps, 6, 2))
distances = np.zeros((steps, len(edges)))
controls = np.zeros((steps, 6))

for k in range(steps):
    trajectory[k] = q

    for n, (i, j, _) in enumerate(edges):
        distances[k, n] = np.linalg.norm(q[i] - q[j])

    u = np.array([control(i) for i in range(6)])
    controls[k] = np.linalg.norm(u, axis=1)

    if k == 0:
        for i in range(6):
            print(f"Drone {i+1}: u=({u[i,0]:.4f}, {u[i,1]:.4f})")

    # Double-integrator dynamics
    p += u * dt
    q += p * dt

time = np.arange(steps) * dt


# Trajectories
plt.figure(figsize=(9, 8))

for i in range(6):
    plt.plot(
        trajectory[:, i, 0],
        trajectory[:, i, 1],
        label=f"Drone {i+1}"
    )
    plt.scatter(*trajectory[0, i], marker="o")
    plt.scatter(*trajectory[-1, i], marker="x", s=100)

plt.xlabel("x position (m)")
plt.ylabel("y position (m)")
plt.title("6-Drone Formation Stabilization")
plt.grid()
plt.axis("equal")
plt.legend()
plt.show()


# Distance convergence
plt.figure(figsize=(10, 6))

for k, (i, j, _) in enumerate(edges):
    plt.plot(time, distances[:, k], label=f"d{i+1}{j+1}")

plt.axhline(a, linestyle="--", label="Desired distance = a")
plt.axhline(
    np.sqrt(3) * a,
    linestyle=":",
    label="Desired distance = sqrt(3)a"
)

plt.xlabel("Time (s)")
plt.ylabel("Distance (m)")
plt.title("Formation Distance Convergence")
plt.grid()
plt.legend(ncol=2)
plt.show()


# Control magnitude
plt.figure(figsize=(10, 6))

for i in range(6):
    plt.plot(time, controls[:, i], label=f"Drone {i+1}")

plt.axhline(ubar, linestyle="--", label="Control bound")
plt.xlabel("Time (s)")
plt.ylabel("Control magnitude")
plt.title("Control Magnitude")
plt.grid()
plt.legend()
plt.show()


print("\nFinal positions:")
for i in range(6):
    print(f"Drone {i+1}: ({q[i,0]:.3f}, {q[i,1]:.3f})")

print("\nFinal formation distances:")
for i, j, d_des in edges:
    d = np.linalg.norm(q[i] - q[j])
    print(f"d{i+1}{j+1} = {d:.3f} m (desired = {d_des:.3f} m)")

print("\nMaximum control magnitude:")
print(np.max(controls))