#!/usr/bin/env python3
"""
Automatica 141 (2022), 110215 — reproduction-oriented simulator.

Paper:
C. Viel, M. Kieffer, H. Piet-Lahanier, S. Bertrand,
"Distributed event-triggered formation control for multi-agent systems
in presence of packet losses", Automatica 141 (2022), 110215.

Implementation scope
--------------------
This version implements the Section 6 six-ship example with:
* the published Cybership II inertia, Coriolis and linear damping matrices;
* the six-agent cyclic/opposite-neighbor formation weights;
* the distributed computed-torque law (13)-(19);
* the Section 6 constant-velocity neighbor estimator (63)-(64);
* Bernoulli packet losses and piggybacked implicit acknowledgements;
* the conditional latest-successful-packet probabilities (43)-(49);
* the finite estimator bank, conditional packet hypotheses, and A8-A9 residual
  moment caps used in (39), (51), and Appendix B;
* the CTC structure in (54), including its stated constants;
* Fig. 2-, Fig. 3- and Fig. 4-style plots, plus CSV data.

Reproduction limitations
------------------------
The paper does not provide the original source code, the complete initial
coordinate set, or the target hexagon's absolute scale. These are configured
below as transparent assumptions. The κ-limited residual moments are evaluated from the simulator's stored
broadcast history and clipped by the A8-A9 bounds. This is a simulation-time
evaluation of the omitted hypotheses; an embedded distributed implementation
would maintain those residual moments recursively. The paper also does not
publish the original initial coordinates or target scale. Therefore this is a
transparent, close implementation of the Section 6 method, not a bit-for-bit
reproduction of the authors' private simulation.

Install:
    pip install numpy matplotlib

Run:
    python automatica_reproduction.py
    python automatica_reproduction.py --mc 50   # paper's 50-run Fig. 2 averaging
"""

from __future__ import annotations
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# --------------------------- Published parameters ------------------------- #
N = 6
DT = 0.01
T_END = 4.0
N_STEPS = int(round(T_END / DT))

KP = 2.0
KG = 20.0
KM_BOUND = 33.8
KC_BOUND = 43.96
KS = 1.0 + 6.0 * (KM_BOUND + 1.0)  # Section 6: ks = 1 + 6(kM + 1)
B_I = 1.0 / KG
ETA = 100.0
E_MAX = 20.0
QDOT_MAX = 2.0
QDDOT_MAX = 1.0
KAPPA_DEFAULT = 6

# Cybership II model, Kyrkjebø et al. (2007), Appendix B.
M_BODY = np.array([[25.8, 0.0, 0.0],
                   [0.0, 33.8, 1.0115],
                   [0.0, 1.0115, 2.76]], dtype=float)
D_BODY = np.array([[0.72, 0.0, 0.0],
                   [0.0, 0.86, -0.11],
                   [0.0, -0.11, -0.50]], dtype=float)


def formation_weights() -> np.ndarray:
    """m_i,i±1=0.185, m_i,i+3=0.0926 (indices modulo six)."""
    w = np.zeros((N, N), dtype=float)
    for i in range(N):
        w[i, (i + 1) % N] = 0.185
        w[i, (i - 1) % N] = 0.185
        w[i, (i + 3) % N] = 0.0926
    return w


W = formation_weights()
ALPHA = W.sum(axis=1)
ALPHA_M = float(ALPHA.max())
M_MIN = float(W[W > 0].min())
M_MAX = float(W.max())

# The article specifies a regular hexagon but not its absolute length.
# This radius is therefore an explicit modeling assumption.
TARGET_RADIUS = 2.0
THETA = np.arange(N) * (2.0 * np.pi / N)
Q_TARGET = np.column_stack((TARGET_RADIUS * np.cos(THETA),
                            TARGET_RADIUS * np.sin(THETA),
                            np.zeros(N)))
R_TARGET = Q_TARGET[:, None, :] - Q_TARGET[None, :, :]


def wrap_angle(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def rotation(psi: float) -> np.ndarray:
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0],
                     [s,  c, 0.0],
                     [0.0, 0.0, 1.0]])


def coriolis_body(nu: np.ndarray) -> np.ndarray:
    u, v, r = nu
    return np.array([
        [0.0, 0.0, -33.8 * v - 1.0115 * r],
        [0.0, 0.0,  25.8 * u],
        [33.8 * v + 1.0115 * r, -25.8 * u, 0.0]
    ])


def generalized_ship_matrices(q: np.ndarray, qdot: np.ndarray):
    """
    Transform the body-frame model to q=[x,y,psi] generalized coordinates.

    J(q) maps nu=[u,v,r] to qdot. The transformed model is:
      Mq qdd + Cq qdot + Dq qdot = tau_q + d_q.
    """
    psi = float(q[2])
    r = float(qdot[2])
    J = rotation(psi)
    Jinv = J.T
    Jdot = np.array([
        [-np.sin(psi) * r, -np.cos(psi) * r, 0.0],
        [ np.cos(psi) * r, -np.sin(psi) * r, 0.0],
        [0.0, 0.0, 0.0]
    ])
    Cb = coriolis_body(Jinv @ qdot)
    Mq = Jinv.T @ M_BODY @ Jinv
    Cq = Jinv.T @ (Cb - M_BODY @ Jinv @ Jdot) @ Jinv
    Dq = Jinv.T @ D_BODY @ Jinv
    return Mq, Cq, Dq, J


def initial_configuration() -> np.ndarray:
    """
    Perturbed hexagonal start configuration.

    The source paper says "starting from some initial configuration" but does
    not tabulate the initial six coordinates. This explicit offset is used so
    the script is deterministic and users can substitute measured coordinates.
    """
    q = Q_TARGET.copy()
    q[:, :2] *= 1.65
    q[:, 0] += np.array([-0.8, 0.4, 0.7, -0.5, 0.6, -0.3])
    q[:, 1] += np.array([0.5, -0.6, 0.3, 0.8, -0.4, -0.5])
    q[:, 2] = np.array([0.15, -0.35, 0.25, -0.20, 0.30, -0.10])
    return q


def formation_potential(q: np.ndarray) -> float:
    # P(q)=1/2 sum_i sum_j m_ij ||r_ij-r*_ij||^2.
    total = 0.0
    for i in range(N):
        for j in range(N):
            if W[i, j] <= 0.0:
                continue
            e = q[i] - q[j] - R_TARGET[i, j]
            e = e.copy()
            e[2] = wrap_angle(e[2])
            total += 0.5 * W[i, j] * float(e @ e)
    return total


@dataclass
class PacketState:
    seq: int
    time: float
    q: np.ndarray
    qdot: np.ndarray


@dataclass
class RunResult:
    times: np.ndarray
    q: np.ndarray
    potential: np.ndarray
    events: list[list[float]]
    message_count: int
    communication_ratio: float


def conditional_latest_packet_probabilities(
    current_seq: int, ack_seq: int, ack_source_count: int, packet_loss: float
) -> dict[int, float]:
    """
    Conditional probabilities from Section 4.4, (43)-(49).

    ack_seq is the latest source-i packet known to have reached receiver j.
    ack_source_count is the number of source-i packets sent when receiver j
    generated the reverse packet carrying that acknowledgement.
    """
    k = int(current_seq)
    if k <= 0:
        return {0: 1.0}
    a = int(np.clip(ack_seq, 0, k))
    c = int(np.clip(ack_source_count, a, k))
    pi = float(packet_loss)
    probs: dict[int, float] = {}

    # Probability that the latest successful source packet is the acknowledged
    # one (or the common initial estimate if a=0), and every later packet so far
    # has been lost.
    anchor = a if a > 0 else 0
    probs[anchor] = pi ** (k - c) if a > 0 else pi ** k

    # Newer packets sent after the reverse packet are unobserved hypotheses.
    for ell in range(c + 1, k + 1):
        probs[ell] = (1.0 - pi) * (pi ** (k - ell))

    # Numerical guard.
    total = sum(probs.values())
    if total <= 0.0:
        return {0: 1.0}
    for key in list(probs):
        probs[key] /= total
    return probs


def estimate_error_moments(
    source: int,
    receiver: int,
    t: float,
    q: np.ndarray,
    qdot: np.ndarray,
    histories: list[list[PacketState]],
    ack_seq: np.ndarray,
    ack_count: np.ndarray,
    pi: float,
    kappa: int,
    implicit_ack: bool,
):
    """
    Conditional estimation-error moments used by CTC (54).

    The latest κ packet hypotheses are retained explicitly. For older
    hypotheses, the simulator evaluates the corresponding residual moments
    from the recorded broadcast history and clips them with the A8-A9 bounds
    appearing in (39), (51), and Appendix B. This avoids replacing the paper's
    recursive residual terms with the much looser static worst-case bound.
    In a distributed embedded implementation these four residual moments would
    be maintained recursively; the full trace is retained here for validation.
    """
    k = len(histories[source]) - 1
    if implicit_ack:
        a = int(ack_seq[source, receiver])
        c = int(ack_count[source, receiver])
    else:
        a, c = 0, 0

    probs = conditional_latest_packet_probabilities(k, a, c, pi)
    ell_min = max(0, k - int(kappa) + 1) if k > kappa else 0
    retained = np.zeros(4, dtype=float)
    old = np.zeros(4, dtype=float)
    retained_mass = 0.0
    hist = histories[source]

    for ell, probability in probs.items():
        if probability <= 0.0:
            continue
        pkt = hist[ell]
        age = max(0.0, t - pkt.time)
        qhat = pkt.q + pkt.qdot * age
        err_q = qhat - q[source]
        err_q[2] = wrap_angle(err_q[2])
        err_v = pkt.qdot - qdot[source]
        nq2 = float(err_q @ err_q)
        nv2 = float(err_v @ err_v)
        term = probability * np.array([nq2, nv2, nq2*nq2, nv2*nv2])
        if ell >= ell_min:
            retained += term
            retained_mass += probability
        else:
            old += term

    if k <= kappa:
        return (*retained.tolist(), 0.0)

    sigma = max(0.0, 1.0 - retained_mass)
    caps = np.array([
        sigma * E_MAX**2,
        sigma * 4.0 * QDOT_MAX**2,
        sigma * E_MAX**4,
        sigma * 16.0 * QDOT_MAX**4
    ])
    moments = retained + np.minimum(old, caps)
    return (*moments.tolist(), sigma)

def local_neighbor_estimates(t: float, q: np.ndarray, qdot: np.ndarray,
                             rx_q: np.ndarray, rx_qdot: np.ndarray,
                             rx_time: np.ndarray):
    """Section 6 estimator (63)-(64): constant-velocity extrapolation."""
    qhat = np.empty((N, N, 3), dtype=float)
    qdhat = np.empty((N, N, 3), dtype=float)
    for receiver in range(N):
        for source in range(N):
            if receiver == source:
                qhat[receiver, source] = q[source]
                qdhat[receiver, source] = qdot[source]
            else:
                age = max(0.0, t - rx_time[receiver, source])
                qhat[receiver, source] = rx_q[receiver, source] + rx_qdot[receiver, source] * age
                qhat[receiver, source, 2] = wrap_angle(qhat[receiver, source, 2])
                qdhat[receiver, source] = rx_qdot[receiver, source]
    return qhat, qdhat


def distributed_control(q: np.ndarray, qdot: np.ndarray,
                        qhat: np.ndarray, qdhat: np.ndarray):
    """
    Distributed computed-torque controller (13)-(19), static target formation.

    gbar_i = sum_j m_ij (q_i-qhat_ij-r*_ij)
    gbar_dot_i = sum_j m_ij (qdot_i-qhatdot_ij)
    sbar_i = qdot_i + kp*gbar_i
    pbar_i = kp*gbar_i, pbar_dot_i=kp*gbar_dot_i
    ui = -ks*sbar_i -kg*gbar_i - Yi(q,qdot,pbar_dot,pbar)*theta.
    """
    tau = np.zeros((N, 3))
    gbar_all = np.zeros((N, 3))
    gdbar_all = np.zeros((N, 3))
    sbar_all = np.zeros((N, 3))
    for i in range(N):
        gbar = np.zeros(3)
        gdbar = np.zeros(3)
        for j in range(N):
            mij = W[i, j]
            if mij == 0.0:
                continue
            er = q[i] - qhat[i, j] - R_TARGET[i, j]
            er = er.copy()
            er[2] = wrap_angle(er[2])
            gbar += mij * er
            gdbar += mij * (qdot[i] - qdhat[i, j])

        sbar = qdot[i] + KP * gbar
        pbar = KP * gbar
        pbar_dot = KP * gdbar
        Mq, Cq, _, _ = generalized_ship_matrices(q[i], qdot[i])
        tau[i] = (-KS * sbar - KG * gbar
                  - Mq @ pbar_dot - Cq @ pbar)

        gbar_all[i] = gbar
        gdbar_all[i] = gdbar
        sbar_all[i] = sbar
    return tau, gbar_all, gdbar_all, sbar_all, qdhat


def ctc_value(i: int, t: float, q: np.ndarray, qdot: np.ndarray,
              qhat: np.ndarray, qdhat: np.ndarray,
              histories: list[list[PacketState]],
              ack_seq: np.ndarray, ack_count: np.ndarray,
              pi: float, kappa: int, implicit_ack: bool):
    """
    Evaluate the communication triggering condition (54).

    ke = ks*kp^2 + kg*kp + ks/b_i.
    CTC: alpha_M * sum_j m_ij [ke E||e||² + kp*kM E||edot||²
         + kp*kC²(2 E||e||² ||qhatdot_ij||² + E||e||⁴ + E||edot||⁴)]
         + kg*b_i ||qdot_i-qdot*_i||²
       >= ks||sbar_i||² + kp*kg||gbar_i||² + eta/kg.
    """
    gbar = np.zeros(3)
    gdbar = np.zeros(3)
    for j in range(N):
        if W[i, j] == 0.0:
            continue
        er = q[i] - qhat[i, j] - R_TARGET[i, j]
        er = er.copy()
        er[2] = wrap_angle(er[2])
        gbar += W[i, j] * er
        gdbar += W[i, j] * (qdot[i] - qdhat[i, j])

    sbar = qdot[i] + KP * gbar
    ke = KS * KP ** 2 + KG * KP + KS / B_I
    sum_terms = 0.0
    for j in range(N):
        mij = W[i, j]
        if mij <= 0.0:
            continue
        e2, ev2, e4, ev4, _ = estimate_error_moments(
            i, j, t, q, qdot, histories, ack_seq, ack_count,
            pi, kappa, implicit_ack
        )
        qhatdot_norm2 = float(qdhat[i, j] @ qdhat[i, j])
        sum_terms += mij * (
            ke * e2
            + KP * KM_BOUND * ev2
            + KP * (KC_BOUND ** 2) * (2.0 * e2 * qhatdot_norm2 + e4 + ev4)
        )

    lhs = ALPHA_M * sum_terms + KG * B_I * float(qdot[i] @ qdot[i])
    rhs = (KS * float(sbar @ sbar)
           + KP * KG * float(gbar @ gbar)
           + ETA / KG)
    return lhs >= rhs, lhs, rhs



class LiveDashboard:
    """Interactive Matplotlib dashboard refreshed while the solver runs."""
    def __init__(self, output_path: Path, refresh_every: int = 5):
        self.output_path = output_path
        self.refresh_every = max(1, int(refresh_every))
        plt.ion()
        self.fig, self.axes = plt.subplots(1, 3, figsize=(15, 4.8))
        self.fig.canvas.manager.set_window_title("Automatica 2022 — live simulation")
        self.ax_xy, self.ax_p, self.ax_comm = self.axes

        self.ship_lines = []
        for i in range(N):
            (line,) = self.ax_xy.plot([], [], lw=1.7, label=f"Agent {i+1}")
            self.ship_lines.append(line)
        closed_target = np.vstack((Q_TARGET[:, :2], Q_TARGET[0, :2]))
        self.ax_xy.plot(closed_target[:, 0], closed_target[:, 1], "k--", lw=1.2, label="Target")
        self.ax_xy.set_title("Live ship trajectories")
        self.ax_xy.set_xlabel("x")
        self.ax_xy.set_ylabel("y")
        self.ax_xy.set_aspect("equal", adjustable="datalim")
        self.ax_xy.grid(True, alpha=0.3)
        self.ax_xy.legend(fontsize=8, ncol=2)

        (self.p_line,) = self.ax_p.plot([], [], lw=1.8)
        self.ax_p.set_title("Formation potential")
        self.ax_p.set_xlabel("Time (s)")
        self.ax_p.set_ylabel("P(q,t)")
        self.ax_p.set_xlim(0.0, T_END)
        self.ax_p.grid(True, alpha=0.3)

        self.comm_points = []
        for i in range(N):
            (pts,) = self.ax_comm.plot([], [], linestyle="None", marker="o", markersize=3.5, label=f"A{i+1}")
            self.comm_points.append(pts)
        self.ax_comm.set_title("Communication events")
        self.ax_comm.set_xlabel("Time (s)")
        self.ax_comm.set_ylabel("Agent")
        self.ax_comm.set_xlim(0.0, T_END)
        self.ax_comm.set_ylim(0.5, N + 0.5)
        self.ax_comm.set_yticks(range(1, N + 1))
        self.ax_comm.grid(True, alpha=0.3)
        self.ax_comm.legend(fontsize=7, ncol=3, loc="upper right")

        self.status = self.fig.suptitle("Initializing simulation…")
        self.fig.tight_layout(rect=(0, 0, 1, 0.93))
        self.fig.show()
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        plt.pause(0.05)

    def update(self, step: int, times: np.ndarray, q_log: np.ndarray,
               p_log: np.ndarray, event_times: list[list[float]], force: bool = False):
        if not force and step % self.refresh_every != 0:
            return
        for i, line in enumerate(self.ship_lines):
            line.set_data(q_log[:step+1, i, 0], q_log[:step+1, i, 1])
        self.ax_xy.relim()
        self.ax_xy.autoscale_view()
        self.p_line.set_data(times[:step+1], p_log[:step+1])
        self.ax_p.relim()
        self.ax_p.autoscale_view(scalex=False, scaley=True)
        for i, pts in enumerate(self.comm_points):
            ev = event_times[i]
            pts.set_data(ev, np.full(len(ev), i+1))
        now = times[step]
        self.status.set_text(
            f"Automatica 2022 Section 6 — live | t = {now:.2f}/{T_END:.2f} s | "
            f"messages = {sum(len(v) for v in event_times)}"
        )
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        plt.pause(0.001)

    def finish(self, times: np.ndarray, q_log: np.ndarray, p_log: np.ndarray,
               event_times: list[list[float]]):
        self.update(len(times)-1, times, q_log, p_log, event_times, force=True)
        self.fig.savefig(self.output_path, dpi=220, bbox_inches="tight")
        self.status.set_text(self.status.get_text() + " | complete — close window to exit")
        self.fig.canvas.draw_idle()
        plt.ioff()
        plt.show()

def simulate(pi: float = 0.2, dmax: float = 200.0, kappa: int = 6,
             implicit_ack: bool = True, seed: int = 1,
             event_trigger: bool = True, live_dashboard: LiveDashboard | None = None) -> RunResult:
    rng = np.random.default_rng(seed)
    q = initial_configuration()
    qdot = np.zeros((N, 3))

    # Each receiver's latest successfully received broadcast of each source.
    rx_q = np.repeat(q[None, :, :], N, axis=0)
    rx_qdot = np.zeros((N, N, 3))
    rx_time = np.zeros((N, N), dtype=float)
    rx_seq = np.zeros((N, N), dtype=int)  # rx_seq[receiver, source]

    # Sender i's knowledge of what receiver j has received from i.
    ack_seq = np.zeros((N, N), dtype=int)    # ack_seq[source, receiver]
    ack_count = np.zeros((N, N), dtype=int)  # source packets sent at ACK-generation time
    histories: list[list[PacketState]] = []
    for i in range(N):
        # Packet index zero denotes the common initial estimate.
        histories.append([PacketState(0, 0.0, q[i].copy(), np.zeros(3))])

    event_times: list[list[float]] = [[] for _ in range(N)]
    q_log = np.zeros((N_STEPS + 1, N, 3))
    p_log = np.zeros(N_STEPS + 1)
    t_log = np.arange(N_STEPS + 1) * DT
    q_log[0] = q
    p_log[0] = formation_potential(q)
    if live_dashboard is not None:
        live_dashboard.update(0, t_log, q_log, p_log, event_times, force=True)

    for k in range(N_STEPS):
        t = k * DT
        qhat, qdhat = local_neighbor_estimates(t, q, qdot, rx_q, rx_qdot, rx_time)

        tau, gbar, gdbar, sbar, _ = distributed_control(q, qdot, qhat, qdhat)

        # Integrate the six nonlinear ship models for one sample interval.
        q_next = q.copy()
        qdot_next = qdot.copy()
        for i in range(N):
            Mq, Cq, Dq, J = generalized_ship_matrices(q[i], qdot[i])
            d_body = rng.uniform(-dmax / np.sqrt(3.0),
                                 dmax / np.sqrt(3.0), size=3)
            d_generalized = J @ d_body
            qdd = np.linalg.solve(Mq, tau[i] - Cq @ qdot[i]
                                  - Dq @ qdot[i] + d_generalized)
            # Semi-implicit Euler, matching the fixed-step Section 6 setup.
            qdot_next[i] = qdot[i] + DT * qdd
            speed = float(np.linalg.norm(qdot_next[i]))
            if speed > QDOT_MAX:
                qdot_next[i] *= QDOT_MAX / speed
            q_next[i] = q[i] + DT * qdot_next[i]
            q_next[i, 2] = wrap_angle(q_next[i, 2])

        q, qdot = q_next, qdot_next
        t_sample = (k + 1) * DT

        # Evaluate every CTC at the same sampled instant before delivering any
        # packet generated in this sample (simultaneous broadcasts).
        should_send = np.zeros(N, dtype=bool)
        for i in range(N):
            if event_trigger:
                trigger, _, _ = ctc_value(
                    i, t_sample, q, qdot, qhat, qdhat,
                    histories, ack_seq, ack_count, pi, kappa, implicit_ack
                )
                should_send[i] = trigger
            else:
                should_send[i] = True

        # Snapshot counters ensure that simultaneous reverse broadcasts do not
        # acknowledge packets that are only generated in the current sample.
        sent_counts_before = np.array([len(histories[i]) - 1 for i in range(N)])
        # All packets generated at this sample carry the acknowledgement
        # snapshot that existed before this sample's simultaneous deliveries.
        ack_payload_snapshot = rx_seq.copy()
        new_packets = {}
        for i in range(N):
            if should_send[i]:
                seq = len(histories[i])
                pkt = PacketState(seq, t_sample, q[i].copy(), qdot[i].copy())
                histories[i].append(pkt)
                event_times[i].append(t_sample)
                new_packets[i] = pkt

        # Deliver each broadcast independently over each one-hop link.
        for source, pkt in new_packets.items():
            for receiver in range(N):
                if W[source, receiver] <= 0.0:
                    continue
                delivered = rng.random() >= pi
                if not delivered:
                    continue

                # (i) Receiver gets source state: Eq. (20), followed by (63)-(64).
                rx_q[receiver, source] = pkt.q.copy()
                rx_qdot[receiver, source] = pkt.qdot.copy()
                rx_time[receiver, source] = t_sample
                rx_seq[receiver, source] = pkt.seq

                # (ii) The packet carries the last source-receiver message index
                # known at the sender. The receiver uses it as implicit ACK for
                # its own outgoing packets, as described in Sections 2.2/4.4.
                if implicit_ack:
                    ack_seq[receiver, source] = int(ack_payload_snapshot[source, receiver])
                    ack_count[receiver, source] = int(sent_counts_before[receiver])

        q_log[k + 1] = q
        p_log[k + 1] = formation_potential(q)
        if live_dashboard is not None:
            live_dashboard.update(k + 1, t_log, q_log, p_log, event_times)

    message_count = int(sum(len(ev) for ev in event_times))
    all_sample_messages = N * N_STEPS
    return RunResult(t_log, q_log, p_log, event_times,
                     message_count, message_count / all_sample_messages)


def save_csv(path: Path, header: list[str], rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def figure2(outdir: Path, mc: int, base_seed: int):
    d_values = np.arange(0.0, 501.0, 100.0)
    pi_values = [0.1, 0.2, 0.3]
    p_mean = np.zeros((len(pi_values), len(d_values)))
    r_mean = np.zeros_like(p_mean)
    p_std = np.zeros_like(p_mean)
    r_std = np.zeros_like(p_mean)
    rows = []

    for ip, pi in enumerate(pi_values):
        for idm, dmax in enumerate(d_values):
            ps, rs = [], []
            for rep in range(mc):
                result = simulate(pi=pi, dmax=float(dmax), kappa=6,
                                  implicit_ack=True, seed=base_seed + 10000*ip + 100*idm + rep)
                ps.append(result.potential[-1])
                rs.append(result.communication_ratio)
            p_mean[ip, idm], p_std[ip, idm] = np.mean(ps), np.std(ps, ddof=0)
            r_mean[ip, idm], r_std[ip, idm] = np.mean(rs), np.std(rs, ddof=0)
            rows.append([pi, dmax, mc, p_mean[ip, idm], p_std[ip, idm],
                         r_mean[ip, idm], r_std[ip, idm]])

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ip, pi in enumerate(pi_values):
        axes[0].plot(d_values, p_mean[ip], marker="o", label=fr"$\pi={pi}$")
        axes[1].plot(d_values, 100.0*r_mean[ip], marker="o", label=fr"$\pi={pi}$")
    axes[0].set_xlabel(r"Disturbance bound $D_{max}$")
    axes[0].set_ylabel(r"Terminal potential $P(q,T)$")
    axes[0].set_title("Formation error")
    axes[1].set_xlabel(r"Disturbance bound $D_{max}$")
    axes[1].set_ylabel(r"Communication ratio $R_{com}$ (%)")
    axes[1].set_title("Communication usage")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle(fr"Section 6 reproduction — $\eta={ETA}$, $\kappa=6$, {mc} runs")
    fig.tight_layout()
    fig.savefig(outdir / "figure2_reproduction.png", dpi=220)
    plt.close(fig)
    save_csv(outdir / "figure2_data.csv",
             ["packet_loss_pi", "Dmax", "MC_runs", "P_T_mean", "P_T_std",
              "Rcom_mean", "Rcom_std"], rows)


def figure3(outdir: Path, base_seed: int):
    no_ack = simulate(pi=0.2, dmax=200.0, kappa=6, implicit_ack=False,
                     seed=base_seed + 200000)
    with_ack = simulate(pi=0.2, dmax=200.0, kappa=6, implicit_ack=True,
                        seed=base_seed + 200000)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    for i in range(N):
        axes[0, 0].plot(no_ack.q[:, i, 0], no_ack.q[:, i, 1], lw=1.5,
                        label=f"Agent {i+1}")
        axes[0, 1].plot(with_ack.q[:, i, 0], with_ack.q[:, i, 1], lw=1.5,
                        label=f"Agent {i+1}")

    closed = np.vstack((Q_TARGET[:, :2], Q_TARGET[0, :2]))
    for ax in axes[0]:
        ax.plot(closed[:, 0], closed[:, 1], "k--", lw=1.0, label="Target")
        ax.set_xlabel("$x$")
        ax.set_ylabel("$y$")
        ax.grid(True, alpha=0.25)
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(fontsize=8, ncol=2)
    axes[0, 0].set_title(f"Without implicit acknowledgement, "
                         f"$R_{{com}}={100*no_ack.communication_ratio:.2f}\\%$")
    axes[0, 1].set_title(f"With implicit acknowledgement, "
                         f"$R_{{com}}={100*with_ack.communication_ratio:.2f}\\%$")

    for ax, result, title in [
        (axes[1, 0], no_ack, "Without implicit acknowledgement"),
        (axes[1, 1], with_ack, "With implicit acknowledgement")
    ]:
        for i, events in enumerate(result.events):
            ax.scatter(events, np.full(len(events), i+1), s=10)
        ax.set_yticks(range(1, N+1))
        ax.set_ylabel("Agent")
        ax.set_xlabel("Time (s)")
        ax.set_xlim(0.0, T_END)
        ax.set_title(title + " — communication events")
        ax.grid(True, alpha=0.25)

    fig.suptitle(r"Section 6 comparison: $\pi=0.2$, $D_{max}=200$")
    fig.tight_layout()
    fig.savefig(outdir / "figure3_reproduction.png", dpi=220)
    plt.close(fig)

    save_csv(outdir / "figure3_no_ack_events.csv",
             ["agent", "event_time_s"],
             [[i+1, t] for i, ev in enumerate(no_ack.events) for t in ev])
    save_csv(outdir / "figure3_with_ack_events.csv",
             ["agent", "event_time_s"],
             [[i+1, t] for i, ev in enumerate(with_ack.events) for t in ev])


def figure4(outdir: Path, mc: int, base_seed: int):
    kappas = list(range(2, 11))
    means, stds = [], []
    rows = []
    for kappa in kappas:
        ratios = []
        for rep in range(mc):
            result = simulate(pi=0.2, dmax=100.0, kappa=kappa,
                              implicit_ack=True,
                              seed=base_seed + 300000 + 100*kappa + rep)
            ratios.append(result.communication_ratio)
        mean, std = float(np.mean(ratios)), float(np.std(ratios))
        means.append(mean)
        stds.append(std)
        rows.append([kappa, mc, mean, std])

    fig, ax = plt.subplots(figsize=(6.5, 4.3))
    ax.plot(kappas, np.asarray(means)*100.0, marker="o")
    ax.set_xlabel(r"Number of estimators $\kappa$")
    ax.set_ylabel(r"Communication ratio $R_{com}$ (%)")
    ax.set_title(r"Influence of estimator count ($\eta=100$, $\pi=0.2$, $D_{max}=100$)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(outdir / "figure4_reproduction.png", dpi=220)
    plt.close(fig)
    save_csv(outdir / "figure4_data.csv",
             ["kappa", "MC_runs", "Rcom_mean", "Rcom_std"], rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mc", type=int, default=2,
                        help="Monte Carlo realizations for Figs. 2 and 4 (default: 2; paper uses 50).")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, default=Path("."))
    parser.add_argument("--live", action="store_true",
                        help="show an interactive graph that updates during the simulation")
    parser.add_argument("--pi", type=float, default=0.2, help="packet-loss probability for live mode")
    parser.add_argument("--dmax", type=float, default=200.0, help="disturbance bound for live mode")
    parser.add_argument("--kappa", type=int, default=6, help="estimator bank size for live mode")
    parser.add_argument("--no-ack", action="store_true", help="disable implicit acknowledgement in live mode")
    parser.add_argument("--refresh-every", type=int, default=5,
                        help="redraw the live dashboard every N simulation steps")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.mc < 1:
        parser.error("--mc must be >= 1")
    if not 0.0 <= args.pi <= 0.5:
        parser.error("--pi must be between 0 and 0.5")
    if args.dmax < 0 or args.kappa < 1 or args.refresh_every < 1:
        parser.error("--dmax must be >= 0; --kappa and --refresh-every must be >= 1")

    if args.live:
        print("Running live six-ship formation simulation…")
        dashboard = LiveDashboard(args.out / "live_graph_final.png", args.refresh_every)
        result = simulate(pi=args.pi, dmax=args.dmax, kappa=args.kappa,
                          implicit_ack=not args.no_ack, seed=args.seed,
                          live_dashboard=dashboard)
        dashboard.finish(result.times, result.q, result.potential, result.events)
        print(f"Messages: {result.message_count}; Rcom={100*result.communication_ratio:.2f}%")
        print(f"Saved {args.out / 'live_graph_final.png'}")
        return

    print(f"Running six-ship Automatica Section 6 simulation (MC={args.mc})")
    figure2(args.out, args.mc, args.seed)
    print("  saved Figure 2 and its CSV data")
    figure3(args.out, args.seed)
    print("  saved Figure 3 and communication-event CSV files")
    figure4(args.out, args.mc, args.seed)
    print("  saved Figure 4 and its CSV data")
    print("Done.")


if __name__ == "__main__":
    main()
