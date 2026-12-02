#!/usr/bin/env python3
"""
Sixteen-agent Automatica-inspired formation control on CrazySim + MuJoCo.

The sixteen Crazyflies are CrazySim SITL instances, not a point-mass animation.
MuJoCo simulates quadrotor physics and the Crazyflie SITL firmware closes its
inner flight-control loops. This script is the host-side outer coordination
layer and connects over CrazySim's cflib UDP interface.

Preserved from Viel et al., Automatica 141 (2022), 110215:
  - 16-agent connected ring-plus-antipode formation graph using paper weight magnitudes
  - pairwise target-relative formation errors and potential P(q)
  - constant-velocity state prediction between successful packets
  - Bernoulli packet-loss hypotheses
  - finite kappa hypothesis bank
  - implicit-acknowledgement piggyback fields and conditional probabilities
  - expected squared and fourth-order estimation-error moments
  - the algebraic structure of the paper's CTC (54)
  - event-triggered broadcasts and R_com metric

Adapted for Crazyflie:
  - q_i is the XY position of each vehicle; altitude is separately regulated.
  - MuJoCo/SITL provides quadrotor physics; the Cybership II M, C, D matrices
    and marine computed-force compensation are NOT used.
  - A bounded acceleration-to-velocity outer-loop mapping generates world-frame
    velocity setpoints for the onboard Crazyflie controller.
  - The paper's kM/kC constants are marine-vehicle bounds, not Crazyflie
    bounds. CTC values are exposed as tuning parameters; copying the paper's
    theorem to a quadrotor is not justified without a new model/stability proof.
  - Packet losses are applied to the host-side logical neighbour-state network.
    SITL control/telemetry UDP channels remain separate and are not deliberately
    dropped by this program.
  - The host runs all sixteen local information sets (distributed-law emulation);
    this is not an onboard peer-to-peer implementation.

CrazySim documentation:
  https://github.com/gtfactslab/CrazySim

Install this project requirements inside the CrazySim Python environment.
"""

from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
import queue as queue_module
import random
import threading
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

# ------------------------ Paper topology and parameters ---------------------

N = 16
DT_DEFAULT = 0.05                 # 20 Hz host outer-loop
DURATION_DEFAULT = 25.0
KP = 2.0                          # paper kp
KG = 20.0                         # paper kg
KM_PAPER = 33.8                   # paper ship-model bound; not a CF bound
KC_PAPER = 43.96                  # paper ship-model bound; not a CF bound
KS = 1.0 + 6.0 * (KM_PAPER + 1.0) # paper ks = 209.8
B_I = 1.0 / KG
KAPPA_DEFAULT = 6


def make_weights() -> np.ndarray:
    """Connected 16-agent ring-plus-antipode communication graph.

    Each agent communicates with its two immediate ring neighbours using
    weight 0.185 and its diametrically opposite agent using weight 0.0926.
    This preserves the six-agent example's three-neighbour weighted degree
    (2*0.185 + 0.0926 = 0.4626), while extending the graph to N=16.
    The paper does not specify or prove this 16-agent topology.
    """
    if N != 16:
        raise RuntimeError("This project configuration is designed for N=16.")
    w = np.zeros((N, N), dtype=float)
    for i in range(N):
        w[i, (i - 1) % N] = 0.185
        w[i, (i + 1) % N] = 0.185
        w[i, (i + N // 2) % N] = 0.0926
    return w

W = make_weights()
ALPHA = W.sum(axis=1)
ALPHA_M = float(ALPHA.max())


def polygon_offsets(radius: float) -> np.ndarray:
    """Regular N-agent target polygon offsets in the XY plane."""
    angle = np.arange(N) * (2.0 * np.pi / N)
    return np.column_stack((radius * np.cos(angle), radius * np.sin(angle)))


def wrap_angle(x: float) -> float:
    return (x + np.pi) % (2.0 * np.pi) - np.pi


@dataclass
class VehicleState:
    p: np.ndarray       # [x,y,z], world frame, metres
    v: np.ndarray       # [vx,vy,vz], world frame, m/s
    t: float            # time.monotonic() timestamp


@dataclass
class Packet:
    seq: int
    t: float
    p: np.ndarray       # XY source position at transmit time
    v: np.ndarray       # XY source velocity at transmit time
    ack_seq: int        # latest reverse-direction packet known by sender
    ack_count: int      # source-send count at that acknowledgement time


class StateStore:
    """Thread-safe storage for cflib asynchronous stateEstimate log callbacks."""

    def __init__(self, n: int):
        self.lock = threading.Lock()
        self.states: list[VehicleState | None] = [None] * n

    def update(self, i: int, data: dict) -> None:
        p = np.array([data["stateEstimate.x"],
                      data["stateEstimate.y"],
                      data["stateEstimate.z"]], dtype=float)
        v = np.array([data["stateEstimate.vx"],
                      data["stateEstimate.vy"],
                      data["stateEstimate.vz"]], dtype=float)
        with self.lock:
            self.states[i] = VehicleState(p, v, time.monotonic())

    def snapshot(self) -> list[VehicleState | None]:
        with self.lock:
            return [
                None if s is None else VehicleState(s.p.copy(), s.v.copy(), s.t)
                for s in self.states
            ]


class LogicalPacketNetwork:
    """
    Paper-inspired directed-link packet model.

    A broadcast from source i is independently delivered/lost at each graph
    neighbour j. A packet carries the latest reverse-direction packet index
    observed by i, implementing the implicit-ACK/piggyback idea.
    """

    def __init__(self, p0: np.ndarray, v0: np.ndarray, pi: float,
                 kappa: int, seed: int, implicit_ack: bool,
                 max_prediction_age: float = 0.35):
        self.pi = float(pi)
        self.kappa = int(kappa)
        self.max_prediction_age = float(max_prediction_age)
        self.implicit_ack = bool(implicit_ack)
        self.rng = random.Random(seed)

        self.seq = np.zeros(N, dtype=int)
        self.histories: list[list[Packet]] = []
        for i in range(N):
            self.histories.append([
                Packet(0, 0.0, p0[i, :2].copy(), v0[i, :2].copy(), 0, 0)
            ])

        # Last successfully received source state at each receiver.
        self.rx_packet: list[list[Packet]] = [
            [Packet(0, 0.0, p0[j, :2].copy(), v0[j, :2].copy(), 0, 0)
             for j in range(N)]
            for _ in range(N)
        ]
        self.rx_seq = np.zeros((N, N), dtype=int)  # [receiver, source]

        # Last piggyback ACK information source->receiver has learned about
        # the reverse stream receiver->source.
        self.ack_payload_seq = np.zeros((N, N), dtype=int)   # [source, receiver]
        self.ack_payload_count = np.zeros((N, N), dtype=int)

        # Conditional information used by source i to evaluate neighbour j's
        # estimate of i: [source, receiver].
        self.ack_seq = np.zeros((N, N), dtype=int)
        self.ack_count = np.zeros((N, N), dtype=int)

        self.last_tx = np.zeros(N, dtype=float)
        self.events: list[list[float]] = [[] for _ in range(N)]
        self.broadcast_count = 0
        self.delivered_links = 0
        self.dropped_links = 0
        self.sample_messages = 0

    def neighbour_estimates(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        p_hat = np.zeros((N, N, 2), dtype=float)
        v_hat = np.zeros((N, N, 2), dtype=float)
        for receiver in range(N):
            for source in range(N):
                if receiver == source:
                    continue
                pkt = self.rx_packet[receiver][source]
                age = max(0.0, t - pkt.t)
                # Section 6, Eq. (64), with a bounded prediction horizon.
                # Under repeated packet loss, unlimited extrapolation can make
                # a stale neighbour estimate diverge from the real vehicle.
                age = min(age, self.max_prediction_age)
                p_hat[receiver, source] = pkt.p + pkt.v * age
                v_hat[receiver, source] = pkt.v
        return p_hat, v_hat

    def conditional_probabilities(self, source: int, receiver: int) -> dict[int, float]:
        """
        Conditional latest-success probability structure from paper (43)-(49).

        k: source packets sent so far
        a: latest packet index from source known to have reached receiver
        c: source packet count when that acknowledgement was generated
        """
        k = int(self.seq[source])
        if k <= 0:
            return {0: 1.0}

        if self.implicit_ack:
            a = int(np.clip(self.ack_seq[source, receiver], 0, k))
            c = int(np.clip(self.ack_count[source, receiver], a, k))
        else:
            a, c = 0, 0

        pi = self.pi
        probs: dict[int, float] = {}
        anchor = a if a > 0 else 0
        probs[anchor] = pi ** (k - c) if a > 0 else pi ** k

        for ell in range(c + 1, k + 1):
            probs[ell] = (1.0 - pi) * (pi ** (k - ell))

        total = sum(probs.values())
        if total <= 1e-15:
            return {0: 1.0}
        return {ell: value / total for ell, value in probs.items()}

    def expected_estimated_velocity_norm2(self, source: int, receiver: int) -> float:
        probs = self.conditional_probabilities(source, receiver)
        value = 0.0
        for ell, prob in probs.items():
            estimate = self.histories[source][ell].v
            value += prob * float(estimate @ estimate)
        return value

    def error_moments(self, source: int, receiver: int, t: float,
                      p_actual: np.ndarray, v_actual: np.ndarray,
                      e_max: float, v_error_max: float):
        """
        E||e||², E||edot||², E||e||⁴, E||edot||⁴.

        Last kappa hypotheses are evaluated explicitly. Older hypotheses are
        evaluated from simulation history and clipped using bounded residual
        caps, matching the finite-bank/residual-bound strategy in (39)/(51)
        and the Appendix-B moment bounds. This full-history calculation is
        possible in simulation; embedded agents would update residual moments
        recursively.
        """
        k = int(self.seq[source])
        probs = self.conditional_probabilities(source, receiver)
        ell_min = max(0, k - self.kappa + 1) if k > self.kappa else 0

        recent = np.zeros(4, dtype=float)
        old = np.zeros(4, dtype=float)
        recent_mass = 0.0
        history = self.histories[source]

        for ell, prob in probs.items():
            pkt = history[ell]
            age = max(0.0, t - pkt.t)
            p_hat = pkt.p + pkt.v * age
            ep = p_hat - p_actual[source, :2]
            ev = pkt.v - v_actual[source, :2]
            ep2 = float(ep @ ep)
            ev2 = float(ev @ ev)
            term = prob * np.array([ep2, ev2, ep2 * ep2, ev2 * ev2])
            if ell >= ell_min:
                recent += term
                recent_mass += prob
            else:
                old += term

        if k <= self.kappa:
            return tuple(recent.tolist())

        sigma = max(0.0, 1.0 - recent_mass)
        caps = np.array([
            sigma * e_max**2,
            sigma * v_error_max**2,
            sigma * e_max**4,
            sigma * v_error_max**4,
        ])
        result = recent + np.minimum(old, caps)
        return tuple(result.tolist())

    def ctc(self, source: int, t: float, p: np.ndarray, v: np.ndarray,
            p_hat: np.ndarray, v_hat: np.ndarray, gbar: np.ndarray,
            sbar: np.ndarray, args) -> tuple[bool, float, float]:
        """
        Equation-(54)-shaped CTC adapted to XY quadrotor states.

        kM/kC are configurable surrogate bounds, not published Crazyflie
        bounds. Thus this is a paper-shaped heuristic for the quadrotor
        outer-loop, not a transfer of the paper's ship convergence theorem.
        """
        ke = args.ks * args.kp**2 + args.kg * args.kp + args.ks / args.bi
        terms = 0.0

        for j in range(N):
            mij = W[source, j]
            if mij <= 0.0:
                continue
            e2, ev2, e4, ev4 = self.error_moments(
                source, j, t, p, v, args.e_max, args.v_error_max
            )
            qhatdot2 = self.expected_estimated_velocity_norm2(source, j)
            terms += mij * (
                ke * e2
                + args.kp * args.km_bound * ev2
                + args.kp * args.kc_bound**2
                  * (2.0 * e2 * qhatdot2 + e4 + ev4)
            )

        lhs = ALPHA_M * terms + args.kg * args.bi * float(v[source, :2] @ v[source, :2])
        rhs = (args.ks * float(sbar @ sbar)
               + args.kp * args.kg * float(gbar @ gbar)
               + args.eta / args.kg)

        age_trigger = (t - self.last_tx[source]) >= args.max_packet_age
        min_interval_ok = (t - self.last_tx[source]) >= args.min_event_interval
        return bool(min_interval_ok and (lhs >= rhs or age_trigger)), lhs, rhs

    def broadcast(self, source: int, t: float, p: np.ndarray, v: np.ndarray) -> None:
        self.seq[source] += 1
        seq = int(self.seq[source])
        self.broadcast_count += 1
        self.last_tx[source] = t
        self.events[source].append(t)

        # Snapshot the piggybacked reverse-stream ACK before this broadcast's
        # simultaneous link deliveries.
        packets = {}
        for receiver in range(N):
            if W[source, receiver] <= 0.0:
                continue
            packets[receiver] = Packet(
                seq=seq,
                t=t,
                p=p[source, :2].copy(),
                v=v[source, :2].copy(),
                ack_seq=int(self.ack_payload_seq[source, receiver]),
                ack_count=int(self.ack_payload_count[source, receiver]),
            )

        # One source-state snapshot per broadcast; histories are indexed by seq.
        self.histories[source].append(
            Packet(seq, t, p[source, :2].copy(), v[source, :2].copy(), 0, 0)
        )
        self.sample_messages += 1
        for receiver, pkt in packets.items():
            if self.rng.random() < self.pi:
                self.dropped_links += 1
                continue

            self.delivered_links += 1
            self.rx_packet[receiver][source] = pkt
            self.rx_seq[receiver, source] = pkt.seq

            if self.implicit_ack:
                # R learns from S's outgoing packet which R->S packet S last
                # received, plus when that reverse-stream ACK was generated.
                self.ack_seq[receiver, source] = pkt.ack_seq
                self.ack_count[receiver, source] = pkt.ack_count

                # Receiver has just received this source packet; store it as
                # the reverse-stream ACK that receiver will piggyback next time
                # it broadcasts back to source.
                self.ack_payload_seq[receiver, source] = pkt.seq
                self.ack_payload_count[receiver, source] = int(self.seq[receiver])


class PaperInspiredCrazyflieController:
    """
    XY formation controller with the paper's gbar/sbar variables.

    The original ship force law cannot be applied to a quadrotor directly.
    Here its -ks*sbar-kg*gbar structure is interpreted as a bounded outer-loop
    acceleration request, integrated to a world-frame velocity setpoint.
    The Crazyflie firmware's onboard controller tracks that setpoint while
    CrazySim/MuJoCo simulates the vehicle dynamics.
    """

    def __init__(self, args):
        self.args = args
        self.offsets = polygon_offsets(args.radius)
        self.center = None
        self.velocity_reference = np.zeros((N, 2), dtype=float)

    def initialize(self, p: np.ndarray):
        self.center = np.mean(p[:, :2], axis=0)

    def target_positions(self) -> np.ndarray:
        assert self.center is not None
        return self.center[None, :] + self.offsets

    def formation_terms(self, p: np.ndarray, v: np.ndarray,
                        p_hat: np.ndarray, v_hat: np.ndarray):
        target = self.target_positions()
        gbar = np.zeros((N, 2), dtype=float)
        gdotbar = np.zeros((N, 2), dtype=float)
        for i in range(N):
            for j in range(N):
                if W[i, j] <= 0.0:
                    continue
                desired_rel = target[i] - target[j]
                actual_est_rel = p[i, :2] - p_hat[i, j]
                gbar[i] += W[i, j] * (actual_est_rel - desired_rel)
                gdotbar[i] += W[i, j] * (v[i, :2] - v_hat[i, j])
        sbar = v[:, :2] + self.args.kp * gbar  # zero desired formation velocity
        return gbar, gdotbar, sbar

    def velocity_setpoints(self, p: np.ndarray, v: np.ndarray,
                           gbar: np.ndarray, sbar: np.ndarray,
                           dt: float) -> np.ndarray:
        for i in range(N):
            # Paper control structure, scaled for a velocity-setpoint interface.
            # The paper's ship-specific dynamic compensation is replaced by
            # the Crazyflie's onboard firmware position/velocity controller.
            a_cmd = (-self.args.ks * sbar[i] - self.args.kg * gbar[i]) / self.args.controller_scale
            amag = float(np.linalg.norm(a_cmd))
            if amag > self.args.max_accel:
                a_cmd *= self.args.max_accel / amag

            self.velocity_reference[i] += a_cmd * dt
            speed = float(np.linalg.norm(self.velocity_reference[i]))
            if speed > self.args.max_speed:
                self.velocity_reference[i] *= self.args.max_speed / speed

        # Altitude loop is separate from the XY formation objective.
        vz = self.args.kz * (self.args.height - p[:, 2]) - self.args.dz * v[:, 2]
        vz = np.clip(vz, -self.args.max_vertical_speed, self.args.max_vertical_speed)

        cmd = np.zeros((N, 3), dtype=float)
        cmd[:, :2] = self.velocity_reference
        cmd[:, 2] = vz
        return cmd


class LiveDashboard:
    def __init__(self):
        plt.ion()
        self.fig, self.axes = plt.subplots(1, 3, figsize=(14, 4.5))
        self.fig.canvas.manager.set_window_title("Automatica on CrazySim/MuJoCo")
        self.ax_xy, self.ax_p, self.ax_com = self.axes
        self.xy_lines = []
        for i in range(N):
            line, = self.ax_xy.plot([], [], lw=1.7, label=f"CF{i+1}")
            self.xy_lines.append(line)
        self.target_line, = self.ax_xy.plot([], [], "k--", lw=1.2, label="Target")
        self.ax_xy.set_title("Crazyflie XY trajectories")
        self.ax_xy.set_xlabel("x (m)")
        self.ax_xy.set_ylabel("y (m)")
        self.ax_xy.grid(True, alpha=0.3)
        self.ax_xy.axis("equal")
        self.ax_xy.legend(fontsize=8, ncol=2)

        self.p_line, = self.ax_p.plot([], [], lw=1.8)
        self.ax_p.set_title("Formation potential")
        self.ax_p.set_xlabel("Time (s)")
        self.ax_p.set_ylabel("P(q,t)")
        self.ax_p.grid(True, alpha=0.3)

        self.event_lines = []
        for i in range(N):
            ln, = self.ax_com.plot([], [], ".", markersize=4, label=f"CF{i+1}")
            self.event_lines.append(ln)
        self.ax_com.set_title("Event-triggered broadcasts")
        self.ax_com.set_xlabel("Time (s)")
        self.ax_com.set_ylabel("Agent")
        self.ax_com.set_yticks(range(1, N + 1))
        self.ax_com.set_ylim(0.5, N + 0.5)
        self.ax_com.grid(True, alpha=0.3)

        self.status = self.fig.suptitle("Connecting to CrazySim…")
        self.fig.tight_layout(rect=(0, 0, 1, 0.92))
        self.fig.show()
        plt.pause(0.05)

    def update(self, t: float, pos_hist, time_hist, potential_hist,
               events, target):
        for i, ln in enumerate(self.xy_lines):
            if pos_hist[i]:
                arr = np.asarray(pos_hist[i])
                ln.set_data(arr[:, 0], arr[:, 1])
        self.target_line.set_data(
            np.r_[target[:, 0], target[0, 0]],
            np.r_[target[:, 1], target[0, 1]]
        )
        self.ax_xy.relim()
        self.ax_xy.autoscale_view()

        self.p_line.set_data(time_hist, potential_hist)
        self.ax_p.relim()
        self.ax_p.autoscale_view()

        for i, ln in enumerate(self.event_lines):
            ln.set_data(events[i], np.full(len(events[i]), i + 1))
        self.status.set_text(
            f"CrazySim/MuJoCo | t={t:.1f}s | broadcasts={sum(len(x) for x in events)}"
        )
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        plt.pause(0.001)

    def save_and_close(self, output: Path):
        self.fig.savefig(output, dpi=160, bbox_inches="tight")
        plt.close(self.fig)


def _live_plot_worker(message_queue, output_file: str, target: np.ndarray):
    """Own Matplotlib in a separate process so GUI rendering cannot stall control."""
    try:
        dashboard = LiveDashboard()
        while True:
            message = message_queue.get()
            if message is None:
                break
            t, pos_history, time_history, potential_history, events = message
            dashboard.update(t, pos_history, time_history, potential_history,
                             events, target)
        dashboard.save_and_close(Path(output_file))
    except Exception as exc:
        # Plotting failure must not terminate or delay the flight-control process.
        try:
            Path(output_file).with_suffix(".error.txt").write_text(
                f"Live plot process failed: {type(exc).__name__}: {exc}\\n",
                encoding="utf-8"
            )
        except Exception:
            pass


class AsyncLiveDashboard:
    """Non-blocking plotting facade backed by a separate Matplotlib process."""

    def __init__(self, output_file: Path, target: np.ndarray):
        ctx = mp.get_context("spawn")
        self.queue = ctx.Queue(maxsize=2)
        self.process = ctx.Process(
            target=_live_plot_worker,
            args=(self.queue, str(output_file), np.asarray(target, dtype=float)),
            daemon=True
        )
        self.process.start()

    def update(self, t, pos_history, time_history, potential_history, events, target):
        if not self.process.is_alive():
            return
        payload = (
            float(t),
            [[np.asarray(x, dtype=float).copy() for x in hist] for hist in pos_history],
            list(time_history),
            list(potential_history),
            [list(x) for x in events],
        )
        try:
            self.queue.put_nowait(payload)
        except queue_module.Full:
            # Drop an old visual frame; never block the flight-control loop.
            try:
                self.queue.get_nowait()
            except queue_module.Empty:
                pass
            try:
                self.queue.put_nowait(payload)
            except queue_module.Full:
                pass

    def close(self):
        if self.process.is_alive():
            try:
                self.queue.put_nowait(None)
            except queue_module.Full:
                try:
                    self.queue.get_nowait()
                    self.queue.put_nowait(None)
                except (queue_module.Empty, queue_module.Full):
                    pass
            self.process.join(timeout=5.0)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(timeout=1.0)
        try:
            self.queue.close()
        except Exception:
            pass


def formation_potential(p: np.ndarray, target: np.ndarray) -> float:
    value = 0.0
    for i in range(N):
        for j in range(N):
            if W[i, j] <= 0:
                continue
            e = (p[i, :2] - p[j, :2]) - (target[i] - target[j])
            value += 0.5 * W[i, j] * float(e @ e)
    return value


def minimum_separation(p: np.ndarray) -> float:
    dmin = float("inf")
    for i in range(N):
        for j in range(i + 1, N):
            dmin = min(dmin, float(np.linalg.norm(p[i, :2] - p[j, :2])))
    return dmin


def connect_crazysim(uris: list[str], store: StateStore, cache: str):
    """
    Connect to CrazySim SITL instances through cflib UDP URIs and start state
    logging. CrazySim README specifies ports 19850, 19851, ... for a swarm.
    """
    try:
        import cflib.crtp
        from cflib.crazyflie import Crazyflie
        from cflib.crazyflie.log import LogConfig
        from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    except ImportError as exc:
        raise RuntimeError(
            "cflib is missing. Install the CrazySim-compatible cflib from source "
            "as described in README.md."
        ) from exc

    cflib.crtp.init_drivers()
    stack = ExitStack()
    scfs = []
    log_configs = []
    try:
        for i, uri in enumerate(uris):
            cf = Crazyflie(rw_cache=cache)
            scf = stack.enter_context(SyncCrazyflie(uri, cf=cf))
            scfs.append(scf)

            lg = LogConfig(name=f"AutoState{i+1}", period_in_ms=50)
            for var in (
                "stateEstimate.x", "stateEstimate.y", "stateEstimate.z",
                "stateEstimate.vx", "stateEstimate.vy", "stateEstimate.vz"
            ):
                lg.add_variable(var, "float")
            scf.cf.log.add_config(lg)
            if not lg.valid:
                raise RuntimeError(
                    f"{uri}: required stateEstimate log variables unavailable. "
                    "Check SITL firmware/log TOC and localization."
                )
            lg.data_received_cb.add_callback(
                lambda ts, data, config, idx=i: store.update(idx, data)
            )
            lg.error_cb.add_callback(
                lambda logconf, msg, idx=i: print(f"CF{idx+1} log error: {msg}")
            )
            lg.start()
            log_configs.append(lg)

        return stack, scfs, log_configs
    except Exception:
        for lg in log_configs:
            try:
                lg.stop()
            except Exception:
                pass
        stack.close()
        raise


def wait_for_states(store: StateStore, timeout: float, stale_s: float):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        states = store.snapshot()
        now = time.monotonic()
        if all(s is not None and now - s.t <= stale_s for s in states):
            return states
        time.sleep(0.05)
    raise TimeoutError(
        "Did not receive fresh stateEstimate telemetry from all SITL agents. "
        "Check CrazySim is running, UDP ports are correct and estimator pose is valid."
    )


def send_position(cf, x, y, z, yaw=0.0):
    cf.commander.send_position_setpoint(float(x), float(y), float(z), float(yaw))


def send_velocity(cf, vx, vy, vz, yaw_rate=0.0):
    cf.commander.send_velocity_world_setpoint(
        float(vx), float(vy), float(vz), float(yaw_rate)
    )


def controlled_land(scfs, last_p: np.ndarray, args):
    """Best-effort position-setpoint descent; do not use STOP while airborne."""
    print("Requesting controlled descent in MuJoCo…")
    start = time.monotonic()
    while time.monotonic() - start < args.land_duration:
        for i, scf in enumerate(scfs):
            try:
                send_position(
                    scf.cf,
                    last_p[i, 0],
                    last_p[i, 1],
                    args.land_height,
                    0.0
                )
            except Exception:
                pass
        time.sleep(args.dt)
    for scf in scfs:
        try:
            scf.cf.commander.send_stop_setpoint()
        except Exception:
            pass


def run(args):
    if args.uris is None or len(args.uris) != N:
        raise ValueError(f"Provide exactly {N} --uris.")
    if len(set(args.uris)) != N:
        raise ValueError("CrazySim UDP URIs must be unique.")
    if not (0.0 <= args.packet_loss <= 0.5):
        raise ValueError("--packet-loss must be in [0,0.5].")
    if args.radius <= 0 or args.height <= 0 or args.dt <= 0:
        raise ValueError("radius, height and dt must be positive.")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    store = StateStore(N)
    stack = None
    scfs = []
    log_configs = []
    last_p = np.zeros((N, 3), dtype=float)
    last_p_valid = False
    plot = None  # created after telemetry/target initialization; GUI runs out-of-process

    try:
        print(f"Connecting to {N} CrazySim SITL Crazyflies…")
        stack, scfs, log_configs = connect_crazysim(args.uris, store, args.cache)
        states = wait_for_states(store, args.connect_timeout, args.telemetry_timeout)
        p0 = np.vstack([s.p for s in states])
        v0 = np.vstack([s.v for s in states])
        last_p = p0.copy()
        last_p_valid = True

        initial_sep = minimum_separation(p0)
        if initial_sep < args.min_separation:
            raise RuntimeError(
                f"Initial separation is only {initial_sep:.3f} m; "
                f"minimum allowed is {args.min_separation:.3f} m."
            )

        # Preserve the measured 16-agent initial deployment, then form the
        # regular target 16-gon about its measured centroid.
        center = np.mean(p0[:, :2], axis=0)
        target = center[None, :] + polygon_offsets(args.radius)
        # Make the XY safety fence include the actual measured spawn envelope.
        # A fixed 1.20 m fence falsely rejects a valid initial deployment when
        # CrazySim is still using a larger/older spawn file. The fence expands
        # only to initial_max_radius + margin; it remains fixed during flight.
        initial_xy_radii = np.linalg.norm(p0[:, :2] - center[None, :], axis=1)
        workspace_limit = max(
            args.workspace_radius,
            float(np.max(initial_xy_radii)) + args.workspace_margin
        )
        print("Connected. Initial states [m]:")
        for i in range(N):
            print(f"  CF{i+1}: {p0[i,0]:+.3f}, {p0[i,1]:+.3f}, {p0[i,2]:.3f}")
        print(
            f"Initial formation centre from measured starts: ({center[0]:+.4f}, {center[1]:+.4f}) m"
        )
        print("Target 16-gon radius:", f"{args.radius:.3f} m")
        print(
            "XY workspace fence: "
            f"center=({center[0]:+.3f}, {center[1]:+.3f}) m, "
            f"radius={workspace_limit:.2f} m "
            f"(initial envelope {float(np.max(initial_xy_radii)):.2f} m "
            f"+ margin {args.workspace_margin:.2f} m)"
        )
        if args.live_plot:
            plot = AsyncLiveDashboard(output / "crazysim_live_graph.png", target)

        # Closed-loop vertical takeoff. The earlier absolute-position takeoff
        # overshot to about 1.15 m; a bounded vertical-velocity PD command slows
        # the climb as each vehicle approaches the requested altitude.
        print(f"Taking off to {args.height:.2f} m with altitude feedback…")
        takeoff_start = time.monotonic()
        stable_since = None
        while time.monotonic() - takeoff_start < args.takeoff_duration:
            states = store.snapshot()
            now = time.monotonic()
            if any(st is None or now - st.t > args.telemetry_timeout for st in states):
                raise TimeoutError("Stale telemetry during takeoff.")
            p_takeoff = np.vstack([st.p for st in states])
            v_takeoff = np.vstack([st.v for st in states])
            z_error = args.height - p_takeoff[:, 2]
            vz_cmd = args.takeoff_kz * z_error - args.takeoff_dz * v_takeoff[:, 2]
            vz_cmd = np.clip(vz_cmd, -args.max_vertical_speed,
                             args.max_vertical_speed)
            for i, scf in enumerate(scfs):
                send_velocity(scf.cf, 0.0, 0.0, vz_cmd[i], 0.0)

            settled = (np.all(np.abs(z_error) <= args.takeoff_tolerance)
                       and np.all(np.abs(v_takeoff[:, 2]) <= 0.06))
            if settled:
                if stable_since is None:
                    stable_since = now
                elif now - stable_since >= 0.8:
                    break
            else:
                stable_since = None

            # Keep the takeoff guard active, but allow the normal ground-start
            # altitude (CrazySim commonly reports z ~= 0.02 m). The old fixed
            # 0.05 m lower limit rejected every vehicle on the FIRST takeoff
            # iteration, before the vertical command had time to move it.
            # Detect an actual fall relative to each vehicle's own starting
            # altitude instead of treating the expected ground pose as a fault.
            lower_guard = np.maximum(-0.05, p0[:, 2] - 0.20)
            below_guard = p_takeoff[:, 2] < lower_guard
            above_guard = p_takeoff[:, 2] > args.height + 0.55
            if np.any(below_guard) or np.any(above_guard):
                raise RuntimeError(
                    "Takeoff altitude guard tripped; measured altitudes: "
                    f"{np.round(p_takeoff[:, 2], 3).tolist()} m; "
                    f"lower limits: {np.round(lower_guard, 3).tolist()} m; "
                    f"upper limit: {args.height + 0.55:.2f} m."
                )
            time.sleep(args.dt)

        states = wait_for_states(store, args.connect_timeout, args.telemetry_timeout)
        p = np.vstack([st.p for st in states])
        v = np.vstack([st.v for st in states])
        last_p = p.copy()
        print("Altitude after takeoff [m]:",
              [round(float(z), 3) for z in p[:, 2]])
        if np.any(np.abs(p[:, 2] - args.height) > max(0.12, 2*args.takeoff_tolerance)):
            raise RuntimeError(
                "Takeoff did not settle near the requested altitude. "
                f"Measured: {np.round(p[:, 2], 3).tolist()} m; "
                f"target: {args.height:.2f} m. Increase --takeoff-duration "
                "or inspect vertical telemetry/setpoint tracking."
            )

        network = LogicalPacketNetwork(
            p, v, args.packet_loss, args.kappa, args.seed, not args.no_ack,
            max_prediction_age=args.max_prediction_age
        )
        controller = PaperInspiredCrazyflieController(args)
        controller.initialize(p0)  # preserve the initial measured formation centre

        t0 = time.monotonic()
        pos_history = [[] for _ in range(N)]
        time_history: list[float] = []
        potential_history: list[float] = []
        step = 0
        next_tick = time.monotonic()

        print("Running paper-inspired event-triggered formation control…")
        while time.monotonic() - t0 < args.duration:
            loop_start = time.monotonic()
            t = loop_start - t0

            states = store.snapshot()
            now = time.monotonic()
            if any(s is None or now - s.t > args.telemetry_timeout for s in states):
                raise TimeoutError("Stale telemetry from one or more CrazySim vehicles.")

            p = np.vstack([s.p for s in states])
            v = np.vstack([s.v for s in states])
            last_p = p.copy()

            # Safety supervisors: altitude, workspace and inter-agent spacing.
            if np.any(p[:, 2] < args.height - args.altitude_tolerance) or \
               np.any(p[:, 2] > args.height + args.altitude_tolerance):
                raise RuntimeError(
                    "Altitude left configured safety band. "
                    f"Measured altitudes: {np.round(p[:, 2], 3).tolist()} m; "
                    f"allowed range: [{args.height - args.altitude_tolerance:.2f}, "
                    f"{args.height + args.altitude_tolerance:.2f}] m."
                )
            radial_xy = np.linalg.norm(p[:, :2] - center[None, :], axis=1)
            if np.any(radial_xy > workspace_limit):
                offender = int(np.argmax(radial_xy))
                raise RuntimeError(
                    "A Crazyflie left the XY workspace fence: "
                    f"CF{offender + 1} at "
                    f"({p[offender, 0]:+.3f}, {p[offender, 1]:+.3f}) m, "
                    f"radial distance={radial_xy[offender]:.3f} m, "
                    f"allowed={workspace_limit:.3f} m."
                )
            sep = minimum_separation(p)
            if sep < args.min_separation:
                raise RuntimeError(f"Inter-agent separation violation: {sep:.3f} m.")

            # Current local neighbour estimates are based on the most recently
            # received logical packet (constant-velocity extrapolation).
            p_hat, v_hat = network.neighbour_estimates(t)
            gbar, gdotbar, sbar = controller.formation_terms(p, v, p_hat, v_hat)

            # Event-trigger each sender using expected error moments and the
            # paper's CTC (54) algebraic shape.
            for i in range(N):
                trigger, lhs, rhs = network.ctc(
                    i, t, p, v, p_hat, v_hat, gbar[i], sbar[i], args
                )
                if trigger:
                    network.broadcast(i, t, p, v)

            # Refresh estimates after packets delivered/lost at this sample.
            p_hat, v_hat = network.neighbour_estimates(t)
            gbar, gdotbar, sbar = controller.formation_terms(p, v, p_hat, v_hat)
            velocity_commands = controller.velocity_setpoints(
                p, v, gbar, sbar, args.dt
            )

            # These are ordinary SITL commands. Logical event packets above
            # are a separate neighbour-message model.
            for i, scf in enumerate(scfs):
                send_velocity(
                    scf.cf,
                    velocity_commands[i, 0],
                    velocity_commands[i, 1],
                    velocity_commands[i, 2],
                    0.0
                )

            for i in range(N):
                pos_history[i].append(p[i, :2].copy())
            time_history.append(t)
            potential_history.append(formation_potential(p, target))

            if plot and step % args.plot_every == 0:
                plot.update(t, pos_history, time_history, potential_history,
                            network.events, target)

            step += 1
            next_tick += args.dt
            sleep_s = next_tick - time.monotonic()
            if sleep_s > 0:
                time.sleep(sleep_s)
            else:
                # Do not accumulate loop lag.
                next_tick = time.monotonic()

        print("Simulation interval complete.")

        # Write data before landing so the final measurements are preserved.
        save_results(output, time_history, pos_history, potential_history,
                     network, target)
        if plot:
            plot.close()

    except KeyboardInterrupt:
        print("Keyboard interrupt received.")
    finally:
        if plot is not None:
            try:
                plot.close()
            except Exception:
                pass
        if scfs:
            try:
                states = store.snapshot()
                if all(s is not None for s in states):
                    last_p = np.vstack([s.p for s in states])
                    last_p_valid = True
                if last_p_valid:
                    controlled_land(scfs, last_p, args)
                else:
                    # No takeoff was commanded because valid initial telemetry
                    # was never established; leave grounded vehicles stopped.
                    for scf in scfs:
                        try:
                            scf.cf.commander.send_stop_setpoint()
                        except Exception:
                            pass
            except Exception as exc:
                print(f"Best-effort landing warning: {exc}")

        for lg in log_configs:
            try:
                lg.stop()
            except Exception:
                pass
        if stack is not None:
            stack.close()

    print(f"Saved results in {output.resolve()}")


def save_results(outdir: Path, times, position_history, potential_history,
                 network: LogicalPacketNetwork, target: np.ndarray):
    with (outdir / "formation_potential.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "P_q"])
        w.writerows(zip(times, potential_history))

    with (outdir / "trajectories.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["agent", "sample", "x_m", "y_m"])
        for i, hist in enumerate(position_history):
            for k, xy in enumerate(hist):
                w.writerow([i + 1, k, xy[0], xy[1]])

    with (outdir / "communication_events.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["agent", "event_time_s"])
        for i, ev in enumerate(network.events):
            for t in ev:
                w.writerow([i + 1, t])

    with (outdir / "target_16gon.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["agent", "target_x_m", "target_y_m"])
        for i, xy in enumerate(target):
            w.writerow([i + 1, xy[0], xy[1]])

    with (outdir / "summary.txt").open("w", encoding="utf-8") as f:
        f.write(f"broadcast_count={network.broadcast_count}\n")
        f.write(f"delivered_logical_links={network.delivered_links}\n")
        f.write(f"dropped_logical_links={network.dropped_links}\n")
        f.write(f"packet_loss_probability={network.pi}\n")
        f.write(f"kappa={network.kappa}\n")
        f.write(f"Rcom_vs_periodic={network.broadcast_count / max(1, len(times)*N)}\n")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--uris", nargs=N,
        default=[f"udp://127.0.0.1:{19850+i}" for i in range(N)],
        help="sixteen CrazySim UDP URIs (default ports 19850-19865)"
    )
    parser.add_argument("--duration", type=float, default=DURATION_DEFAULT)
    parser.add_argument("--dt", type=float, default=DT_DEFAULT)
    parser.add_argument("--height", type=float, default=0.80)
    parser.add_argument("--radius", type=float, default=1.20)
    parser.add_argument("--packet-loss", type=float, default=0.20,
                        help="logical neighbour packet-loss probability (not SITL command loss)")
    parser.add_argument("--kappa", type=int, default=KAPPA_DEFAULT)
    parser.add_argument("--no-ack", action="store_true")

    # Paper controller gains retained by default. The controller_scale maps
    # the force-like paper law to a bounded Crazyflie velocity setpoint.
    parser.add_argument("--kp", type=float, default=KP)
    parser.add_argument("--kg", type=float, default=KG)
    parser.add_argument("--ks", type=float, default=KS)
    parser.add_argument("--bi", type=float, default=B_I)
    parser.add_argument("--eta", type=float, default=0.5,
                        help="quadrotor-normalized CTC threshold; paper uses eta=100 for ships")
    parser.add_argument("--km-bound", type=float, default=1.0,
                        help="quadrotor surrogate bound; paper's ship value is 33.8")
    parser.add_argument("--kc-bound", type=float, default=1.0,
                        help="quadrotor surrogate bound; paper's ship value is 43.96")
    parser.add_argument("--e-max", type=float, default=1.0)
    parser.add_argument("--v-error-max", type=float, default=0.8)

    parser.add_argument("--controller-scale", type=float, default=100.0)
    parser.add_argument("--max-speed", type=float, default=0.35)
    parser.add_argument("--max-accel", type=float, default=0.70)
    parser.add_argument("--kz", type=float, default=0.9)
    parser.add_argument("--dz", type=float, default=0.5)
    parser.add_argument("--max-vertical-speed", type=float, default=0.18)
    parser.add_argument("--max-packet-age", type=float, default=0.25,
                        help="maximum time between logical heartbeat broadcasts")
    parser.add_argument("--min-event-interval", type=float, default=0.08)
    parser.add_argument("--max-prediction-age", type=float, default=0.35,
                        help="cap constant-velocity neighbour prediction under packet loss")

    parser.add_argument("--takeoff-duration", type=float, default=12.0,
                        help="maximum closed-loop takeoff/settling time in seconds")
    parser.add_argument("--takeoff-kz", type=float, default=1.2)
    parser.add_argument("--takeoff-dz", type=float, default=0.7)
    parser.add_argument("--takeoff-tolerance", type=float, default=0.06)
    parser.add_argument("--land-duration", type=float, default=3.0)
    parser.add_argument("--land-height", type=float, default=0.10)
    parser.add_argument("--altitude-tolerance", type=float, default=0.45,
                        help="hard altitude safety envelope around target height")
    parser.add_argument("--workspace-radius", type=float, default=4.50,
                        help="minimum XY workspace fence radius in metres; accommodates the supplied 1.80 m initial ring")
    parser.add_argument("--workspace-margin", type=float, default=1.00,
                        help="extra XY fence margin beyond the measured initial spawn envelope")
    parser.add_argument("--min-separation", type=float, default=0.25)
    parser.add_argument("--telemetry-timeout", type=float, default=0.50)
    parser.add_argument("--connect-timeout", type=float, default=15.0)
    parser.add_argument("--cache", default="./cache")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--live-plot", action="store_true")
    parser.add_argument("--plot-every", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("crazysim_results"))
    args = parser.parse_args()

    if args.kappa < 1 or args.dt <= 0 or args.duration <= 0:
        parser.error("kappa, dt and duration must be positive")
    if not 0 <= args.packet_loss <= 0.5:
        parser.error("packet-loss must be in [0,0.5]")
    if args.controller_scale <= 0 or args.max_speed <= 0 or args.max_accel <= 0:
        parser.error("controller-scale, max-speed and max-accel must be positive")
    if args.workspace_radius <= 0 or args.workspace_margin < 0:
        parser.error("workspace-radius must be positive and workspace-margin non-negative")
    if args.max_packet_age <= 0 or args.min_event_interval < 0 or args.max_prediction_age <= 0:
        parser.error("packet age and prediction limits must be positive; min-event-interval non-negative")
    if args.eta <= 0 or args.km_bound < 0 or args.kc_bound < 0:
        parser.error("eta must be positive and bounds non-negative")
    return args


def main():
    args = parse_args()
    print("Automatica 16-agent controller — CrazySim/MuJoCo backend")
    print("SITL URIs:", ", ".join(args.uris))
    print("Packet loss is applied to the logical neighbour network only.")
    run(args)


if __name__ == "__main__":
    main()
