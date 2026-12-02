#!/usr/bin/env python3
"""Small host-side test for the paper-inspired network/controller logic.

Does not connect to CrazySim or use real MuJoCo dynamics.
"""
from types import SimpleNamespace
import numpy as np
from automatica_crazysim import (
    N, W, LogicalPacketNetwork, PaperInspiredCrazyflieController
)

def main():
    theta = np.arange(N) * 2*np.pi/N
    p = np.zeros((N, 3))
    p[:, 0] = 0.85*np.cos(theta)
    p[:, 1] = 0.85*np.sin(theta)
    p[:, 2] = 0.8
    v = np.zeros_like(p)

    args = SimpleNamespace(
        kp=2.0, kg=20.0, ks=209.8, bi=0.05, eta=0.5,
        km_bound=1.0, kc_bound=1.0, e_max=1.0, v_error_max=0.8,
        radius=0.45, controller_scale=100.0, max_accel=0.7,
        max_speed=0.35, kz=0.9, dz=0.5, height=0.8,
        max_vertical_speed=0.18, max_packet_age=0.4,
        min_event_interval=0.1,
    )

    network = LogicalPacketNetwork(p, v, 0.2, 6, seed=10, implicit_ack=True)
    p_hat, v_hat = network.neighbour_estimates(0.0)
    controller = PaperInspiredCrazyflieController(args)
    controller.initialize(p)
    gbar, gdbar, sbar = controller.formation_terms(p, v, p_hat, v_hat)
    cmd = controller.velocity_setpoints(p, v, gbar, sbar, 0.05)

    assert W.shape == (5, 5)
    assert np.all((W > 0).sum(axis=1) == 4)
    assert cmd.shape == (5, 3) and np.isfinite(cmd).all()

    for _ in range(3):
        network.broadcast(0, 0.1, p, v)
    probs = network.conditional_probabilities(0, 1)
    assert abs(sum(probs.values()) - 1.0) < 1e-9

    trigger, lhs, rhs = network.ctc(
        0, 0.2, p, v, p_hat, v_hat, gbar[0], sbar[0], args
    )
    print("Logic self-test passed")
    print("  Five agents; four neighbours per agent")
    print("  CTC lhs/rhs:", round(lhs, 5), round(rhs, 5))
    print("  Conditional probabilities sum to:", sum(probs.values()))
    print("  Velocity command array:", cmd.shape)

if __name__ == "__main__":
    main()
