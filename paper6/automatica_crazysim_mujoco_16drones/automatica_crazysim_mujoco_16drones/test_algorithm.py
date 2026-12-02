#!/usr/bin/env python3
"""Logic-only test for the 16-agent controller; does not run MuJoCo."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from automatica_crazysim import N, W, ALPHA, LogicalPacketNetwork, PaperInspiredCrazyflieController


def main():
    xy = np.loadtxt(Path(__file__).with_name("automatica_16_spawn.txt"), delimiter=",")
    assert xy.shape == (16, 2)
    p = np.column_stack((xy, np.full(16, 0.80)))
    v = np.zeros_like(p)
    args = SimpleNamespace(
        kp=2.0, kg=20.0, ks=209.8, bi=0.05, eta=0.5,
        km_bound=1.0, kc_bound=1.0, e_max=1.0, v_error_max=0.8,
        radius=1.20, controller_scale=100.0, max_accel=0.7,
        max_speed=0.35, kz=0.9, dz=0.5, height=0.8,
        max_vertical_speed=0.18, max_packet_age=0.25,
        min_event_interval=0.08,
    )
    assert N == 16 and W.shape == (16, 16)
    assert np.allclose(W, W.T)
    assert np.all((W > 0).sum(axis=1) == 3)
    assert np.allclose(ALPHA, 0.4626)
    assert np.allclose(np.linalg.norm(xy, axis=1), 1.8, atol=1e-5)
    min_sep = min(np.linalg.norm(p[i,:2]-p[j,:2]) for i in range(N) for j in range(i+1,N))
    assert min_sep > 0.69

    network = LogicalPacketNetwork(p, v, 0.2, 6, seed=10, implicit_ack=True)
    p_hat, v_hat = network.neighbour_estimates(0.0)
    controller = PaperInspiredCrazyflieController(args)
    controller.initialize(p)
    gbar, gdbar, sbar = controller.formation_terms(p, v, p_hat, v_hat)
    cmd = controller.velocity_setpoints(p, v, gbar, sbar, 0.05)
    assert cmd.shape == (16, 3) and np.isfinite(cmd).all()

    # Source 0 has links to agents 1, 15 and 8.
    for _ in range(3):
        network.broadcast(0, 0.1, p, v)
    probs = network.conditional_probabilities(0, 1)
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    trigger, lhs, rhs = network.ctc(0, 0.2, p, v, p_hat, v_hat, gbar[0], sbar[0], args)
    print("16-agent logic self-test passed")
    print("  Topology: ring neighbours +/-1 plus opposite agent +8")
    print("  Neighbours per agent:", int((W[0] > 0).sum()))
    print("  Weighted degree:", round(float(ALPHA[0]), 4))
    print("  Initial ring radius: 1.80 m")
    print("  Initial minimum separation:", round(float(min_sep), 3), "m")
    print("  Conditional probability sum:", round(sum(probs.values()), 9))
    print("  Velocity command array:", cmd.shape)

if __name__ == "__main__":
    main()
