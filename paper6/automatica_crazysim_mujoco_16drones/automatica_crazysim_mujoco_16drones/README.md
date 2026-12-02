# 16-agent Automatica-inspired formation control — CrazySim + MuJoCo

This project configures **16 Crazyflie SITL vehicles** in CrazySim's MuJoCo backend and runs the host-side formation/event-triggered controller. It is an engineering adaptation of Viel et al., *Automatica* 141 (2022), 110215; it is not an exact reproduction of the paper's six-ship plant or stability proof.

## 16-agent geometry and communication graph

- Initial deployment: regular 16-gon of radius 1.80 m, centred at the origin.
- Spawn order: counter-clockwise angular order, aligned with the target-agent indices.
- Target: regular 16-gon, radius 1.20 m, at the centroid measured from telemetry.
- Adjacent target spacing: `2 * 1.2 * sin(pi/16) = 0.468 m` approximately.
- Communication graph: each agent communicates with ring neighbours `i-1` and `i+1` (weight 0.185 each), plus the opposite agent `i+8` (weight 0.0926).
- Every agent has 3 neighbours; the weighted degree is 0.4626, matching the six-agent example's total row weight.

The initial 1.80 m ring contracts radially to the 1.20 m target ring, keeping agent angular order aligned and avoiding unnecessary crossing paths during the initial formation transition. The ring-plus-opposite topology is a deliberate connected generalization for 16 agents. It is not a topology or theorem result supplied by the paper. Validate it experimentally before making performance or stability claims.

## What is retained and what is adapted

Retained in the host-side algorithm: pairwise formation error and potential, constant-velocity neighbour prediction, Bernoulli logical packet losses, finite `kappa` hypothesis bank, piggybacked implicit acknowledgements, conditional estimation-error moments, the algebraic structure of CTC (54), event-triggered broadcasts, communication statistics, CSV output, and optional live plotting in a separate process.

Adapted for Crazyflie: XY positions are the formation state; altitude has a separate feedback loop; the outer loop produces bounded world-frame velocity setpoints; CrazySim SITL firmware closes the inner flight-control loops and MuJoCo simulates the quadrotor plant. The Cybership II matrices and marine computed-force controller are not used. The paper's `kM`/`kC` constants are ship-model bounds, not Crazyflie bounds. The CTC is paper-shaped and uses configurable surrogate bounds; the paper's ship stability theorem does not automatically apply to this quadrotor system.

Logical packet loss affects the simulated neighbour-state network only. It does not intentionally drop CrazySim's physical command/telemetry UDP packets. The host emulates all 16 local information sets; this is not onboard peer-to-peer firmware decentralization.

## Install and launch

Assumes CrazySim is installed at `~/CrazySim` and its modified SITL firmware is built. The launcher uses the CrazySim text spawn-list interface.

Terminal 1:

```bash
cd ~/CrazySim/crazyflie-firmware/paper6/automatica_crazysim_mujoco_16drones
chmod +x run_mujoco.sh
./run_mujoco.sh
```

Terminal 2:

```bash
source ~/CrazySim/.venv/bin/activate
cd ~/CrazySim/crazyflie-firmware/paper6/automatica_crazysim_mujoco_16drones
python3 test_algorithm.py
python3 automatica_crazysim.py --live-plot --packet-loss 0
```

After confirming stable flight and no safety-guard trips, stop the run cleanly and test logical packet loss:

```bash
python3 automatica_crazysim.py --live-plot --packet-loss 0.2
```

The controller connects to cflib UDP ports `19850` through `19865`; the CrazySim firmware side uses ports `19950` through `19965`. The launcher defaults to model `cf2x_T350`, matching the model in the user's successful eight-agent startup log. Change with `CRAZYFLIE_MODEL` if required by the local build.

## 16-agent runtime tuning

- Start with `--packet-loss 0` before enabling packet loss.
- Default host control period is 0.05 s (20 Hz); do not reduce it until the 16-agent loop sustains real time.
- Live plotting runs in a separate process with a bounded queue and drops stale plot frames rather than blocking the control loop.
- Plot refresh defaults to every 5 samples; use `--plot-every 10` if visualization load is high.
- Keep altitude, XY workspace, telemetry freshness, and inter-agent separation guards enabled.
- If the workspace guard trips, inspect measured positions and the spawn file; do not disable the guard to force a run.
- Close any old CrazySim/MuJoCo and firmware processes before starting another swarm. Do not run two launchers using the same UDP ports.

## Outputs

The controller writes `formation_potential.csv`, `trajectories.csv`, `communication_events.csv`, `target_16gon.csv`, and `summary.txt` into `crazysim_results/`. With `--live-plot`, it also saves `crazysim_live_graph.png`.

## Verification limits

The included self-test validates dimensions, graph symmetry/connectivity structure, probability normalization, and finite controller outputs. It does not run MuJoCo. A successful launcher startup confirms SITL connectivity, not closed-loop formation performance. Full 16-drone flight behaviour must be verified on the user's machine. CrazySim's modified firmware is for SITL; do not flash it onto physical Crazyflie hardware.
