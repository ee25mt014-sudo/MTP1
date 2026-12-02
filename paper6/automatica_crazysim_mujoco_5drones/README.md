# Five-agent Automatica-inspired formation control on CrazySim + MuJoCo

This project runs **five Crazyflie SITL vehicles** inside CrazySim's MuJoCo
backend. MuJoCo simulates the Crazyflie bodies and the modified SITL firmware
closes the onboard flight-control loops. `automatica_crazysim.py` is the
host-side outer-loop formation and event-triggered communication controller.

## What is retained and what changes for five agents

The original Automatica example uses six ships. A five-drone system cannot
retain the exact six-node graph or hexagonal target. This version keeps the
paper's two edge-weight values and constructs a symmetric five-node cyclic
graph: each drone has two adjacent neighbours with weight `0.185` and two
second-nearest neighbours with weight `0.0926`. The target geometry is a regular
pentagon. The controller retains pairwise formation errors, the formation
potential, constant-velocity packet extrapolation, Bernoulli logical packet
loss, finite `kappa` estimator bank, piggyback implicit acknowledgements,
conditional error moments, the algebraic shape of CTC (54), event-triggered
broadcasts and communication statistics.

The following paper gains remain defaults: `kp=2`, `kg=20`, `ks=209.8`, and
`bi=1/kg`. This is an adaptation, not an exact reproduction of the paper's
six-ship experiment: the Cybership II marine model and its convergence proof do
not transfer directly to Crazyflie quadrotors. The `km_bound`, `kc_bound`, and
`eta` values are tunable surrogate parameters, not measured Crazyflie bounds.

## Altitude overshoot correction

The previous takeoff used repeated absolute position setpoints. Your telemetry
showed all six drones overshooting the 0.80 m target to approximately 1.15 m;
the original safety envelope ended at 1.15 m, so a small additional overshoot
caused the controller to abort. This version changes the takeoff to a bounded
vertical-velocity PD loop using measured altitude and vertical speed. It waits
for the drones to settle near the requested height before starting XY
formation control. The runtime altitude guard is still enabled and reports
measured altitudes and the permitted range if it trips. The default hard band is
`0.35 m` to `1.25 m` for a `0.80 m` target.

## CrazySim setup

Use Ubuntu or Ubuntu under WSL2; the CrazySim setup and launch scripts use Bash
and Linux build tools. From this project directory:

```bash
chmod +x setup_crazysim_ubuntu.sh run_mujoco.sh
./setup_crazysim_ubuntu.sh "$HOME/CrazySim"
source "$HOME/CrazySim/.venv/bin/activate"
```

The setup script clones CrazySim recursively, installs dependencies, creates a
virtual environment, installs MuJoCo and Python requirements, installs the
CrazySim-compatible `cflib` from source, initializes the MuJoCo drone-model
submodule and builds the SITL firmware. CrazySim's modified firmware is for
software-in-the-loop; do not flash it to real Crazyflies.

Check the host-side algorithm without starting MuJoCo:

```bash
python3 test_algorithm.py
```

## Run five drones

Terminal 1 — launch MuJoCo:

```bash
./run_mujoco.sh
```

The launcher loads the five coordinates from `automatica_pentagon_5.txt` and
starts five SITL instances. The default model is `cf2x_L250`; use
`CRAZYFLIE_MODEL=cf2x_T350 ./run_mujoco.sh` for the thrust-upgrade model.

Terminal 2 — start the controller in the same project directory and Python
virtual environment:

```bash
python3 automatica_crazysim.py --live-plot --packet-loss 0
```

The default controller URIs are `udp://127.0.0.1:19850` through
`udp://127.0.0.1:19854`. Do not start the controller until all five MuJoCo
vehicles have launched.

After verifying stable takeoff and formation with no logical packet loss, try:

```bash
python3 automatica_crazysim.py --live-plot --packet-loss 0.2 --kappa 6
```

Useful options include `--duration`, `--radius`, `--height`, `--takeoff-duration`,
`--takeoff-kz`, `--takeoff-dz`, `--max-speed`, `--max-accel`, `--no-ack`, and
`--output`. Use `python3 automatica_crazysim.py --help` for the complete list.

## Outputs

The controller writes `formation_potential.csv`, `trajectories.csv`,
`communication_events.csv`, `target_pentagon.csv`, and `summary.txt` to the
selected output directory. With `--live-plot`, it also saves
`crazysim_live_graph.png` containing XY trajectories and the target pentagon,
formation potential, and event-triggered broadcasts.

## Important technical limitations

- Packet loss is applied to the host-side logical neighbour-state network;
  cflib command and telemetry channels are not deliberately dropped.
- A single host process maintains all five agents' local information sets and
  computes their outputs. This is distributed-law emulation, not five
  independent firmware-resident controllers exchanging peer packets.
- The paper's Cybership II inertia, Coriolis and damping matrices are not used.
  MuJoCo and the Crazyflie SITL firmware supply the quadrotor plant and inner
  loops; the host supplies bounded planar velocity commands and a separate
  altitude loop.
- The paper's marine stability theorem is not automatically valid for this
  quadrotor adaptation. Treat the CTC-shaped trigger as an experimental
  algorithm until Crazyflie-specific bounds and a stability analysis are
  established.
- The included logic self-test checks dimensions, network probabilities and
  finite controller outputs. It does not prove the full CrazySim/MuJoCo flight
  has been tested on your machine.
