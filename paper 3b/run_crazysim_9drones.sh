#!/usr/bin/env bash
# Launch the MuJoCo CrazySim scene with nine agent positions for the Chapter 4 adaptation.
# The nine SITL firmware processes still need to be started using your existing workflow.
set -euo pipefail

SIM="tools/crazyflie-simulation/simulator_files/mujoco/crazysim.py"
if [[ ! -f "$SIM" ]]; then
  echo "Could not find $SIM. Run this script from the crazyflie-firmware repository root." >&2
  exit 1
fi

python3 "$SIM" --vis --agents \
  "0.0,0.0" \
  "0.5,0.0" \
  "0.353553,0.353553" \
  "0.0,0.5" \
  "-0.353553,0.353553" \
  "-0.5,0.0" \
  "-0.353553,-0.353553" \
  "0.0,-0.5" \
  "0.353553,-0.353553"
