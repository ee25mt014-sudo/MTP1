#!/usr/bin/env bash
set -euo pipefail

CS_ROOT="${CRAZYSIM_ROOT:-$HOME/CrazySim}"
FW="$CS_ROOT/crazyflie-firmware"
SPAWN_NAME="automatica_pentagon_5.txt"
MODEL="${CRAZYFLIE_MODEL:-cf2x_L250}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -d "$FW" ]; then
  echo "CrazySim not found at $CS_ROOT"
  echo "Run setup_crazysim_ubuntu.sh first or set CRAZYSIM_ROOT."
  exit 1
fi

SPAWN_DIR="$FW/tools/crazyflie-simulation/drone_spawn_list"
mkdir -p "$SPAWN_DIR"
cp "$HERE/automatica_pentagon_5.txt" "$SPAWN_DIR/$SPAWN_NAME"

cd "$FW"
echo "Starting five Crazyflie SITL vehicles in MuJoCo (model: $MODEL)."
echo "In a second terminal run automatica_crazysim.py."
echo "MuJoCo model: cf2x_T350. Add launch flags after this script, e.g."
echo "  --sensor-noise --ground-effect --downwash --wind-speed 0.5 --turbulence light"
bash tools/crazyflie-simulation/simulator_files/mujoco/launch/sitl_multiagent_text.sh \
  -m "$MODEL" -f "$SPAWN_NAME" "$@"
