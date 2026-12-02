#!/usr/bin/env bash
set -euo pipefail

CS_ROOT="${CRAZYSIM_ROOT:-$HOME/CrazySim}"
FW="$CS_ROOT/crazyflie-firmware"
SPAWN_NAME="automatica_16_spawn.txt"
MODEL="${CRAZYFLIE_MODEL:-cf2x_T350}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -d "$FW" ]; then
  echo "CrazySim firmware not found at $FW" >&2
  echo "Set CRAZYSIM_ROOT or install CrazySim first." >&2
  exit 1
fi
SPAWN_DIR="$FW/tools/crazyflie-simulation/drone_spawn_list"
mkdir -p "$SPAWN_DIR"
cp "$HERE/$SPAWN_NAME" "$SPAWN_DIR/$SPAWN_NAME"

cd "$FW"
echo "Starting 16 Crazyflie SITL vehicles in MuJoCo (model: $MODEL)."
echo "Firmware ports: 19950-19965; cflib ports: 19850-19865."
echo "Spawn file: $SPAWN_DIR/$SPAWN_NAME"
echo "Start automatica_crazysim.py in a second terminal after all agents connect."
bash tools/crazyflie-simulation/simulator_files/mujoco/launch/sitl_multiagent_text.sh \
  -m "$MODEL" -f "$SPAWN_NAME" "$@"
