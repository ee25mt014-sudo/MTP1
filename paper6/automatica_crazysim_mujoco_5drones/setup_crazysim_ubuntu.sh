#!/usr/bin/env bash
set -euo pipefail

DEST="${1:-$HOME/CrazySim}"
if [ -d "$DEST/.git" ]; then
  echo "CrazySim already exists at $DEST"
else
  git clone --recursive https://github.com/gtfactslab/CrazySim.git "$DEST"
fi

cd "$DEST"
git submodule update --init --recursive

sudo apt-get update
sudo apt-get install -y git cmake build-essential python3-venv python3-pip

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install mujoco numpy matplotlib jinja2 tomli

# CrazySim's documented UDP transport support is available from cflib source.
if [ ! -d crazyflie-lib-python/.git ]; then
  git clone https://github.com/bitcraze/crazyflie-lib-python.git
fi
python -m pip install -e ./crazyflie-lib-python

# Initialize MuJoCo drone mesh/model submodule.
cd crazyflie-firmware
git submodule update --init --recursive tools/crazyflie-simulation/simulator_files/mujoco/drone-models

# Build CrazySim's modified SITL firmware.
mkdir -p sitl_make/build
cd sitl_make/build
cmake ..
make -j"$(nproc)" all

echo
echo "CrazySim setup complete."
echo "Activate environment: source '$DEST/.venv/bin/activate'"
echo "Copy this project's spawn file into:"
echo "  $DEST/crazyflie-firmware/tools/crazyflie-simulation/drone_spawn_list/"
echo "Then run this project's run_mujoco.sh."
