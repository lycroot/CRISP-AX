#!/usr/bin/env bash
# Explicit environment setup for the original run versions. No training starts.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/activate_env.sh" --hook-only
if mamba activate pytorch; then
  mamba install -n pytorch -c conda-forge 'python=3.12.3' pip -y
else
  mamba create -n pytorch -c conda-forge 'python=3.12.3' pip -y
fi
mamba activate pytorch
python -m pip install 'torch==2.8.0' 'torchvision==0.23.0' --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'numpy==2.5.0' 'matplotlib==3.10.5' 'av==17.1.0' 'Pillow==11.3.0'
python -m pip check
cd -- "${SCRIPT_DIR}"
python -B -c 'import run_m5; print(run_m5.environment())'
printf 'Environment ready. Run launch_4090.sh with the dataset root.\n'
