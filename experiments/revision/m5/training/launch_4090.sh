#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATASET_ROOT="${1:-${DATASET_ROOT:-}}"
if [[ -z "${DATASET_ROOT}" ]]; then
  printf 'Usage: bash launch_4090.sh /absolute/path/to/CRISP-AX\n' >&2
  exit 2
fi
RESULTS_ROOT="${RESULTS_ROOT:-/root/autodl-tmp/runs/crisp-m5-excluded}"
CSI_CACHE_ROOT="${CSI_CACHE_ROOT:-/root/autodl-tmp/crisp-m5-csi-cache}"
VIDEO_CACHE_ROOT="${VIDEO_CACHE_ROOT:-/root/autodl-tmp/crisp-m5-video-cache}"
source "${SCRIPT_DIR}/activate_env.sh"
python -u -B "${SCRIPT_DIR}/run_m5.py" prepare --dataset-root "${DATASET_ROOT}" \
  --output-root "${RESULTS_ROOT}" --csi-cache-root "${CSI_CACHE_ROOT}" --video-cache-root "${VIDEO_CACHE_ROOT}"
python -u -B "${SCRIPT_DIR}/run_m5.py" train --output-root "${RESULTS_ROOT}"
python -u -B "${SCRIPT_DIR}/run_m5.py" pack --output-root "${RESULTS_ROOT}"
