#!/usr/bin/env bash
# Source this file. A second argument is not required; --hook-only skips activation.
M5_MAMBA_BIN="${M5_MAMBA_BIN:-}"
if [[ -z "${M5_MAMBA_BIN}" ]]; then
  for candidate in "${MAMBA_EXE:-}" /root/miniforge3/bin/mamba /root/miniconda3/bin/mamba /opt/conda/bin/mamba /root/autodl-tmp/axhome-tools/mamba/bin/mamba; do
    if [[ -n "${candidate}" && -x "${candidate}" ]]; then M5_MAMBA_BIN="${candidate}"; break; fi
  done
fi
if [[ -z "${M5_MAMBA_BIN}" ]]; then
  M5_MAMBA_BIN="$(type -P mamba || true)"
fi
if [[ -z "${M5_MAMBA_BIN}" ]]; then
  printf 'mamba is missing. Install it in your Conda base: conda install -n base -c conda-forge mamba -y\n' >&2
  return 1
fi
if [[ -z "${MAMBA_ROOT_PREFIX:-}" ]]; then
  if [[ -n "${CONDA_EXE:-}" ]]; then
    export MAMBA_ROOT_PREFIX="$("${CONDA_EXE}" info --base)"
  elif [[ -d /root/miniforge3 ]]; then
    export MAMBA_ROOT_PREFIX=/root/miniforge3
  elif [[ -d /root/miniconda3 ]]; then
    export MAMBA_ROOT_PREFIX=/root/miniconda3
  fi
fi
eval "$("${M5_MAMBA_BIN}" shell hook --shell bash)"
if [[ "${1:-}" != --hook-only ]]; then
  mamba activate pytorch
  [[ "${CONDA_DEFAULT_ENV:-}" == pytorch ]] || { printf 'Failed to activate pytorch\n' >&2; return 1; }
fi
