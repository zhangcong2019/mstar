#!/usr/bin/env bash
# Launch Pi0.5 with the CUDA paths needed by FlashInfer JIT on this machine.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

# This script launches mstar's native Pi0.5 server. Keep it on the mstar
# Conda environment. The separate openpi Conda environment is reserved for the
# OpenPI repository and should not be used here.
CONDA_ENV_NAME="${CONDA_ENV_NAME:-mstar}"
if [[ "${CONDA_ENV_NAME}" == "openpi" ]]; then
    echo "This script is for mstar; use CONDA_ENV_NAME=mstar. The openpi env is reserved for /home/cong/repo/openpi." >&2
    exit 1
fi
if [[ "${SKIP_CONDA_ACTIVATE:-0}" != "1" && "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV_NAME}" ]]; then
    if [[ -f "${HOME}/miniforge3/etc/profile.d/conda.sh" ]]; then
        # shellcheck source=/dev/null
        source "${HOME}/miniforge3/etc/profile.d/conda.sh"
        # The env's cuda-nvcc activation hook reads NVCC_PREPEND_FLAGS before
        # setting it, which trips `set -u`. Relax nounset just for activation.
        set +u
        conda activate "${CONDA_ENV_NAME}"
        set -u
    else
        echo "Conda is not initialized; run 'conda activate ${CONDA_ENV_NAME}' first, or set SKIP_CONDA_ACTIVATE=1." >&2
        exit 1
    fi
fi

DEVICES="${DEVICES:-0}"
PORT="${PORT:-8000}"
PI05_CACHE_DIR="${PI05_CACHE_DIR:-${HOME}/pi05}"
PI05_CONFIG="${PI05_CONFIG:-configs/pi05.yaml}"
TENSOR_PROTOCOL="${TENSOR_PROTOCOL:-SHM}"
LOG_LEVEL="${LOG_LEVEL:-INFO}"

CUDA_INCLUDE_DIR="${CUDA_INCLUDE_DIR:-${CONDA_PREFIX}/lib/python3.12/site-packages/nvidia/cu13/include}"
CUDA_STUB_DIR="${CUDA_STUB_DIR:-/usr/local/cuda-13.3/targets/x86_64-linux/lib/stubs}"
CUDA_DRIVER_LIB_DIR="${CUDA_DRIVER_LIB_DIR:-/usr/lib/x86_64-linux-gnu}"

export CPATH="${CUDA_INCLUDE_DIR}:${CPATH:-}"
export LIBRARY_PATH="${CUDA_DRIVER_LIB_DIR}:${CUDA_STUB_DIR}:${LIBRARY_PATH:-}"

mkdir -p "${PI05_CACHE_DIR}"

echo "[pi05] launching mstar server"
echo "  repo:    ${REPO_ROOT}"
echo "  env:     ${CONDA_DEFAULT_ENV:-unknown}"
echo "  devices: ${DEVICES}"
echo "  port:    ${PORT}"
echo "  cache:   ${PI05_CACHE_DIR}"
echo "  config:  ${PI05_CONFIG}"
echo "  tensor:  ${TENSOR_PROTOCOL}"
echo "  log:     ${LOG_LEVEL}"
echo "  cpath:   ${CUDA_INCLUDE_DIR}"
echo "  libpath: ${CUDA_DRIVER_LIB_DIR}:${CUDA_STUB_DIR}"

cmd=(mstar serve pi05 \
    --gpus "${DEVICES}" \
    --port "${PORT}" \
    --cache-dir "${PI05_CACHE_DIR}" \
    --config "${PI05_CONFIG}" \
    --tensor-comm-protocol "${TENSOR_PROTOCOL}" \
    --log-level "${LOG_LEVEL}")

if [[ "${LOG_STATS:-0}" == "1" ]]; then
    cmd+=(--log-stats)
fi
if [[ -n "${LOG_STATS_FILE:-}" ]]; then
    cmd+=(--log-stats-file "${LOG_STATS_FILE}")
fi

"${cmd[@]}"
