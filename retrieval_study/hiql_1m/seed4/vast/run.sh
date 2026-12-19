#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
export STAGE=$PWD
exec 8>runner.lock
flock -n 8 || exit 1
export PYTHONPATH="$STAGE/code/RLC:$STAGE/code/RLC/impls:$STAGE/code/HRP:$STAGE/code"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export JAX_ENABLE_X64=0 JAX_THREEFRY_PARTITIONABLE=false JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=disable OGBENCH_DATASET_DIR="$STAGE/data"
export CUDA_CACHE_PATH="$STAGE/cuda-cache"
export TZ=UTC
unset LD_PRELOAD XLA_FLAGS JAX_PLATFORMS
mkdir -p "$CUDA_CACHE_PATH" "$STAGE/logs" "$STAGE/runs" "$STAGE/smoke"
cd code
sha256sum -c --quiet code.sha256
cd ..
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l) == 1 ]]
[[ $(nvidia-smi --query-gpu=name --format=csv,noheader) == *"RTX 5090"* ]]
for i in $(seq 1 360); do
    [[ -f deps.ok && -f data/antmaze-giant-navigate-v0.npz ]] && break
    sleep 5
done
test -f deps.ok
.venv/bin/python -m pip check
.venv/bin/python -u driver.py
