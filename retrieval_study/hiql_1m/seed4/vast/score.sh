#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
exec 9>score.lock
flock -n 9 || exit 1
export STAGE=$PWD
export PYTHONPATH="$STAGE/code/RLC:$STAGE/code/RLC/impls:$STAGE/code/HRP:$STAGE/code"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export JAX_ENABLE_X64=0 JAX_THREEFRY_PARTITIONABLE=false JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=disable OGBENCH_DATASET_DIR="$STAGE/data" JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" TZ=UTC
export JAX_COMPILATION_CACHE_DIR="$STAGE/jax-cache/score"
unset LD_PRELOAD XLA_FLAGS
until test -s runs/antmaze-giant-navigate-v0/vanilla/run.json; do sleep 5; done
if [[ -n ${SCORE_CPUS:-} ]]; then
    exec taskset -c "$SCORE_CPUS" .venv/bin/python -u score.py
fi
exec .venv/bin/python -u score.py
