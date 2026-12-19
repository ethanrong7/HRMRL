#!/usr/bin/env bash
# Run one matched HIQL experiment from either frozen sweep roster.
set -euo pipefail
usage() {
    echo 'Usage: bash run.sh {smoke|serial-smoke|pipeline|train|eval} INDEX DATA_DIR OUTPUT_ROOT'
    echo 'HIQL_SEED=3 uses indices 0–11, HIQL_SEED=4 uses 0–7. Set HIQL_PYTHON for Python.'
}
if [[ $# -eq 1 && ( "$1" == --help || "$1" == -h ) ]]; then
    usage
    exit 0
fi
if [[ $# -ne 4 ]]; then
    usage >&2
    exit 2
fi
mode=$1
index=$2
case "${HIQL_SEED:-3}" in
    3) schedule=sweep.tsv; [[ "$index" =~ ^([0-9]|1[01])$ ]] || exit 2 ;;
    4) schedule=seed4/sweep.tsv; [[ "$index" =~ ^[0-7]$ ]] || exit 2 ;;
    *) usage >&2; exit 2 ;;
esac
[[ "$mode" =~ ^(smoke|serial-smoke|pipeline|train|eval)$ ]] || { usage >&2; exit 2; }
data=$(cd "$3" && pwd)
mkdir -p "$4"
stage=$(cd "$4" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
python=${HIQL_PYTHON:-python}
# Resolve relative executables before changing directory.
if [[ "$python" == */* ]]; then python=$(cd "$(dirname "$python")" && pwd)/$(basename "$python"); fi
cd "$here"
[[ -f RLC/impls/agents/hiql.py && -d "$repo/HRP/ogbench" ]] || {
    echo 'Fetch the verified upstream sources before running the study.' >&2
    exit 1
}
IFS=$'\t' read -r dataset arm seed < <(sed -n "$((index+1))p" "$schedule")
[[ "$seed" == "${HIQL_SEED:-3}" ]]
export PYTHONPATH="$here/RLC:$here/RLC/impls:$repo/HRP:$here"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export JAX_ENABLE_X64=0 JAX_THREEFRY_PARTITIONABLE=false JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_PREALLOCATE=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=disable OGBENCH_DATASET_DIR="$data"
backend=cpu
[[ "$mode" == train ]] && backend=cuda
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$stage/jax-cache/$backend}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$stage/cuda-cache}"
mkdir -p "$JAX_COMPILATION_CACHE_DIR" "$CUDA_CACHE_PATH"
out="$stage/runs/$dataset/$arm"
args=(--dataset "$dataset" --arm "$arm" --seed "$seed" --data "$data")
if [[ "$mode" == train ]]; then
    export JAX_PLATFORMS=cuda
    if [[ ${SLURM_JOB_ID:-} =~ ^[0-9]+$ ]]; then
        mkdir -p "$stage/logs"
        "$python" -u check_gpu.py | tee "$stage/logs/device-$SLURM_JOB_ID.json"
    else
        "$python" -u check_gpu.py
    fi
    "$python" -u train.py "${args[@]}" --out "$out" --prefetch-batches 16 --metric-check-interval 32
    test -s "$out/completion.json"
else
    export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=''
    if [[ "$mode" == eval ]]; then
        test -s "$out/completion.json"
        for ((update=100000; update<=1000000; update+=100000)); do
            "$python" -u evaluate.py "${args[@]}" --out "$out" --update "$update"
        done
    elif [[ "$mode" == pipeline ]]; then
        "$python" -u check_pipeline.py "$stage" "$data" "$index"
    else
        group=prefetch
        settings=(--prefetch-batches 16 --metric-check-interval 32)
        if [[ "$mode" == serial-smoke ]]; then
            group=serial
            settings=(--prefetch-batches 0 --metric-check-interval 1)
        fi
        out="$stage/smoke/$group/$dataset/$arm"
        "$python" -u train.py "${args[@]}" --out "$out" --smoke --resume-test "${settings[@]}"
        "$python" -u evaluate.py "${args[@]}" --out "$out" --smoke --update 2
    fi
fi
