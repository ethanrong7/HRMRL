#!/usr/bin/env bash
set -euo pipefail
mode=$1
index=${SLURM_ARRAY_TASK_ID:?}
bash run.sh "$mode" "$index" "$2" "$3"
if [[ "$mode" == smoke ]]; then
    "$HIQL_PYTHON" verify.py "$3" --seed 4 --index "$index"
fi
