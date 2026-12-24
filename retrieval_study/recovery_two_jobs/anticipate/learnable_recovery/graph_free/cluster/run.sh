#!/bin/bash
# Run once per existing CPU allocation with distinct positive indices.
set -euo pipefail
stage=$(realpath "$1")
index=$2
slots=$3
[[ $index =~ ^[1-9][0-9]*$ && $slots =~ ^[1-9][0-9]*$ && -z ${SLURM_JOB_GPUS:-} ]]
source "$stage/cpu.sh" "$stage"
[[ -x venv/bin/python ]]
sha256sum --quiet -c manifest.sha256
site=$(python3 -B -c 'import json; print(json.load(open("config.json"))["site"])')
if [[ $site == cccl ]]; then
    exp="$(dirname "$stage")/recovery-hm-crl-cont-dec24-s3"
    export IMPORT_ROOT="$exp/cccl_hm_crl_eval/recovery-select-dec23-sweep"
    export RAW_ROOT="$exp/data"
    [[ -n ${SLURM_JOB_ID:-} && ${SLURM_CPUS_PER_TASK:-0} -ge $slots ]]
else
    [[ $site == uestc ]]
    export IMPORT_ROOT="$(dirname "$stage")/recovery-select-dec23-sweep"
    export RAW_ROOT="$(dirname "$stage")/navmatrix-241224a/raw"
fi
[[ -f "$IMPORT_ROOT/eval_import.py" ]]
export RECOVERY_CODE_DIR="$stage"
exec python3 -Bu pool.py "$index" "$slots"
