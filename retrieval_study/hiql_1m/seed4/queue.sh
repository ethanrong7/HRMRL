#!/usr/bin/env bash
# Submit a portable Slurm array per stage. The dependent scorer runs on CPU.
set -euo pipefail
umask 077
if [[ $# != 2 ]]; then
    echo 'Usage: bash seed4/queue.sh DATA_DIR FRESH_OUTPUT_DIR' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")/.." && pwd)
data=$(cd "$1" && pwd)
mkdir "$2"
stage=$(cd "$2" && pwd)
export HIQL_SEED=4 HIQL_PYTHON=${HIQL_PYTHON:-$(command -v python)}
mkdir "$stage/logs"
submit() {
    local mode=$1 result
    shift
    result=$(sbatch --parsable --chdir="$here" --nodes=1 --ntasks=1 --array=0-7%1 \
        --job-name="hiql4-$mode" --output="$stage/logs/$mode-%A-%a.log" \
        "$@" "$here/seed4/worker.sh" "$mode" "$data" "$stage")
    printf '%s\n' "${result%%;*}"
}
smoke=$(submit smoke --cpus-per-task=5 --mem=14G --time=00:20:00)
echo "Smoke $smoke"
train=$(submit train --dependency="afterok:$smoke" --gres=gpu:1 --cpus-per-task=6 --mem=32G --time=04:00:00)
echo "Train $train"
submit eval --dependency="aftercorr:$train" --cpus-per-task=6 --mem=24G --time=04:00:00
