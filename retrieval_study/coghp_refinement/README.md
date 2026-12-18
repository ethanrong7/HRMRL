# CoGHP and HRM reproducibility

The 100k sweep compares the original CoGHP planner with three passes through the same high-actor Mixer. Both arms use matched seed-0 initialization, offline batches, parameters and training objectives. The 300k sweep compares CoGHP with a joint feedforward planner and the original H4/L2/M3 HRM planner. It checkpoints at 100k, 200k and 300k and evaluates the first and last checkpoints. Both sweeps use public state-based OGBench v0 datasets, batch size 256 and 50 matched resets for each of five official goals.

## Setup

Use Python 3.12 on an NVIDIA CUDA-compatible Linux system for training. The CPU requirements also support smoke checks and evaluation on a compatible machine. The original training hardware was a single RTX 5090. Run these commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r retrieval_study/cuda_5090/requirements.txt
```

For CPU-only checks, install `retrieval_study/cuda_5090/requirements-cpu.txt` instead. Before running Scene or Cube manipulation experiments, fetch their public simulator assets with `python HRP/fetch_assets.py`. Locomaze does not require this additional step.

Set the numerical environment once per shell.

```bash
export JAX_ENABLE_X64=0 JAX_THREEFRY_PARTITIONABLE=false
export JAX_DEFAULT_MATMUL_PRECISION=highest XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=disable
study=retrieval_study/coghp_refinement
```

The public archive downloader verifies SHA-256 for each of the 14 training files used by either sweep. Download one or more datasets using repeated `--dataset` flags, or omit the flag to download all 14. The sweep runners maintain an archive inventory in the chosen data directory.

## 100k sweep

The following example reproduces the AntMaze Medium Stitch row. Remove `--only` to run the 13 datasets listed in [sweep_profiles.py](sweep_profiles.py), after downloading all required archives.

```bash
dataset=antmaze-medium-stitch-v0
python retrieval_study/cuda_5090/prepare_data.py --data data --dataset "$dataset"
python "$study/sweep.py" inventory --data data --out runs/100k --only "$dataset"

# Optional two-update CPU training and paired rollout check.
python "$study/sweep.py" smoke --data data --out runs/smoke-100k --only "$dataset"

CUDA_VISIBLE_DEVICES=0 python "$study/sweep.py" train --data data --out runs/100k --only "$dataset"
python "$study/sweep.py" evaluate --data data --out runs/100k --only "$dataset"
```

Training checkpoints are at updates 50k and 100k. Evaluation uses the final checkpoint and the official environment horizon. Evaluation automatically runs on CPU with matched task, reset and actor seeds, including the manipulation action-space reset logic. Results include `runs/100k/sweep.tsv` and per-dataset paired outcomes, training records and compact trajectories.

## 300k sweep

The seven-dataset comparison uses AntMaze Medium/Large/Giant Navigate, HumanoidMaze Medium/Large/Giant Navigate and Scene Play. Each invocation trains the three arms for one selected dataset. For example:

```bash
dataset=antmaze-large-navigate-v0
python retrieval_study/cuda_5090/prepare_data.py --data data --dataset "$dataset"
python "$study/hrm300k.py" inventory --data data --out runs/300k --dataset "$dataset"

# Optional two-update CPU training and paired rollout check.
JAX_PLATFORMS=cpu python "$study/hrm300k.py" train --data data --out "runs/smoke-300k/$dataset" --dataset "$dataset" --smoke --cpu-smoke
JAX_PLATFORMS=cpu python "$study/hrm300k.py" evaluate --data data --out "runs/smoke-300k/$dataset" --dataset "$dataset" --smoke --update 2

CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda python "$study/hrm300k.py" train --data data --out "runs/300k/$dataset" --dataset "$dataset"
for update in 100000 300000; do
  JAX_PLATFORMS=cpu python "$study/hrm300k.py" evaluate --data data --out "runs/300k/$dataset" --dataset "$dataset" --update "$update"
done
python "$study/hrm300k.py" summarize --data data --out runs/300k
```

Repeat for every requested dataset. The 300k runner retains three waypoint slots and uses matched training seeds, waypoint spacing and per-task discounts. Its fixed agent configurations are the JSON profiles in `HRP/configs`.

## Results and resume

Select a new output directory for model or source changes. Reissuing the same training invocation resumes from the last verified checkpoint with its optimizer, model RNG and sampler RNG. Each new run records fingerprints of the included source and public archive. The checkpoint's source identifier is a deterministic local content hash, so a Git checkout is unnecessary. Published evaluation differences and bootstrap intervals quantify paired reset uncertainty for one training seed. Independently fitted seeds are required to estimate training variability.
