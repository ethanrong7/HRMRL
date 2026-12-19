# HIQL high actor replication at seed 4

[GPU results](../../../results/hiql/) · [Seed 3 protocol](../README.md) · [Eight training rows](sweep.tsv)

We repeated the high-actor comparison at training seed 4. Vanilla and HRM high use the same feedforward low actor. The full training schedule, evaluation seed 193007, 250 paired starts per checkpoint, optimizer and data match seed 3. The high actor uses H2/L1, 512-dimensional states and one-step gradients. On each map we compare the 800k, 900k and 1M average and also report 1M separately.

| Row indices | Navigate v0 | Original hardware |
| --- | --- | --- |
| 0, 1 | AntMaze Large | Lab RTX 4090 |
| 2, 3 | AntMaze Giant | Rented RTX 5090 |
| 4, 5 | HumanoidMaze Large | Rented RTX 5090 |
| 6, 7 | PointMaze Giant | Rented RTX 5090 |

The even row is vanilla and the odd row is HRM high. The two lab runs finished first. The remaining six ran sequentially on the rental with CPU evaluation in parallel. The first scoring process reached its file descriptor limit after 20 evaluations. The updated worker launches a fresh process per checkpoint and validates existing outputs on restart.

## Run individual rows

Start in `retrieval_study/hiql_1m` after the [source and dataset setup](../README.md). Use a dedicated seed 4 output directory. This example selects the AntMaze Large baseline on one available device.

```bash
export HIQL_SEED=4
bash run.sh smoke 0 data work/seed4
python verify.py work/seed4 --seed 4 --index 0
CUDA_VISIBLE_DEVICES=0 bash run.sh train 0 data work/seed4
bash run.sh eval 0 data work/seed4
python seed4/report.py work/seed4
```

For Slurm, [queue.sh](queue.sh) is a portable alternative for **all eight rows**. It requests one GPU per trainer, limits the training array to one concurrent task and uses CPU jobs for smoke tests and scoring. Set any site-specific partition or account through the scheduler environment. Run `bash seed4/queue.sh data work/seed4-slurm` with a new destination. [gpu_summary.py](../gpu_summary.py) summarizes the resulting GPU logs.

## Recreate the six-run RTX 5090 worker

This option covers rows 2–7 only. Choose either the full Slurm array or the split workflow so the six fits run once. After fetching the pinned RLC sources, run the following in the study directory. The builder checks each of the 100 [manifest entries](vast/code.sha256) before creating a new worker. It stages the exact trainer, simulator, evaluator, source dependencies, schedule and reference data without packaging any training datasets.

```bash
python seed4/vast/make_bundle.py work/worker
```

On a dedicated one-GPU Linux host, from the staged worker directory, use Python 3.12 and an RTX 5090 with a compatible driver.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check && touch deps.ok
bash fetch.sh
bash run.sh
```

Run `bash score.sh` in another terminal from the same worker directory. Set `SCORE_CPUS=8-11` to reproduce the original CPU affinity if those cores are available. The scoring worker reads only published checkpoint files and verifies the trained model, file hashes and evaluation starts. A worker-only report has six fits. The full seed 4 audit also needs the two lab runs.

## Back up and compare local results

The optional [backup helper](vast/backup.sh) uses an existing SSH alias and known host key. It copies worker results to a local directory and leaves remote files in place. For a split deployment, put the two AntMaze Large run directories under `backup/runs/antmaze-large-navigate-v0/` as well. The full backup audit requires all eight fits and both completion markers. It reads the rental weights and arrays as bytes and writes a local verification manifest.

```bash
bash seed4/vast/backup.sh YOUR_SSH_ALIAS /path/to/worker work/backup
python seed4/report.py work/backup --require-complete
python seed4/vast/verify_backup.py work/backup
```

Use the [comparison script](../compare.py) to export the measurements from a complete seed 3 directory and a complete or partial seed 4 backup. Each input must contain `runs/`. Keep the output separate. The export validates source, datasets, episodes, task scores and paired starts. It omits weights, observations, machine identifiers and raw logs. Running it without `--export` audits the repository snapshot offline.

```bash
python compare.py --export work/seed3 work/backup --folder work/tables
python compare.py --folder work/tables
```
