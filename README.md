# HRMRL

**[Offline recovery for frozen policies](retrieval_study/recovery/)** · [45 task and policy comparisons](retrieval_study/recovery_two_jobs/anticipate/learnable_recovery/graph_free/ablation5/analysis/results/MATRIX.md) · [Controller examples](retrieval_study/recovery_two_jobs/anticipate/learnable_recovery/graph_free/USING.md) · [Paired verification](retrieval_study/recovery_two_jobs/anticipate/learnable_recovery/graph_free/README.md)

The recovery study tests whether a short detour drawn from offline experience helps HIQL, CRL and SAW. Across 15 navigation datasets, the symmetric controller reached 50.48% average success versus 35.44% unaided. The advantage over triggered TTGS-L2 was concentrated in PointMaze.

## Recurrent policy experiments

**Where does recurrent computation help a hierarchical policy?** This repository studies Hierarchical Reasoning Models (HRM) in offline goal-conditioned reinforcement learning. The high actor proposes waypoints. The low actor turns a waypoint and the current state into a motor action. We test the two placements separately in HIQL and CoGHP on OGBench.

[**HIQL GPU results**](results/hiql/) · [**HIQL placement study**](retrieval_study/hiql_1m/) · [**CoGHP experiments**](retrieval_study/coghp_refinement/) · [**Pilot findings**](results/pilots.md) · [**Source attribution**](NOTICE.md)

## Set up Python without downloading OGBench

Use Python 3.12 on macOS or Linux. From the repository root, choose **one** of the following. Both options install Python dependencies, use the bundled simulator code and check model imports. They leave datasets, simulator meshes and upstream HIQL sources untouched.

### No local datasets yet

You can inspect the models and reproduce the published tables immediately.

```bash
bash setup.sh --no-data
source .venv-no-data/bin/activate
python verify_results.py
```

### Existing datasets

Replace the example directory with the one containing your OGBench training archives.

```bash
bash setup.sh --data-dir "$HOME/.ogbench/data"
source .venv/bin/activate
export OGBENCH_DATASET_DIR="$VIRTUAL_ENV/ogbench-data"
```

Setup creates links to your local archives in the environment. Pass `"$OGBENCH_DATASET_DIR"` as the data directory in the experiment commands. Rerun setup to link additional files. Keep the original archives outside the virtual environment.

### Training prerequisites

The default is CPU. Add `--cuda` to either setup command on a Linux machine with an NVIDIA driver for CUDA 12 training. The [HIQL runner](retrieval_study/hiql_1m/) also needs its pinned upstream source. From that directory, `python fetch_upstream.py` without a dataset flag fetches only the source and verifies the bundled simulator files. Dataset downloads and training are separate steps.

## What the experiments show

### HIQL on four navigation maps

[The December 19 GPU snapshot](results/hiql/) covers all three actor placements at seed 3 and the high-actor replication against vanilla HIQL at seed 4. Each fit targets 1M updates. We report both the prespecified 800k–1M mean and the final checkpoint, with every available evaluation at 100k intervals.

On AntMaze Giant the high actor improved late success over vanilla by **6.53 percentage points at seed 3** and **3.87 at seed 4**. On AntMaze Large the differences were +1.60 and −0.27 points. These comparisons change actor capacity and compute alongside recurrence. The [results table](results/hiql/README.md) tracks evaluation coverage for each model.

### CoGHP pilot

The clearest positive high-actor result came on **AntMaze Large Navigate**, where HRM reached 237 of 250 goals at 300k updates. On the primary test, **AntMaze Giant Navigate**, it reached 75 of 250. That was eight more successes than the joint feedforward planner and 94 fewer than standard CoGHP. The result did not meet the prespecified advancement criterion. Each comparison uses one trained seed. The 250 resets measure variation across evaluation starts.

### High actor on CoGHP at 300k

All entries are success percentages from five goals and 50 matched resets per goal. The three policies train end to end. Standard CoGHP generates a reverse chain. Joint feedforward and HRM predict three waypoints together. Their comparison isolates the change in planner core, with additional computation in HRM. H4/L2 describes the internal cycle schedule and M3 is the number of waypoint slots.

| OGBench dataset | CoGHP | Joint feedforward | HRM high | HRM − joint, pp |
| --- | ---: | ---: | ---: | ---: |
| AntMaze Giant Navigate | 67.6 | 26.8 | 30.0 | +3.2 |
| AntMaze Large Navigate | 77.6 | 75.2 | **94.8** | +19.6 |
| AntMaze Medium Navigate | 94.4 | 98.0 | 95.6 | −2.4 |
| HumanoidMaze Medium Navigate | 78.8 | 68.8 | 50.0 | −18.8 |
| HumanoidMaze Large Navigate | 41.2 | 26.0 | 38.4 | +12.4 |
| HumanoidMaze Giant Navigate | 14.4 | 17.6 | 2.8 | −14.8 |
| Scene Play | 4.4 | 74.4 | 57.2 | −17.2 |
| **Mean across seven datasets** | **54.1** | **55.3** | **52.7** | **−2.6** |

[Planner counts at 100k and 300k](results/planner.csv) · [Individual episodes](results/episodes.csv) · [Replication and mechanism tests](results/pilots.md)

## Results index

| Study | Comparison | What the evidence supports |
| --- | --- | --- |
| [13 datasets at 100k](results/refinement.csv) | CoGHP versus a three-pass high-actor Mixer | Mean difference of +0.98 percentage points. This separate test of repeated computation used a single recurrent state. |
| [Independent Medium Stitch fits](results/pilots.md) | HRM high versus CoGHP at 100k | The first pair scored 30/40 versus 17/40. An independent pair scored 33/60 versus 35/60. The initial gain did not replicate across training seeds. |
| [Earlier high-actor grid](results/high_actor.csv) | 26 AntMaze Giant Navigate configurations at ten checkpoints, seed 0 | The v0 H1/L1/M1 planner led at 1M with 71.2%. H2/L1/M1 led over the last three checkpoints with 63.6%. The grid does not identify a universal optimum. |
| [Earlier low-actor archive](results/low_actor.csv) | 54 CoGHP runs, nine navigation datasets, three seeds and two methods | Across datasets and seeds, the mean HRM difference was +0.73 points for the 800k, 900k and 1M mean, and −0.30 points at 1M. Several architecture choices varied together. |
| [HIQL placement and replication](results/hiql/) | Vanilla, HRM high and HRM low at seed 3. Vanilla and HRM high at seed 4. | [Per-goal curves](results/hiql/curves.csv), [episodes](results/hiql/episodes.csv) and [training metrics](results/hiql/training.csv). [Prior HIQL logs](results/hiql.md) use a different evaluation budget. |

The two historical archives have different units. The high-actor scores are percentages, and the low-actor scores are fractions in [0, 1]. H and L are internal cycle counts. M counts waypoint slots. The HIQL study uses H2/L1 with truncated gradients and a 512-dimensional recurrent state.

## Check the evidence

Run the following from the repository root with Python 3.12. The audit uses only the standard library.

```bash
python3.12 verify_results.py
```

The HIQL audit verifies all exported episode records and rebuilds the result tables using only the published CSVs and metadata. The audit also recomputes the CoGHP success counts and paired differences from 17,200 episode rows, checks reset and actor seed matching, and verifies the historical archive means. Each row identifies an arm, task, checkpoint and episode. The 100-start Medium Stitch Mixer pilot overlaps the 13-dataset sweep. The row count includes multiple arms and repeated starts. It does not count independent training runs.

The `trace_sha256` column identifies the numerical trajectory used in the original evaluation. Those hashes were checked against the trajectory arrays before export. The portable audit checks digest format and the scores in the CSVs. The arrays themselves remain outside this release.

## Reproduce the experiments

1. See [models and environments](HRP/README.md) for CoGHP, joint planning and the HRM architecture. Locomotion environments include their model descriptions. For the manipulation experiments, fetch the meshes as described there.
2. Follow the [CoGHP guide](retrieval_study/coghp_refinement/README.md) to download verified OGBench data and run the 100k and 300k sweeps.
3. Follow the [HIQL guide](retrieval_study/hiql_1m/README.md) to fetch pinned upstream dependencies, run the CPU checkpoint test and train any of the 12 seed 3 configurations. The [seed 4 guide](retrieval_study/hiql_1m/seed4/) covers the eight-run replication and the portable single-GPU worker.

This research snapshot was updated on 19 December 2026. It includes portable source code, configuration files, scientific summaries and structured evaluation results. It excludes training datasets, model weights, machine configuration, operational logs and the original source histories. See [source attribution](NOTICE.md) for upstream revisions.
