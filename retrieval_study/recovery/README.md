# Offline recovery for frozen goal-conditioned policies

Can a policy get back on course by following a short segment from offline experience? On 15 OGBench navigation datasets, choosing the destination mattered much more than subtracting the current position from its score. The strongest gains came from PointMaze. Periodic help rescued more failures overall and also spoiled more runs that would have succeeded unaided.

[Task matrix](../recovery_two_jobs/anticipate/learnable_recovery/graph_free/ablation5/analysis/results/MATRIX.md) · [Five ablations](../recovery_two_jobs/anticipate/learnable_recovery/graph_free/ablation5/) · [Episode outcomes](../recovery_two_jobs/anticipate/learnable_recovery/graph_free/ablation5/analysis/results/episodes.csv) · [API](../recovery_two_jobs/anticipate/learnable_recovery/graph_free/USING.md) · [Mechanism tests](mechanism/) · [Earlier pilots](diagnostics/)

## Success on the 45 dataset and learner combinations

| Frozen learner | Vanilla | New Recovery | Symmetric | Goal only | Nearest | Triggered TTGS-L2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HIQL | 38.90% | 53.48% | 54.83% | 54.81% | 42.16% | 52.88% |
| CRL | 22.04% | 37.63% | 40.58% | 40.12% | 25.73% | 36.61% |
| SAW | 45.36% | 53.76% | 56.04% | 55.72% | 45.26% | 56.29% |
| **Mean** | **35.44%** | **48.29%** | **50.48%** | **50.22%** | **37.72%** | **48.59%** |

Values are means of cell scores. Within each cell, average across goals, then the 800k, 900k and 1M checkpoints, then the available training seeds. [By-seed results](../recovery_two_jobs/anticipate/learnable_recovery/graph_free/ablation5/analysis/results/by_seed.csv) cover 68 fits. Ten cells have multiple training seeds, all HIQL. The remaining 35 have one each. The same starts were evaluated under 11 programs. This gives 27,150 paired starts and 298,650 CPU rollouts. Repeated checkpoints and resets do not supply independent trained policies.

- **Where the gain comes from.** The symmetric program gained 15.05 percentage points over vanilla. Under the same schedule, scoring eligible destinations gained 12.77 points over choosing the nearest logged start. Removing the current-position subtraction cost only 0.27 points, with a paired 95% interval from −0.06 to +0.58.
- **Where the comparison reverses.** Symmetric led triggered TTGS-L2 by 1.89 points overall but trailed by 1.13 points over the 33 combinations outside PointMaze. The [TTGS-L2 control](../recovery_two_jobs/anticipate/learnable_recovery/graph_free/ablation5/ttgs/) changes the target representation and command frequency as well as the planner. This comparison cannot isolate a benefit from dispensing with route search.
- **When to help.** Under the same cap, periodic assistance achieved 51.00% versus 50.45% with the stall trigger. The stall trigger used 32% fewer assisted actions per start after equal weighting across cells. The [HumanoidMaze analysis](../recovery_two_jobs/anticipate/learnable_recovery/graph_free/ablation5/diagnosis/TRACE_RESULTS.md) examines 504 lost vanilla wins.
- **Limits of transfer.** A [separate manipulation pilot](../recovery_two_jobs/anticipate/learnable_recovery/graph_free/transfer/) obtained 103 successes in 300 starts versus 106 without assistance. The [physical correction studies](diagnostics/STUDIES.md) used different commands and evaluation windows.

## Reproduce the evidence

Use Python 3.12, NumPy and SciPy. From the repository root the following checks need no simulator, training archives, GPU or network connection.

```bash
python -B retrieval_study/recovery_two_jobs/anticipate/learnable_recovery/graph_free/verify_panel.py
python -B retrieval_study/recovery_two_jobs/anticipate/learnable_recovery/graph_free/test_controller.py
python -B retrieval_study/recovery_two_jobs/anticipate/learnable_recovery/graph_free/ablation5/test_ab5.py
python -B retrieval_study/recovery_two_jobs/anticipate/learnable_recovery/graph_free/ablation5/ttgs/test_ttgs5.py
python -B retrieval_study/recovery/baseline/test_recovery.py
python -B retrieval_study/recovery/baseline/test_margin.py
python -B retrieval_study/recovery/mechanism/timing_mixture.py
```

The [standalone controller](../recovery_two_jobs/anticipate/learnable_recovery/graph_free/) and [graph baseline](baseline/) can operate on your own OGBench training archives and frozen policies. Re-running the simulator experiments requires those inputs. This snapshot contains the algorithms, the main paired outcomes and summary evidence. It omits actor weights, raw trajectories, private scheduler state and raw run logs.
