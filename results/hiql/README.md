# HIQL actor placement on OGBench Navigate

**19/20 fits reached 1M updates.** The local snapshot contains 190/200 validated checkpoints and 47,500 episode outcomes. Each checkpoint uses the same 50 starts for each of five goals per dataset. The same starts repeat across training seeds.

The primary score is the mean success percentage at 800k, 900k and 1M. The final column reports 1M separately. Differences against vanilla HIQL use percentage points within a map and training seed, calculated before rounding. A dash means that the required scores were unavailable in the backup.

## Training seed 3

| Dataset | Actor | GPU | Evaluations | Late mean | Δ late | 1M | Δ 1M |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| AntMaze Large | vanilla | RTX 4090 | 10/10 | 91.47 | — | 93.60 | — |
| AntMaze Large | high | RTX 4090 | 10/10 | 93.07 | +1.60 | 97.20 | +3.60 |
| AntMaze Large | low | RTX 4090 | 10/10 | 90.67 | -0.80 | 94.00 | +0.40 |
| AntMaze Giant | vanilla | RTX 4090 | 10/10 | 68.67 | — | 73.60 | — |
| AntMaze Giant | high | RTX 4090 | 10/10 | 75.20 | +6.53 | 76.40 | +2.80 |
| AntMaze Giant | low | RTX 4090 | 10/10 | 62.00 | -6.67 | 62.80 | -10.80 |
| HumanoidMaze Large | vanilla | RTX 4090 | 10/10 | 47.47 | — | 50.80 | — |
| HumanoidMaze Large | high | RTX 4090 | 10/10 | 48.67 | +1.20 | 53.60 | +2.80 |
| HumanoidMaze Large | low | RTX 4090 | 10/10 | 42.53 | -4.93 | 42.40 | -8.40 |
| PointMaze Giant | vanilla | RTX 4090 | 10/10 | 38.80 | — | 37.60 | — |
| PointMaze Giant | high | RTX 4090 | 10/10 | 40.67 | +1.87 | 37.60 | +0.00 |
| PointMaze Giant | low | RTX 4090 | 10/10 | 61.87 | +23.07 | 62.40 | +24.80 |

## Training seed 4

| Dataset | Actor | GPU | Evaluations | Late mean | Δ late | 1M | Δ 1M |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| AntMaze Large | vanilla | RTX 4090 | 10/10 | 90.93 | — | 91.60 | — |
| AntMaze Large | high | RTX 4090 | 10/10 | 90.67 | -0.27 | 93.60 | +2.00 |
| AntMaze Giant | vanilla | RTX 5090 | 10/10 | 71.60 | — | 70.40 | — |
| AntMaze Giant | high | RTX 5090 | 10/10 | 75.47 | +3.87 | 78.00 | +7.60 |
| HumanoidMaze Large | vanilla | RTX 5090 | 10/10 | 45.73 | — | 49.20 | — |
| HumanoidMaze Large | high | RTX 5090 | 10/10 | 49.33 | +3.60 | 52.00 | +2.80 |
| PointMaze Giant | vanilla | RTX 5090 | 10/10 | 39.87 | — | 44.80 | — |
| PointMaze Giant | high | RTX 5090 | 0/10 | — | — | — | — |

## High actor replication

| Dataset | Δ late seed 3 | Δ late seed 4 | Two-seed mean Δ late |
| --- | ---: | ---: | ---: |
| AntMaze Large | +1.60 | -0.27 | +0.67 |
| AntMaze Giant | +6.53 | +3.87 | +5.20 |
| HumanoidMaze Large | +1.20 | +3.60 | +2.40 |
| PointMaze Giant | +1.87 | — | — |

Seed 3 tests both HRM placements. Seed 4 repeats only vanilla and HRM high. The lab ran all seed 3 fits and the seed 4 AntMaze Large pair. The other seed 4 pairs were assigned to one rented RTX 5090. The recurrent actors use H2/L1, 512-dimensional states and one-step gradients. Actor capacity and computation also change. These comparisons cannot isolate the effect of recurrence.

## Reproduce the tables

Run `python3.12 verify_results.py` from the repository root. The HIQL audit rebuilds the original episode JSON from the [paired starts](starts.csv) and [outcomes](episodes.csv), checks its SHA-256 digest, and recomputes the [per-goal and overall success curves](curves.csv). The curves also preserve digests of the model files and observation arrays, which remain outside Git.

[Training metrics](training.csv) · [Model settings](models.json) · [Protocol](../../retrieval_study/hiql_1m/README.md) · [Earlier HIQL results](../hiql.md)
