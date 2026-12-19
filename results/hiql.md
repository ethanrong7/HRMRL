# HIQL 1M validation register

**Historical record.** [See the newer GPU results for training seeds 3 and 4](hiql/). The missing runs and training progress below refer to the earlier snapshot.

18 December 2026 · OGBench state-based Navigate v0 · [Independent seed 3 campaign](../retrieval_study/hiql_1m/README.md). The table below records prior work before this campaign.

## What would each run establish?

The proposed comparison keeps HIQL's value learner, subgoal representation and actor objectives fixed. One intervention replaces only the high actor, the other only the low actor. Both use the author's RLC TwoState H2/L1 actor with one-step gradients. A fresh seed counts as replication. A different evaluation budget alone is a reason to rescore a checkpoint.

| Navigate dataset | Vanilla HIQL at 1M | High-only H2/L1 truncated at 1M | Low-only H2/L1 truncated at 1M |
| --- | --- | --- | --- |
| AntMaze Large | RLC M9A-C001 seed 0 verified. 87% final, 85% late. M11B-C002 also listed. | M9B-C006 reached 93% at 500k. 1M open. | M9B-C010 reached 81% at 500k. 1M open. |
| AntMaze Giant | OGPC reports existing 1M models for seeds 0–2. RLC M11B-C007 also listed. | No completed match found. | No completed match found. |
| HumanoidMaze Large | RLC M11B-C015 seed 0 belongs to the reported completed baseline group. Individual score and checkpoint unavailable. | No completed match found. | No completed match found. |
| PointMaze Giant | OGPC reports existing 1M models for seeds 0–2. | No completed match found. | No completed match found. |

**Decision.** The eight HRM runs address unresolved 1M comparisons. The four vanilla runs would reproduce baselines. Reuse a compatible baseline when its source, data, configuration, training seed and evaluation can be matched. If the checkpoint is available but evaluation differs, rescore it on the same starts. Train a new control only where needed to obtain a matched comparison. If using a new seed across all four maps, count all four controls as deliberate replications.

## Numerical reference from the author's AntMaze Large logs

Seed 0, batch 1,024, five official goals and 20 episodes per goal. Scores are percentages. Late is the arithmetic mean of 800k, 900k and 1M. The dual-actor runs used a later revision, both actors changed, and gradients flowed through all recurrent updates. They do not isolate either proposed intervention.

| Run | Architecture | 500k | 800k | 900k | 1M | Late |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M9A-C001 | Vanilla HIQL | 81 | 85 | 83 | 87 | 85.00 |
| M9B-C006 | High only, H2/L1 truncated | 93 | — | — | — | — |
| M9B-C010 | Low only, H2/L1 truncated | 81 | — | — | — | — |
| M9B1M-C003 | Both, H2/L1 full | 87 | 86 | 87 | 89 | 87.33 |
| M9B1M-C004 | Both, H2/L6 full | 93 | 81 | 89 | 91 | 87.00 |

M9A-C001 final success by goal was 100%, 45%, 100%, 95% and 95%. Keep that 20-episode reference separate from future 50-episode results.

## Evidence and limitations

- The [M9 raw evaluation report](https://github.com/AIogry/RLC/blob/8e6a5ec80549fc7f31823d9c058a3303b0fa83e7/docs/8-18/m9_experiment_results_report_2026-08-18.md) identifies which placements reached 500k. The [M9B 1M report](https://github.com/AIogry/RLC/blob/8e6a5ec80549fc7f31823d9c058a3303b0fa83e7/docs/8-20/m9_experiment_results_report_2026-08-20.md) identifies the two HIQL dual-actor runs.

## Independent training snapshot

On 18 December 2026 the seed 3 AntMaze Large low actor had reached 450,000 updates at capture. The [loss curve](hiql_training.csv) contains each logged training interval. There were no completed formal success evaluations in this snapshot. Losses cannot establish a gain in goal reaching.
