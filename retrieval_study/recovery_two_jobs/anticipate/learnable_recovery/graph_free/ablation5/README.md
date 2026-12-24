# What makes offline recovery work?

**Choosing the right logged destination matters. The evidence for subtracting the current position from the score is weak. Stall detection trades some rescues for fewer lost wins and shorter interventions.** The main failure occurs when a slow but viable HumanoidMaze trajectory looks stalled.

[Download the interactive matrix](matrix.html) and open it locally · [Full matrix](analysis/results/MATRIX.md) · [Paired effects and costs](analysis/results/RESULTS.md) · [Humanoid trajectories](diagnosis/TRACE_RESULTS.md) · [Protocol](PROTOCOL.md) · [Reproduction](RUNS.md)

All 1,020 batches passed the audit. We used 27,150 paired starts for each of 11 controllers, giving 298,650 CPU rollouts. Every program used the same original actor, reset, goal and native deadline within a pair. Results cover 15 navigation datasets × HIQL, CRL and SAW, 68 existing training runs and their 800k, 900k and 1M checkpoints. No actors were trained. The historical vanilla, Full New and graph-free results reproduced exactly, including their paired intervals and final observation hashes.

**Graph-free achieved 50.48%**, versus 35.44% vanilla and 48.29% original Full New recovery. Its advantage was +15.05 percentage points over vanilla [14.52, 15.56] and +2.19 over Full New [1.71, 2.68]. It beat vanilla in 39 of 45 cells, tied in one and declined in five. Full New has a different extension schedule. Success averages goals within checkpoint, checkpoints within training run, runs within dataset and learner, then all 45 cells equally. Counts pool starts and can rank two methods differently.

## Verify the published scores

From this directory, run the following commands with Python 3.11 or later. The audit uses the Python standard library. It recomputes all 495 cell scores from the per-goal counts, checks the paired and trajectory totals and matches the worker receipt identifiers to the two published digest lists. The optional Node test exercises the interactive report.

```sh
shasum -a 256 -c ablation.sha256
python3 -B checks.py --published
node test_explore.js
```

The repository includes the analysis tables, receipt hashes and controller code. Full simulator replay and trajectory-level verification require the original checkpoint files, offline datasets, worker archives and archived evaluation source. See the [run record](RUNS.md) for those dependencies.

## The five tests

Each difference is left minus right in percentage points. The brackets give a paired 95% interval conditional on the observed actors. Positive values favor the left.

| Question | Left % | Right % | Difference | Cells won / tied / lost |
|---|---:|---:|---:|---:|
| Does subtracting the stall location help? Graph-free vs goal only | 50.48 | 50.22 | +0.27 [−0.06, +0.58] | 20 / 8 / 17 |
| Does waiting for a stall beat a periodic clock? Capped stall vs periodic | 50.45 | 51.00 | −0.55 [−1.06, −0.04] | 22 / 0 / 23 |
| Does it beat randomized timing? Capped stall vs random | 50.45 | 50.61 | −0.16 [−0.73, +0.42] | 24 / 1 / 20 |
| Does ranking help? Graph-free vs nearest eligible start | 50.48 | 37.72 | +12.77 [+12.23, +13.30] | 43 / 0 / 2 |
| Does the local guide beat a repeated planner? Graph-free vs triggered TTGS-L2 | 50.48 | 48.59 | +1.89 [+1.32, +2.48] | 17 / 2 / 26 |

### Choosing among the logged paths

The controller looks up as many as 16 eligible trajectory starts near the agent, then considers where each went 50 steps later. Nearest chooses the closest start. Graph-free ranks the endpoints using a smooth score fit to observed movement. The first menu contained 14.83 candidates on average. Across 19,135 triggered starts, the first target changed relative to nearest on 17,413. The weighted gain over nearest came from **10.92 extra rescues and 1.85 fewer losses per 100 starts**, while using 45.6 fewer assisted actions per start. The gain was +5.20 points on Ant, +12.54 on Humanoid and +24.41 on Point. It remained +8.53 [7.88, 9.37] outside Point.

The [first-window comparison](first_window.csv) shows why immediate movement alone is a poor proxy. On 7,647 Point starts with more than 50 actions remaining, 88.94% cleared the stall or succeeded under graph-free and 83.69% under nearest. The respective full programs ultimately won 4,283 and 1,983. Later decisions also change once trajectories separate. On 6,573 eligible Humanoid starts, clearance was 70.84% versus 66.71%. On the 6,542 with all four follow-up observations, graph-free selected a target 3.16 units away on average versus 1.90 under nearest. This subset excludes fast finishes.

The goal-only control shares the exact fitted matrix and menu. It removes just the term that sets the score at the current position to zero. It changed the initial target on 2,793 starts and a later target first on another 5,986. There were 714 wins unique to graph-free and 606 unique to goal only. The aggregate interval spans zero. These data do not establish equivalence or identify how much movement information contributes beyond an equally regularized visitation model. [First differing decisions](analysis/results/divergence.csv) · [Scorer](../selector.py)

### Timing, harm and handback

The three capped schedules could each use at most 40% of the native horizon. Actual assistance differed. Periodic requests occurred at step 100 of each 250-step block. Random requests occurred at 50, 100 or 150 within each block, changing both timing and spacing. Capped stall spent the allowance on natural requests. The table uses identical matrix weights throughout. The middle three columns are counts per 100 starts.

| Program | Success % | Rescues | Lost wins | Rescues ending with ≥50 unaided actions | Assisted actions per start |
|---|---:|---:|---:|---:|---:|
| Graph-free | 50.48 | 17.96 | 2.91 | 14.17 | 377.5 |
| Capped stall | 50.45 | 17.93 | 2.91 | 14.16 | 349.2 |
| Periodic | 51.00 | 21.60 | 6.04 | 8.53 | 515.8 |
| Random time | 50.61 | 21.40 | 6.22 | 9.18 | 516.5 |
| Triggered TTGS-L2 | 48.59 | 16.25 | 3.10 | 13.89 | 382.9 |

Periodic has the largest observed mean. Capped stall uses 32% fewer actions than periodic, loses about half as many wins per 100 starts, and yields 5.63 more rescues with an unaided finish per 100. The outcome differences between capped stall and each clock span zero at 99% confidence. Realized cost depends on success and later states. Holding the ceiling fixed cannot separate the effect of when assistance occurs from the effect of how much is actually used. A long unaided finish establishes handback, although it does not imply every assisted action was necessary.

The [timing breakdown](timing_groups.csv) explains opposite effects across families. On Ant, periodic alone intervened on 4,013 starts that capped stall left alone, losing 738 wins and rescuing 79 failures. Capped stall led by 1.13 points overall on Ant. On Humanoid, periodic alone intervened on only 325 such starts. In 3,842 pairs where periodic acted earlier, it won 266 more episodes on net and used about 299 more assisted actions per start. Periodic led on Humanoid by 3.31 points. These are retrospective groups of full programs.

Across all starts graph-free rescued 5,762 failures and lost 681 vanilla wins. It retained 93.4% of native wins. Of its rescues, 4,541 (78.8%) ended with at least 50 native actions. Of the 19,135 starts receiving help, 84.2% would have failed unaided and 30.1% were rescued. It reached 95.7% of native failures and rescued 34.2% of them. The [score file](analysis/results/scores.csv) calls rescues per assisted start precision and rescues per native failure recall. A trigger that predicts failure is different from one that predicts a benefit from helping.

### Why HumanoidMaze loses 504 wins

Humanoid success still rose from 31.99% to 40.63%, with 1,114 rescues and 504 losses. Three results help explain the failures.

1. **A stall is often temporary.** Recovery touched 2,054 of 2,369 native wins (86.7%), compared with 17.8% on Ant. Among exposed wins, loss rates were closer at 24.5% and 21.0%. Exposure accounts for 89% of the raw loss-rate gap in a descriptive [decomposition](diagnosis/README.md). At the next 50-action check, 1,663 of those Humanoid wins would have cleared the stall unaided, versus 1,664 with help.
2. **A useful detour and a needless diversion can look alike.** At +150 actions on 4,519 exposed native failures, recovery advanced at least one maze cell without reducing straight-line distance on 1,151 starts, versus 515 unaided. Neither program had completed any of those starts. At +500, relative progress along legal maze cells was +1.01 [0.93, 1.09] on native failures and −0.33 [−0.45, −0.20] on native wins under matrix weighting. We used map geometry only after evaluation. Posture disturbance increased at +50, but just 39 of the 504 lost wins showed both low head and low torso alignment exclusively under recovery then. Samples cannot establish falls as the main cause.
3. **Removing help indiscriminately costs rescues.** Skipping the step-50 decision reduced Humanoid losses by 41 but cost 75 rescues. Withholding a second window once motion or progress resumed cost 179 rescues and added 13 losses. Across all families that recheck lowered success by 5.81 points, including 16.10 on Point. Movement can resume before the detour has achieved its purpose. Both schedule changes were exploratory. [Trace evidence](diagnosis/TRACE_RESULTS.md) · [Eligibility and measurement](diagnosis/TRACE_METHODS.md)

### What survives comparison with TTGS?

The advantage over [triggered TTGS-L2](ttgs/README.md) is concentrated on Point (+10.19 points). Graph-free trails on Ant (−1.10) and Humanoid (−1.16). Across the 33 cells outside Point it trails by **1.13 points** [−1.82, −0.40]. TTGS-L2 also beat graph-free in 26 cells overall. Both were triggered on the same 19,135 starts. Neither the 681 versus 698 pooled losses nor the small mean difference in assisted steps supports a broad preservation or efficiency advantage over TTGS.

We used position-based distances consistently because 102 of 204 checkpoints have compact actor artifacts. This [TTGS variant](https://arxiv.org/html/2510.07257v2) replans on every grant and can refresh whole-observation goals within a window. Graph-free supplies a temporary XY target. The comparison includes target representation and update frequency. It does not isolate Dijkstra, reproduce continuous guidance from reset, or replace the earlier value-based HIQL pilot.

## Evidence limits and next decision

Keep goal-directed ranking, and carry goal only and both clocks forward as serious baselines. The most informative next test is whether movement data improve on equally regularized visitation once the schedule, menu and command interface are identical. For the timing problem, distinguish brief stalls likely to resolve unaided from repeated lack of route progress. Freeze any new decision rule before testing on independent actors and starts. The independent confirmation study is separate from these ablations.

Only ten cells have multiple training seeds, all HIQL. In those cells graph-free beat nearest by 7.29 points and TTGS-L2 by 0.21. Using only the 23 runs beyond each cell's smallest seed ID gives +7.53 and +0.48. These are [sensitivity checks](sensitivity.csv) on existing runs. The paired intervals use 10,000 shared reset resamples and condition on the historical actors and goals. They are unadjusted for multiple comparisons. No new training seeds, manipulation tasks or independent confirmation runs enter the study.

All 171 CPU slots came from existing CCCL and UESTC allocations. The main runs took 48.21 summed worker-hours, with peak process memory of 2,815 MiB. In this harness a symmetric proposal averaged 1.18 ms, the largest factor used 3,933,500 bytes and the largest fit had 3,162 coefficients. Full simulator and batched evaluation times are in [costs](analysis/results/costs.csv). [Jobs](records/jobs.csv) · [Receipts](analysis/results/profile.csv) · [Coverage](analysis/results/summary.json) · [Checks](records/verification.txt) · [Unit tests](records/tests.txt)
