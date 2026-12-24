# Five recovery ablations on frozen navigation policies

27,150 paired starts per arm across 45 cells, 68 trained actors and 204 checkpoints. 1,020 checkpoint–goal batches. All arms use the same native tasks and deadlines.

Success percentages give equal weight to goals within each checkpoint, checkpoints within each training seed, training seeds within each cell, then cells. The algorithms share the resets within each recorded stream.

[Protocol](../../PROTOCOL.md) · [Matrix CSV](matrix.csv) · [Paired changes](contrasts.csv) · [Counts and durations](scores.csv) · [Seed means](by_seed.csv) · [Per-goal records](by_goal.csv)

[Full task matrix](MATRIX.md) · [Resource costs](costs.csv) · [Onset groups](timing.csv) · [First changes](divergence.csv) · [Worker receipts](profile.csv) · [Coverage](summary.json)

## Paired comparisons

Each difference subtracts the right controller from the left. A positive difference favors the left. A recovered failure contributes to the rescue term. Losing a vanilla success contributes to the harm term. The success difference equals the rescue difference minus the harm difference before rounding. All three differences use the same matrix weights and percentage-point scale.

| Comparison | Δ pp [95%] | Δ rescues | Δ harms | Δ assisted steps | Cells +/=/− |
|---|---:|---:|---:|---:|---:|
| Graph-free − Goal only | +0.27 [-0.06, +0.58] | +0.13 | -0.14 | -0.9 | 20/8/17 |
| Capped stall − Periodic | -0.55 [-1.06, -0.04] | -3.67 | -3.12 | -166.6 | 22/0/23 |
| Capped stall − Random time | -0.16 [-0.73, +0.42] | -3.47 | -3.31 | -167.3 | 24/1/20 |
| Graph-free − Nearest start | +12.77 [+12.23, +13.30] | +10.92 | -1.85 | -45.6 | 43/0/2 |
| Graph-free − TTGS-L2 | +1.89 [+1.32, +2.48] | +1.70 | -0.19 | -5.4 | 17/2/26 |
| Capped stall − Graph-free | -0.03 [-0.06, -0.004] | -0.03 | +0.004 | -28.3 | 2/38/5 |
| Skip 50 − Graph-free | -0.31 [-0.56, -0.06] | -0.45 | -0.14 | -9.2 | 10/12/23 |
| Recheck − Graph-free | -5.81 [-6.37, -5.25] | -5.66 | +0.15 | -72.6 | 9/2/34 |

Rows 1–5 are the requested comparisons. The final three examine the effect of limiting total assistance, skipping the first opportunity or withholding second windows after movement or progress. The two latter schedules were motivated by earlier outcomes on these starts. Effects compare entire programs. They do not assign credit to an individual request.

Intervals are paired percentile ranges from 10,000 resamples of reset indices within goal and stream, shared across arms, checkpoints, seeds and cells using those resets. They condition on the evaluated training weights, goals and schedules. The intervals are descriptive and unadjusted for multiple comparisons.

## Where effects differ

The subgroup tables use the same direction for each comparison. Values are percentage points with paired 95% intervals.

### Ranking and planning

| Scope | Graph-free − Goal only | Graph-free − Nearest start | Graph-free − TTGS-L2 |
|---|---:|---:|---:|
| **Overall** | +0.27 [-0.06, +0.58] | +12.77 [+12.23, +13.30] | +1.89 [+1.32, +2.48] |
| CRL | +0.46 [-0.16, +1.08] | +14.84 [+13.85, +15.87] | +3.97 [+2.81, +5.11] |
| HIQL | +0.03 [-0.37, +0.42] | +12.67 [+12.02, +13.37] | +1.96 [+1.19, +2.73] |
| SAW | +0.32 [-0.32, +0.95] | +10.78 [+9.81, +11.74] | -0.26 [-1.29, +0.79] |
| AntMaze | +0.03 [-0.22, +0.28] | +5.20 [+4.47, +5.94] | -1.10 [-1.84, -0.35] |
| HumanoidMaze | +0.29 [-0.61, +1.22] | +12.54 [+11.26, +13.81] | -1.16 [-2.47, +0.22] |
| PointMaze | +0.59 [+0.29, +0.89] | +24.41 [+23.49, +25.33] | +10.19 [+9.19, +11.20] |
| Navigate | +0.37 [-0.09, +0.83] | +8.88 [+8.10, +9.65] | +1.67 [+0.90, +2.46] |
| Stitch | +0.16 [-0.24, +0.55] | +17.21 [+16.44, +17.99] | +2.14 [+1.28, +2.99] |


### Timing at matched ceilings

| Scope | Capped stall − Periodic | Capped stall − Random time | Capped stall − Graph-free |
|---|---:|---:|---:|
| **Overall** | -0.55 [-1.06, -0.04] | -0.16 [-0.73, +0.42] | -0.03 [-0.06, -0.004] |
| CRL | -2.29 [-3.35, -1.21] | -1.27 [-2.42, -0.09] | -0.08 [-0.14, -0.03] |
| HIQL | +0.12 [-0.70, +0.95] | +0.67 [-0.18, +1.54] | -0.03 [-0.08, +0.01] |
| SAW | +0.52 [-0.58, +1.59] | +0.12 [-1.16, +1.31] | +0.01 [-0.03, +0.07] |
| AntMaze | +1.13 [+0.19, +2.08] | +1.67 [+0.67, +2.73] | +0.00 [+0.00, +0.00] |
| HumanoidMaze | -3.31 [-4.65, -1.92] | -3.39 [-4.74, -2.04] | +0.01 [-0.06, +0.08] |
| PointMaze | +0.38 [-0.14, +0.90] | +1.12 [+0.48, +1.78] | -0.13 [-0.21, -0.07] |
| Navigate | -0.26 [-1.09, +0.61] | +0.85 [+0.01, +1.70] | +0.01 [-0.03, +0.05] |
| Stitch | -0.89 [-1.75, -0.02] | -1.32 [-2.24, -0.38] | -0.08 [-0.12, -0.04] |


### Additional diagnostics

| Scope | Skip 50 − Graph-free | Recheck − Graph-free |
|---|---:|---:|
| **Overall** | -0.31 [-0.56, -0.06] | -5.81 [-6.37, -5.25] |
| CRL | -0.27 [-0.69, +0.14] | -8.08 [-9.04, -7.15] |
| HIQL | -0.35 [-0.66, -0.05] | -4.77 [-5.39, -4.14] |
| SAW | -0.31 [-0.87, +0.24] | -4.59 [-5.56, -3.60] |
| AntMaze | -0.24 [-0.43, -0.06] | -1.69 [-2.34, -1.08] |
| HumanoidMaze | -0.30 [-1.01, +0.40] | -2.52 [-3.87, -1.16] |
| PointMaze | -0.42 [-0.63, -0.21] | -16.10 [-16.94, -15.28] |
| Navigate | -0.20 [-0.58, +0.18] | -3.09 [-3.78, -2.42] |
| Stitch | -0.43 [-0.75, -0.12] | -8.92 [-9.68, -8.17] |

## Recovery, harm and exposure

Counts and exposure pool starts, so cells with more seeds or larger batches contribute more than they do to the success column. A long finish is a rescued failure followed by at least 50 consecutive unaided final steps. Assisted steps include fallback grants. Goal changes count steps on which the goal actually differed from the original.

### Overall

Vanilla succeeded on 10,311 starts and failed on 16,839.

| Controller | Success % | Rescued | Lost | Wins touched | Failures touched | Mean assisted | Mean goal changes | Long finishes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | 35.44 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | 0 |
| Full New | 48.29 | 5,497 | 749 | 3,019 | 16,116 | 297.4 | 297.4 | 4,206 |
| Graph-free | 50.48 | 5,762 | 681 | 3,019 | 16,116 | 307.9 | 307.8 | 4,541 |
| Goal only | 50.22 | 5,670 | 697 | 3,019 | 16,116 | 309.9 | 309.7 | 4,445 |
| Nearest start | 37.72 | 2,620 | 1,133 | 3,019 | 16,116 | 350.8 | 350.7 | 2,422 |
| TTGS-L2 | 48.59 | 4,786 | 698 | 3,019 | 16,116 | 318.6 | 285.4 | 4,261 |
| Capped stall | 50.45 | 5,751 | 681 | 3,019 | 16,116 | 284.2 | 284.0 | 4,536 |
| Periodic | 51.00 | 6,605 | 1,551 | 10,238 | 16,409 | 438.5 | 438.3 | 2,591 |
| Random time | 50.61 | 6,526 | 1,599 | 10,267 | 16,427 | 439.7 | 439.6 | 2,758 |
| Skip 50 | 50.17 | 5,630 | 636 | 2,760 | 16,099 | 300.5 | 300.3 | 4,431 |
| Recheck | 44.67 | 3,945 | 707 | 3,019 | 16,116 | 247.5 | 247.5 | 3,378 |


### AntMaze

Vanilla succeeded on 4,737 starts and failed on 4,263.

| Controller | Success % | Rescued | Lost | Wins touched | Failures touched | Mean assisted | Mean goal changes | Long finishes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | 44.42 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | 0 |
| Full New | 48.92 | 450 | 189 | 844 | 4,068 | 146.2 | 146.2 | 391 |
| Graph-free | 49.84 | 486 | 177 | 844 | 4,068 | 168.7 | 168.7 | 418 |
| Goal only | 49.81 | 486 | 173 | 844 | 4,068 | 168.0 | 168.0 | 414 |
| Nearest start | 44.64 | 248 | 303 | 844 | 4,068 | 174.6 | 174.6 | 232 |
| TTGS-L2 | 50.94 | 556 | 166 | 844 | 4,068 | 174.2 | 168.8 | 473 |
| Capped stall | 49.84 | 486 | 177 | 844 | 4,068 | 150.2 | 150.2 | 418 |
| Periodic | 48.71 | 1,041 | 960 | 4,664 | 4,261 | 295.0 | 295.0 | 457 |
| Random time | 48.16 | 1,024 | 987 | 4,693 | 4,261 | 294.9 | 294.9 | 474 |
| Skip 50 | 49.59 | 467 | 173 | 800 | 4,061 | 167.1 | 167.1 | 398 |
| Recheck | 48.14 | 400 | 179 | 844 | 4,068 | 138.1 | 138.1 | 375 |


### HumanoidMaze

Vanilla succeeded on 2,369 starts and failed on 4,531.

| Controller | Success % | Rescued | Lost | Wins touched | Failures touched | Mean assisted | Mean goal changes | Long finishes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | 31.99 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | 0 |
| Full New | 37.10 | 902 | 559 | 2,054 | 4,521 | 699.0 | 699.0 | 717 |
| Graph-free | 40.63 | 1,114 | 504 | 2,054 | 4,521 | 674.5 | 674.4 | 903 |
| Goal only | 40.34 | 1,117 | 523 | 2,054 | 4,521 | 675.3 | 675.2 | 910 |
| Nearest start | 28.09 | 497 | 817 | 2,054 | 4,521 | 755.5 | 755.4 | 428 |
| TTGS-L2 | 41.79 | 1,230 | 529 | 2,054 | 4,521 | 651.2 | 636.2 | 964 |
| Capped stall | 40.64 | 1,115 | 504 | 2,054 | 4,521 | 637.1 | 637.0 | 905 |
| Periodic | 43.95 | 1,443 | 570 | 2,369 | 4,531 | 924.8 | 924.8 | 624 |
| Random time | 44.04 | 1,433 | 591 | 2,369 | 4,531 | 925.2 | 925.1 | 631 |
| Skip 50 | 40.33 | 1,039 | 463 | 1,844 | 4,516 | 649.7 | 649.6 | 845 |
| Recheck | 38.11 | 935 | 517 | 2,054 | 4,521 | 546.0 | 545.9 | 806 |


### PointMaze

Vanilla succeeded on 3,205 starts and failed on 8,045.

| Controller | Success % | Rescued | Lost | Wins touched | Failures touched | Mean assisted | Mean goal changes | Long finishes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | 26.28 | 0 | 0 | 0 | 0 | 0.0 | 0.0 | 0 |
| Full New | 61.33 | 4,145 | 1 | 121 | 7,527 | 172.1 | 172.1 | 3,098 |
| Graph-free | 63.76 | 4,162 | 0 | 121 | 7,527 | 194.6 | 194.1 | 3,220 |
| Goal only | 63.17 | 4,067 | 1 | 121 | 7,527 | 199.3 | 198.9 | 3,121 |
| Nearest start | 39.36 | 1,875 | 13 | 121 | 7,527 | 243.6 | 243.3 | 1,762 |
| TTGS-L2 | 53.58 | 3,000 | 3 | 121 | 7,527 | 230.2 | 163.5 | 2,824 |
| Capped stall | 63.63 | 4,150 | 0 | 121 | 7,527 | 175.0 | 174.6 | 3,213 |
| Periodic | 63.25 | 4,121 | 21 | 3,205 | 7,617 | 255.0 | 254.7 | 1,510 |
| Random time | 62.51 | 4,069 | 21 | 3,205 | 7,635 | 257.8 | 257.4 | 1,653 |
| Skip 50 | 63.34 | 4,124 | 0 | 116 | 7,522 | 193.0 | 192.6 | 3,188 |
| Recheck | 47.66 | 2,610 | 11 | 121 | 7,527 | 152.0 | 152.0 | 2,197 |

## Evaluation cost

Summed elapsed time across workers was 48.21 hours, with maximum process memory of 2815 MiB. Worker time includes evaluation, diagnostics and setup. Arm-specific durations include simulation and batching. These measurements do not estimate isolated online latency. No GPU training was performed.
