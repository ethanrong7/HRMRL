# What changes after a HumanoidMaze stall?

**Recovery often improves the route through the maze even when the actor moves away from the goal. The same stall test frequently interrupts successful walking.** Symmetric recovery rescued 1,114 failures and lost 504 wins, a net gain of 610 on 6,900 paired starts. The [earlier exposure comparison](README.md) describes why losses are more frequent than on AntMaze. These traces revisit the historical starts and add matched continuations.

## The first 50 actions

The first request reached 2,054 of 2,369 vanilla wins and 4,521 of 4,531 failures. On those **6,575 shared starts**, 4,657 cleared the motion test with help and 4,588 cleared it unaided. Clearing means moving at least one unit, reducing goal distance by at least 0.5, or succeeding. Among the 2,054 vanilla winners the counts were 1,664 and 1,663. Even among the 504 lost wins, 410 cleared with help and 408 unaided. Motion frequently resumes either way.

Head height below 1 was more common with help at the next sample, 2,419 versus 2,031. Among 4,077 starts upright at the request, the counts were 1,250 versus 944. Combining low head with torso alignment below 0.5 gave 93 versus 90 on lost wins, and 239 versus 189 on rescues. Only 39 of 504 losses showed that combined cue exclusively under recovery at +50. Disturbed posture is plausible. These cues also occur in successful rescues, and 50-step sampling cannot identify falls between observations.

## Route progress separates later

The table gives mean decreases in remaining distance from the same first request, symmetric / vanilla. Route distance counts orthogonal open cells to the goal cell, computed **after evaluation** using the validated public maze. Direct distance measures Euclidean units to the success radius. Larger is better for both.

| Actions since request | Eligible pairs | Route cells | Direct distance | Route on vanilla failures | Route on vanilla wins |
|---:|---:|---:|---:|---:|---:|
| 50 | 6,575 | 0.27 / 0.25 | 0.26 / 0.39 | 0.23 / 0.21 | 0.37 / 0.35 |
| 150 | 6,573 | 1.01 / 0.82 | 0.73 / 1.48 | 0.90 / 0.59 | 1.25 / 1.33 |
| 500 | 6,563 | 3.14 / 2.52 | 4.91 / 5.22 | 2.63 / 1.58 | 4.29 / 4.58 |

At +150, 1,151 of 4,519 vanilla failures advanced at least one cell under recovery without reducing direct distance, versus 515 unaided. **Neither arm had yet succeeded on any of these 4,519 pairs.** This supports a useful detour explanation before any success can remove an observation. At +500 the route advantage persisted even among 3,398 pairs failing both ways, 2.11 versus 1.46 cells. It was larger on rescues, 4.20 versus 1.95, and reversed on lost wins, 2.93 versus 4.36. Preserved wins averaged 4.73 versus 4.65.

Across all eligible pairs, +500 route gains ranged from 0.16 cells on Medium Navigate to 0.78 on Large Stitch, and from 0.43 for SAW to 0.82 for CRL, with HIQL at 0.62. Starting from equal dataset–learner weights, the paired gain was **+1.01 cells** on vanilla failures (95% reset interval +0.93 to +1.09) and **−0.33** on vanilla wins (−0.45 to −0.20). The +50 motion clearance difference overall was +0.95 percentage points (−0.07 to +1.93).

## Can simpler rules prevent the losses?

Pooled counts use all starts. Rescues and losses are relative to vanilla. The last column compares symmetric with each program 500 steps after the [first differing decision](TRACE_METHODS.md), or the first request for vanilla and triggered TTGS-L2. Different rows can cover different starts.

| Program | Wins | Rescues | Losses | Mean assisted actions | Symmetric route advantage in cells |
|---|---:|---:|---:|---:|---:|
| Vanilla | 2,369 | 0 | 0 | 0 | +0.63 |
| Symmetric | 2,979 | 1,114 | 504 | 674.5 | — |
| Skip step 50 | 2,945 | 1,039 | 463 | 649.7 | +0.31 |
| Recheck second grant | 2,787 | 935 | 517 | 546.0 | +0.32 |
| Nearest eligible start | 2,049 | 497 | 817 | 755.5 | +1.16 |
| Omit origin subtraction | 2,963 | 1,117 | 523 | 675.3 | +0.04 |
| Triggered TTGS-L2 | 3,070 | 1,230 | 529 | 651.2 | −0.01 |

- **Startup.** Of 2,079 step-50 requests, 1,966 cleared unaided by step 100. Help increased low-head observations from 328 to 557. Skipping this check yielded 41 fewer losses but 75 fewer rescues. Another 306 losses first received help later.
- **Second grant.** Recheck first withheld an extension on 6,165 starts. Automatic continuation increased low-head counts over the next 50 actions from 1,492 to 1,849 but also increased route progress from 0.38 to 0.43 cells. Recheck saved 128.5 assisted actions per start, sacrificed 179 rescues and added 13 losses. Motion alone is a poor release criterion here.
- **Choosing the target.** Nearest produced 617 fewer rescues and 313 more losses despite more assistance. Removing the origin subtraction alone changed relatively little in aggregate, with 452 wins unique to symmetric and 436 unique to that variant. Triggered TTGS-L2 gained 91 wins over symmetric despite similar +500 route progress. It also changes the command representation and target updates.

## Scope and verification

The [audit](trace_audit.json) covers 345 batches, all 6,900 goals, 546,505 logged progress checks and 2,328,176 sampled states across seven programs. All mapped to reachable cells. Early successes retain zero remaining distance. Only 12 pairs lacked 500 steps of original time after the first request. At +500, 6,141 pairs remained jointly active, so restricting analysis to survivors would omit 422 additional pairs.

These are exploratory comparisons of complete programs after their first difference. Later requests depend on previous actions. The coarse grid ignores gait and position within a cell. Final outcome groups are retrospective and cannot select a safe intervention in advance. Counts and means pool starts unless equal weighting is specified. The [intervals](intervals.csv) share reset draws across actors, condition on frozen weights and have no multiplicity adjustment. See the [plan](TRACE_PLAN.md), [methods and reproduction](TRACE_METHODS.md), [paired counts](anchors.csv) and [trace measurements](traces.csv).
