# Why successful HumanoidMaze episodes are lost

The [paired trajectory follow-up](TRACE_RESULTS.md) tests what happens after the same initial stall, including posture, route progress, startup timing and the second command. The archive analysis below motivated those comparisons.

**The main difference from AntMaze is how often the controller touches runs that would have succeeded unaided.** The graph-free controller reached 86.7% of native Humanoid wins and 17.8% of Ant wins. Once exposed, 24.5% and 21.0% respectively became failures. This makes timing and exposure a priority for the intervention experiments. Outcome changes after a trigger include the full sequence of later decisions.

This diagnostic uses only existing graph-free rollouts. [Historical scores](../../matrix_a/scores.csv) and [fresh reset receipts](../../confirmation/profile.csv) are separate. Counts pool paired starts, so the historical mix gives more weight to actors with more checkpoints and resets. Fresh resets keep one 1M actor per cell. They add no independent training seeds.

## Exposure and loss

| Historical runs | Touched native failures | Failures rescued | Touched native wins | Loss per touched win | Loss per native win |
|---|---:|---:|---:|---:|---:|
| PointMaze | 7,527 / 8,045 | 4,162 | 121 / 3,205 | 0 / 121 | 0% |
| AntMaze | 4,068 / 4,263 | 486 | 844 / 4,737 | 177 / 844 | 3.74% |
| HumanoidMaze | 4,521 / 4,531 | 1,114 | 2,054 / 2,369 | 504 / 2,054 | 21.27% |

No untouched outcome changed. Therefore loss per native win equals exposure among native wins times loss per exposed win. The symmetric decomposition assigns the change in each factor times the mean of the other factor to that component. Of the 17.54 percentage point Humanoid minus Ant difference, 15.67 points correspond to exposure (89.4%). With fresh resets, exposure accounts for 15.83 of 20.20 points (78.4%). Its contribution is over two thirds for each learner on each panel. These are [arithmetic comparisons](gap.csv) of different populations. Changing thresholds may change which wins are exposed and their conditional risks.

This still leaves net gains on Humanoid of 610 historical and 41 fresh starts, with gains in aggregate for all three learners. [Counts by task and actor](totals.csv) show substantial variation. Large Navigate contributed 211 historical losses and Large Stitch 126, together 337/504. Medium Navigate lost 8.1% of native wins while Giant Navigate lost 36.5%. Fresh Large Navigate even had one more loss than rescue, 23 versus 22.

## Does the rule distinguish failure?

For each checkpoint and goal with both successes and failures, compare all possible pairs of a native failure and a native success in that group. The table reports the fraction of pairs in which the failure had triggered by a given step minus the same fraction for the success. This holds the task, goal, actor, checkpoint and reset stream fixed. Reusing starts makes pair counts weights, never independent observations.

| Family | Historical step 50 | Historical step 200 | Historical by end | Fresh step 50 | Fresh step 200 | Fresh by end |
|---|---:|---:|---:|---:|---:|---:|
| PointMaze | +4.79 | +48.21 | +87.37 | +9.14 | +43.43 | +84.57 |
| AntMaze | +0.68 | +26.69 | +70.47 | +1.29 | +34.52 | +68.84 |
| HumanoidMaze | −2.53 | +2.24 | +8.12 | −4.13 | −2.45 | +2.07 |

The pooled Humanoid gap at step 50 is −9.01 points historically and −11.75 on fresh starts. Much of that inversion reflects differences in the mix of tasks and actors. After accounting for those differences the trigger provides little separation at early checks. Even the apparent by-end advantage includes longer opportunities for failures to trigger. The [timing table](timing.csv) also reports equal-weight means among mixed groups. At step 50, matched Humanoid coverage is 235/345 checkpoint-goal groups historically and 44/75 on fresh starts.

Among the 2,079 Humanoid runs triggered at step 50, 371 flipped to success and 198 to failure. Fresh counts were 31 and 26 among 237. Of all historical losses, 306 first received help later. Skipping the first check cannot change those 306 starts if all else stays fixed. The 198 other losses are only a ceiling on potentially protected wins, as delayed triggers can still harm them. The same change puts early rescues at risk.

## What happens when help starts?

- **Local motion.** [First-window summaries](patterns.csv) show that among rescued episodes, the median displacement before and after the first redirect is about 0.06 and 7.15 for Point, 0.48 and 4.62 for Ant, 0.56 and 1.53 for Humanoid. The after medians condition on a second window. These describe local escape, with no guarantee that XY progress tracks the shortest path. Magnitudes across embodiments depend on scale. A matched unassisted trace is needed to attribute the difference.
- **Availability.** 499 of 504 Humanoid losses had all 16 candidate endpoints at their first trigger, as did 1,536 of 1,550 touched wins that were preserved. Sparse menus explain few initial decisions. Realizability under the actor remains unmeasured by candidate count.
- **Handoff.** Of 504 Humanoid losses, 410 had moved at least 1 unit or progressed at least 0.5 by the first refresh. The same holds for 1,227 of 1,523 exposed and preserved wins that had a refresh, and 800 of 1,114 rescues. The controller grants the second window automatically when active and away from the goal. Moving out of the stall is common across outcomes. It provides a reason to test conditional release, with no evidence here that it is safe to release.
- **Ranking.** On fresh Humanoid starts, at least one of the matched visitation, nearest-to-goal or shortest-cost ranking variants kept 38 of the 60 wins lost by the symmetric method. The same three variants all missed 28 of its 101 rescues. Timing policy and first trigger match while future states and subsequent decisions may diverge. This hindsight union shows decision sensitivity, with no way to select the right arm in advance.
- **Deadlines.** Among exposed Humanoid wins, 240/595 that finished the native run in its final quarter became losses versus 264/1,459 earlier winners. Fresh figures are 33/73 and 27/162. Comparing early and late native winners in the same checkpoint and goal reduces the raw contrast to +4.78 points historically and +11.50 on fresh starts ([matched counts](slack.csv)). Native completion time is available for analysis only. The association is compatible with limited time to recover from a diversion and with intrinsically harder starts.
- **Repeated help.** Humanoid losses had median seven stage-one requests, versus two on preserved touched wins. Episodes that fail also have longer to accumulate requests. These counts alone cannot establish that repetition causes harm.

## Reproduction and interpretation

Run `python3 -B archive.py` in this folder with the archived work directories present. It checks all 1,245 receipt digests against the original profile files, verifies prefix and no-intervention invariants and writes the five CSV files. The analysis uses 27,150 historical and 2,250 fresh paired starts. The alternative ranking set is static alone for historical runs and visit, shortest and radial on fresh starts. Group tags in patterns.csv overlap. All rows there condition on exposure, and after-window quantities use only the observed first stage-two requests. Goal progress uses the evaluator's reduction in Euclidean distance to the native goal. No height, orientation or paired native continuation traces are present in these original archives, so these data cannot establish falls or distinguish slow walking from instability. All breakdowns are exploratory.
