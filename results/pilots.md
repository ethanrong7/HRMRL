# HRM and CoGHP pilot results

Success counts are native goal completions unless designated as waypoint interventions. Percentage-point (pp) intervals resample matched evaluation starts within fitted policies. They do not estimate variability across training seeds.

## AntMaze Medium, 100k updates

Original joint HRM on the CoGHP backbone and plain CoGHP were compared with three waypoint slots. Two independently fitted pairs were each scored on two common evaluation rosters. The first HRM fit resumed an existing checkpoint; the second pair was trained from scratch.

| Trained pair | Roster of 40, HRM / CoGHP | Roster of 60, HRM / CoGHP |
| --- | --- | --- |
| Stitch, seed 0 | 30/40 vs 17/40 | 42/60 vs 23/60 |
| Stitch, seed 1 | 26/40 vs 25/40 | 33/60 vs 35/60 |

The seed-0 lead was +32.5 pp [20, 45] on the first roster and +31.7 pp [20, 43.3] on the second. Seed 1 yielded +2.5 pp [−10, 15] and −3.3 pp [−15, 8.3], respectively. The first pair retained its lead across rosters while the independent pair missed the aggregate advancement threshold. A retrospective detour split found HRM/CoGHP successes of 16/40 versus 1/40 for fit 0 and 13/40 versus 1/40 for fit 1. On the other 60 starts the corresponding counts were 56/60 versus 39/60 and 46/60 versus 59/60. The detour label coincided with two official goal identities.

Graph-supplied next waypoints raised Stitch success to 39/40 and 38/40 for the seed-0 HRM and CoGHP policies and to 59/60 and 57/60 for their seed-1 counterparts. On Medium Navigate at 100k, seed-0 HRM achieved 37/40 against 33/40 for CoGHP, +10 pp [−5, 25]. Graph-supplied controls reached 38/40 and 37/40.

## Waypoint and motor interventions

The two frozen 100k Stitch HRM high actors had feedforward motors. Three Task 4 panels each enrolled 20 fresh starts shared across both fits and four variants. The interventions used recorded full-state route waypoints.

- Replacing the nearest, farther or all waypoints at turn entry for 25 actions left fit 0 at 0/20 goals. Fit 1 nearest-only replacement reached 10/20 versus 6/20 native, with three timely turns under each condition.
- Holding the nearest command for 25 or 100 actions produced 1/20 timely turns and goals for fit 0 under either duration. Fit 1 goal success was 10/20 and 8/20, respectively. A longer hold alone missed the criterion.
- Guidance before the forced corridor entry, after entry, or in both windows changed the physical approach while retaining the native farther waypoints. Eventual goal success and next-cell arrival within 100 actions of entry were measured across all starts.

| Guidance | Fit 0 next cell / goal | Fit 1 next cell / goal |
| --- | --- | --- |
| None | 0/20 / 0/20 | 5/20 / 12/20 |
| After only | 1/20 / 1/20 | 3/20 / 11/20 |
| Before only | 16/20 / 6/20 | 20/20 / 20/20 |
| Both | 18/20 / 17/20 | 20/20 / 15/20 |

Adding approach guidance with the subsequent command rule held fixed increased timely crossings by 17/20 (+85 pp) in both fits. Entry timing, lateral position and velocity all changed. Final-goal effects were less consistent, and motor-to-planner communication remains untested.

## Broader CoGHP comparisons

At 100k, three-pass autoregressive CoGHP Mixer versus one pass, one training seed per dataset across 13 OGBench settings, achieved 1,250/3,250 versus 1,218/3,250 (+0.98 pp). Medium Stitch improved from 110/250 to 139/250 while detour success fell from 8/100 to 6/100.

A separate seed-0 three-arm sweep compared plain CoGHP, joint feedforward planner and joint HRM, with 250 matched starts per environment at each checkpoint. Across seven environments the respective native totals were 611, 685 and 738/1,750 at 100k and 946, 967 and 922/1,750 at 300k.

| Environment at 300k | CoGHP | Joint feedforward | Joint HRM |
| --- | ---: | ---: | ---: |
| AntMaze Medium Navigate | 236 | 245 | 239 |
| AntMaze Large Navigate | 194 | 188 | 237 |
| AntMaze Giant Navigate | 169 | 67 | 75 |
| HumanoidMaze Medium Navigate | 197 | 172 | 125 |
| HumanoidMaze Large Navigate | 103 | 65 | 96 |
| HumanoidMaze Giant Navigate | 36 | 44 | 7 |
| Scene Play | 11 | 186 | 143 |

Large Navigate's 300k HRM advantage fell from +19.6 to +4.5 pp versus joint feedforward upon omitting goal 2. Independent training replication was not completed. Scene Play changed from +10.4 pp versus joint feedforward at 100k to −17.2 pp at 300k. Plain one-waypoint CoGHP scored 86/250 at 100k on the same start panel, compared with 0/250 for its three-waypoint counterpart.

## Mechanism and negative results

On Large Navigate goal 2, frozen 300k seed-0 policies received a route-aligned nearest waypoint at a forced bend. Relative to an identical no-edit wrapper, joint feedforward improved from 10/50 to 25/50 goals and HRM changed from 45/50 to 42/50. Prompt turns rose from 6/50 and 35/50 to 49/50 in both. Goal 2 was selected after observing the training results. Replacing the cycle-4 HRM nearest command with the cycle-2 readout reduced timely turns from 35/50 to 10/50 at the away bend and from 44/50 to 7/50 at a toward bend. This missed the predicted selective benefit at the away bend. A separate 130-start restored-state panel showed near-ceiling crossing rates for both joint planners under either destination.

An early Medium Navigate matched command experiment found route-aligned nearest waypoints moved the Ant 1.27 m farther along the detour direction over 50 actions in 90 paired trials. Crossing farther commands changed that contrast by −0.002 m [−0.118, 0.114]. At 8,192 updates on Medium Stitch, native completion was 1/30, frozen-value reranking 11/30, independent two-fragment search 3/30, composed feedback search 1/30 and graph-supplied commands 24/30. These interventions support studying proximal waypoint selection and approach competence. Independent training seeds and controls for joint prediction, recurrence and computation are still needed for architecture attribution.
