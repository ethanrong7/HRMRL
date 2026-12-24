# p28 · Closing decision

**No layout passed the locked advancement gate.** Cube showed a large advantage for including requested displacement in donor selection. Its repeatability against Blind fell short of the prespecified threshold. Keep the result local to these interventions and development starts. [Protocol](P28_PROTOCOL.md) · [Full results](results/p28-summary.csv)

| Layout | Offers / 50 | Vanilla % | Aim % | Blind % | Sham % | Same / opposite signs | Within-goal p |
|---|---:|---:|---:|---:|---:|---:|---:|
| Point Giant Navigate | 18 | 34 | 44 | 38 | 34 | 3 / 0 | .5014 |
| Ant Large Stitch | 45 | 82 | 75 | 77 | 76 | 0 / 0 | .8118 |
| Humanoid Large Stitch | 49 | 40 | 40 | 33 | 35 | 1 / 2 | .7773 |
| Cube Single Play | 42 | 26 | 94 | 17 | 21 | 37 / 0 | .0254 |
| Scene Play | 30 | 38 | 30 | 36 | 31 | 5 / 2 | .1547 |

Cube Aim solved 47/50 in each half. Each rescued 34 native failures and preserved all 13 native successes. Paired gains were +68 percentage points [56, 80] over Vanilla, +77 [65, 87] over Blind and +73 [61, 84] over Sham. The primary covariance was .0442 and the nearby-pair contrast was .0500. The one-sided p-value of .0254 exceeded the locked .01 limit. Against Sham, the secondary p-value was .0027 and the nearby-pair p-value was .2497. The raw sign agreement reflects a high average advantage of Aim and supplies limited evidence for differences between individual starts. [Paired estimates](results/p28-summary.csv)

Point Aim gained +10 points [4, 16] over Vanilla and +6 [−1, 12] over Blind, with three doubly discordant pairs. Humanoid Aim broke even with Vanilla and gained +7 [0, 14] over Blind. Ant and Scene lost seven and eight points against Vanilla. The Sham direction fell back to a corner ray on 91.7% and 94.4% of executed Humanoid commands in the respective halves, which limits the uniform-direction interpretation there. On Cube the same fallback occurred on roughly 0.1% of executed Sham commands. [Arms, exposure and fallback counts](results/p28-arms.csv)

The original audit covered 250 starts in 1,750 episodes and verified native prefixes, complete command logs, donor membership and action radii. The included tables preserve the aggregate evidence. The synthetic tests exercise the controller, donor split, Sham sampler and statistics with ordinary local arrays. [Reproduction commands](README.md)
