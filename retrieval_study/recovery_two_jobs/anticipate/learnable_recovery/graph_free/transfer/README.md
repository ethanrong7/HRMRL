# Manipulation transfer pilot

The prespecified ranking check verified all 4,096 source rows. Every offer used 16 distinct training episodes. Every endpoint exactly matched the recorded cube XYZ 20 actions later within the same episode. The archived lift menus cover 256 of 300 starts.

| Development panel | Starts | Offers | Symmetric A vs static A | vs Field | vs radial | vs visitation |
|---|---:|---:|---:|---:|---:|---:|
| Cube Single Play | 150 | 131 | 18 | 18 | 74 | 90 |
| Scene Play | 150 | 125 | 17 | 17 | 52 | 47 |

The last four columns count different XYZ commands. Counts for changed source rows were identical. Neither A variant had a top-score tie. Static A and archived Field selected the same row at all 256 opportunities, despite their different normalization. Discounting changes 35 commands. With the frozen deterministic actor and one-shot schedule, those are the only episodes in which it could change success relative to Field. The maximum possible gain is 18/150 on Cube and 17/150 on Scene, before accounting for how many of those episodes already succeeded. No outcomes were used to fit or compare these rankings.

[Per-learner counts](disagreement.csv)

## Native pilot result

The 30 batches completed and passed [the native audit](native_pilot/audit.json). [All learner-level results](native_pilot/paired.csv) include the 44 starts that never received an offer. Every rerun of vanilla matched its archived trajectory. Every static selection and rollout reproduced Field.

| Native successes | Starts | Vanilla | Field / static | Radial | Symmetric | Rescues / harms vs vanilla |
|---|---:|---:|---:|---:|---:|---:|
| Cube Single Play | 150 | 49 | 47 | 46 | 45 | 8 / 12 |
| Scene Play | 150 | 57 | 61 | 61 | 58 | 13 / 12 |
| Total | 300 | 106 | 108 | 107 | 103 | 21 / 24 |

The score can be applied to trilinear features on cube coordinates. It did not establish positive manipulation transfer. A change to the target cube position cannot prescribe the motor sequence needed to grasp, release or actuate other objects. No claim about M8 follows from this pilot. Its 40-command motor interventions and lift opportunities differ from these 20-step goal substitutions.
