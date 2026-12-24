# Fresh reset confirmation · repeat

**symmetric** 50.7556% vs New Recovery 48.8000%. Paired difference in percentage points +1.96 [+0.62, +3.33]. 23 cells improved, 13 tied and 9 regressed.

2,250 paired starts across 45 cells, 45 checkpoints and 225 goal batches.

One frozen training seed per cell at 1M with ten resets per goal. These scores are separate from the [historical matrix](../matrix_a/RESULTS.md). The tie controls reuse the same reset stream as the confirmation panel.

| Arm | Macro % | Raw successes | Rescues / harms | Mean authority | Rescues with ≥50 native steps after release |
|---|---:|---:|---:|---:|---:|
| vanilla | 36.67 | 825 | 0 / 0 | 0.0 | 0 |
| margin | 48.80 | 1098 | 356 / 83 | 379.1 | 286 |
| symmetric | 50.76 | 1142 | 391 / 74 | 379.0 | 308 |
| visit | 50.00 | 1125 | 378 / 78 | 383.0 | 290 |
| radial | 39.24 | 883 | 169 / 111 | 464.2 | 139 |
| shortest | 49.47 | 1113 | 379 / 91 | 387.0 | 300 |

| Cell | symmetric % | New % | Paired change in pp [95%] | Wins / losses |
|---|---:|---:|---:|---:|
| antmaze-giant-navigate-v0/crl | 16.00 | 18.00 | -2.00 [-12.00, +8.00] | 3 / 4 |
| antmaze-giant-navigate-v0/hiql | 68.00 | 72.00 | -4.00 [-10.00, +0.00] | 0 / 2 |
| antmaze-giant-navigate-v0/saw | 84.00 | 78.00 | +6.00 [+0.00, +12.00] | 3 / 0 |
| antmaze-giant-stitch-v0/crl | 0.00 | 0.00 | +0.00 [+0.00, +0.00] | 0 / 0 |
| antmaze-giant-stitch-v0/hiql | 8.00 | 2.00 | +6.00 [+0.00, +14.00] | 3 / 0 |
| antmaze-giant-stitch-v0/saw | 12.00 | 10.00 | +2.00 [-4.00, +8.00] | 2 / 1 |
| antmaze-large-navigate-v0/crl | 92.00 | 92.00 | +0.00 [+0.00, +0.00] | 0 / 0 |
| antmaze-large-navigate-v0/hiql | 96.00 | 96.00 | +0.00 [+0.00, +0.00] | 0 / 0 |
| antmaze-large-navigate-v0/saw | 90.00 | 94.00 | -4.00 [-10.00, +0.00] | 0 / 2 |
| antmaze-large-stitch-v0/crl | 60.00 | 58.00 | +2.00 [-12.00, +16.00] | 7 / 6 |
| antmaze-large-stitch-v0/hiql | 80.00 | 76.00 | +4.00 [-6.00, +16.00] | 6 / 4 |
| antmaze-large-stitch-v0/saw | 86.00 | 84.00 | +2.00 [-6.00, +10.00] | 3 / 2 |
| antmaze-teleport-navigate-v0/crl | 48.00 | 50.00 | -2.00 [-6.00, +0.00] | 0 / 1 |
| antmaze-teleport-navigate-v0/hiql | 44.00 | 44.00 | +0.00 [+0.00, +0.00] | 0 / 0 |
| antmaze-teleport-navigate-v0/saw | 50.00 | 50.00 | +0.00 [+0.00, +0.00] | 0 / 0 |
| antmaze-teleport-stitch-v0/crl | 24.00 | 32.00 | -8.00 [-16.00, -2.00] | 0 / 4 |
| antmaze-teleport-stitch-v0/hiql | 34.00 | 32.00 | +2.00 [+0.00, +6.00] | 1 / 0 |
| antmaze-teleport-stitch-v0/saw | 38.00 | 38.00 | +0.00 [+0.00, +0.00] | 0 / 0 |
| humanoidmaze-giant-navigate-v0/crl | 12.00 | 14.00 | -2.00 [-14.00, +10.00] | 5 / 6 |
| humanoidmaze-giant-navigate-v0/hiql | 30.00 | 24.00 | +6.00 [-8.00, +22.00] | 9 / 6 |
| humanoidmaze-giant-navigate-v0/saw | 46.00 | 40.00 | +6.00 [-12.00, +24.00] | 12 / 9 |
| humanoidmaze-giant-stitch-v0/crl | 4.00 | 2.00 | +2.00 [+0.00, +6.00] | 1 / 0 |
| humanoidmaze-giant-stitch-v0/hiql | 14.00 | 10.00 | +4.00 [-8.00, +16.00] | 6 / 4 |
| humanoidmaze-giant-stitch-v0/saw | 16.00 | 4.00 | +12.00 [+2.00, +22.00] | 7 / 1 |
| humanoidmaze-large-navigate-v0/crl | 28.00 | 26.00 | +2.00 [-10.00, +14.00] | 5 / 4 |
| humanoidmaze-large-navigate-v0/hiql | 48.00 | 52.00 | -4.00 [-18.00, +10.00] | 5 / 7 |
| humanoidmaze-large-navigate-v0/saw | 46.00 | 52.00 | -6.00 [-20.00, +8.00] | 6 / 9 |
| humanoidmaze-large-stitch-v0/crl | 22.00 | 22.00 | +0.00 [-8.00, +8.00] | 3 / 3 |
| humanoidmaze-large-stitch-v0/hiql | 36.00 | 24.00 | +12.00 [-2.00, +26.00] | 10 / 4 |
| humanoidmaze-large-stitch-v0/saw | 32.00 | 26.00 | +6.00 [-6.00, +18.00] | 6 / 3 |
| humanoidmaze-medium-navigate-v0/crl | 76.00 | 56.00 | +20.00 [+10.00, +32.00] | 11 / 1 |
| humanoidmaze-medium-navigate-v0/hiql | 92.00 | 90.00 | +2.00 [-6.00, +10.00] | 3 / 2 |
| humanoidmaze-medium-navigate-v0/saw | 88.00 | 80.00 | +8.00 [-2.00, +18.00] | 6 / 2 |
| pointmaze-giant-navigate-v0/crl | 56.00 | 52.00 | +4.00 [-4.00, +12.00] | 5 / 3 |
| pointmaze-giant-navigate-v0/hiql | 88.00 | 88.00 | +0.00 [-8.00, +8.00] | 2 / 2 |
| pointmaze-giant-navigate-v0/saw | 90.00 | 90.00 | +0.00 [+0.00, +0.00] | 0 / 0 |
| pointmaze-giant-stitch-v0/crl | 6.00 | 0.00 | +6.00 [+0.00, +12.00] | 3 / 0 |
| pointmaze-giant-stitch-v0/hiql | 38.00 | 38.00 | +0.00 [-8.00, +8.00] | 2 / 2 |
| pointmaze-giant-stitch-v0/saw | 8.00 | 6.00 | +2.00 [-8.00, +12.00] | 4 / 3 |
| pointmaze-large-navigate-v0/crl | 98.00 | 98.00 | +0.00 [-6.00, +6.00] | 1 / 1 |
| pointmaze-large-navigate-v0/hiql | 88.00 | 94.00 | -6.00 [-12.00, +0.00] | 0 / 3 |
| pointmaze-large-navigate-v0/saw | 82.00 | 82.00 | +0.00 [+0.00, +0.00] | 0 / 0 |
| pointmaze-large-stitch-v0/crl | 66.00 | 58.00 | +8.00 [+2.00, +14.00] | 4 / 0 |
| pointmaze-large-stitch-v0/hiql | 72.00 | 72.00 | +0.00 [-10.00, +10.00] | 3 / 3 |
| pointmaze-large-stitch-v0/saw | 72.00 | 70.00 | +2.00 [-4.00, +8.00] | 2 / 1 |

Paired 95% bootstrap intervals use 10,000 draws of reset index within goal and stream, shared across affected cases and checkpoints, conditional on these training weights. Raw counts and resource means pool episodes. Success and differences weight goals, checkpoints, training seeds and cells equally in that order. The margin arm is complete New Recovery including its extension policy. First-only variants control their own opportunities. Repeated programs can diverge after the first target.

[Scores](scores.csv) · [Paired contrasts](contrasts.csv) · [By checkpoint and goal](breakdown.csv) · [Profiles and receipt hashes](profile.csv) · [Coverage](summary.json)
