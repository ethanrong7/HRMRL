# Historical full matrix · repeat

**symmetric** 50.4827% vs New Recovery 48.2912%. Paired difference in percentage points +2.19 [+1.71, +2.68]. 29 cells improved, 5 tied and 11 regressed.

27,150 paired starts across 45 cells, 204 checkpoints and 1020 goal batches.

The observed aggregate met the exact numerical threshold for the historical 45-cell matrix. A scientific distinction from TTGS requires separate evidence.

| Arm | Macro % | Raw successes | Rescues / harms | Mean authority | Rescues with ≥50 native steps after release |
|---|---:|---:|---:|---:|---:|
| vanilla | 35.44 | 10311 | 0 / 0 | 0.0 | 0 |
| margin | 48.29 | 15059 | 5497 / 749 | 297.4 | 4206 |
| symmetric | 50.48 | 15392 | 5762 / 681 | 307.9 | 4541 |
| static | 49.17 | 15061 | 5488 / 738 | 308.8 | 4300 |

| Cell | symmetric % | New % | Paired change in pp [95%] | Wins / losses |
|---|---:|---:|---:|---:|
| antmaze-giant-navigate-v0/crl | 13.67 | 12.00 | +1.67 [-1.33, +4.67] | 15 / 10 |
| antmaze-giant-navigate-v0/hiql | 67.83 | 67.92 | -0.08 [-1.33, +1.25] | 27 / 28 |
| antmaze-giant-navigate-v0/saw | 75.33 | 74.33 | +1.00 [-1.33, +3.33] | 9 / 6 |
| antmaze-giant-stitch-v0/crl | 1.00 | 0.00 | +1.00 [+0.00, +2.00] | 3 / 0 |
| antmaze-giant-stitch-v0/hiql | 5.00 | 4.67 | +0.33 [-1.33, +2.00] | 4 / 3 |
| antmaze-giant-stitch-v0/saw | 9.33 | 7.33 | +2.00 [-0.67, +4.67] | 12 / 6 |
| antmaze-large-navigate-v0/crl | 89.33 | 89.67 | -0.33 [-2.00, +1.33] | 4 / 5 |
| antmaze-large-navigate-v0/hiql | 92.92 | 92.92 | +0.00 [-0.83, +0.83] | 11 / 11 |
| antmaze-large-navigate-v0/saw | 90.33 | 90.67 | -0.33 [-2.67, +2.00] | 6 / 7 |
| antmaze-large-stitch-v0/crl | 57.67 | 51.33 | +6.33 [+0.67, +12.33] | 44 / 25 |
| antmaze-large-stitch-v0/hiql | 75.33 | 74.33 | +1.00 [-1.11, +3.22] | 52 / 43 |
| antmaze-large-stitch-v0/saw | 84.67 | 79.67 | +5.00 [+1.00, +9.00] | 28 / 13 |
| antmaze-teleport-navigate-v0/crl | 51.67 | 53.00 | -1.33 [-2.67, -0.33] | 0 / 4 |
| antmaze-teleport-navigate-v0/hiql | 42.11 | 42.44 | -0.33 [-1.00, +0.33] | 5 / 8 |
| antmaze-teleport-navigate-v0/saw | 44.33 | 44.33 | +0.00 [-1.33, +1.33] | 2 / 2 |
| antmaze-teleport-stitch-v0/crl | 27.00 | 26.00 | +1.00 [-2.67, +4.67] | 17 / 14 |
| antmaze-teleport-stitch-v0/hiql | 33.89 | 34.67 | -0.78 [-1.56, +0.00] | 6 / 13 |
| antmaze-teleport-stitch-v0/saw | 35.67 | 35.33 | +0.33 [-0.67, +1.33] | 2 / 1 |
| humanoidmaze-giant-navigate-v0/crl | 22.33 | 17.00 | +5.33 [+0.00, +10.67] | 46 / 30 |
| humanoidmaze-giant-navigate-v0/hiql | 30.89 | 20.33 | +10.56 [+6.78, +14.33] | 182 / 87 |
| humanoidmaze-giant-navigate-v0/saw | 51.33 | 41.00 | +10.33 [+4.00, +16.33] | 69 / 38 |
| humanoidmaze-giant-stitch-v0/crl | 6.33 | 4.33 | +2.00 [-1.33, +5.33] | 18 / 12 |
| humanoidmaze-giant-stitch-v0/hiql | 15.67 | 12.00 | +3.67 [-0.00, +7.67] | 31 / 20 |
| humanoidmaze-giant-stitch-v0/saw | 10.33 | 8.00 | +2.33 [-2.00, +6.33] | 22 / 15 |
| humanoidmaze-large-navigate-v0/crl | 34.00 | 29.67 | +4.33 [-1.67, +10.00] | 41 / 28 |
| humanoidmaze-large-navigate-v0/hiql | 53.08 | 51.25 | +1.83 [-0.67, +4.25] | 147 / 125 |
| humanoidmaze-large-navigate-v0/saw | 50.33 | 53.00 | -2.67 [-7.33, +2.00] | 30 / 38 |
| humanoidmaze-large-stitch-v0/crl | 18.33 | 15.33 | +3.00 [-1.67, +7.67] | 24 / 15 |
| humanoidmaze-large-stitch-v0/hiql | 35.33 | 30.78 | +4.56 [+2.11, +7.11] | 115 / 74 |
| humanoidmaze-large-stitch-v0/saw | 30.00 | 28.00 | +2.00 [-3.00, +7.00] | 32 / 26 |
| humanoidmaze-medium-navigate-v0/crl | 70.67 | 66.00 | +4.67 [-1.00, +10.00] | 47 / 33 |
| humanoidmaze-medium-navigate-v0/hiql | 91.83 | 91.50 | +0.33 [-2.33, +2.83] | 36 / 34 |
| humanoidmaze-medium-navigate-v0/saw | 89.00 | 88.33 | +0.67 [-2.67, +4.00] | 18 / 16 |
| pointmaze-giant-navigate-v0/crl | 63.60 | 48.67 | +14.93 [+12.27, +17.73] | 143 / 31 |
| pointmaze-giant-navigate-v0/hiql | 72.37 | 81.30 | -8.93 [-10.00, -7.90] | 48 / 316 |
| pointmaze-giant-navigate-v0/saw | 91.07 | 92.67 | -1.60 [-2.80, -0.40] | 6 / 18 |
| pointmaze-giant-stitch-v0/crl | 8.67 | 6.27 | +2.40 [+0.53, +4.27] | 27 / 9 |
| pointmaze-giant-stitch-v0/hiql | 43.20 | 33.87 | +9.33 [+6.40, +12.40] | 131 / 61 |
| pointmaze-giant-stitch-v0/saw | 22.13 | 11.20 | +10.93 [+8.13, +13.73] | 116 / 34 |
| pointmaze-large-navigate-v0/crl | 93.20 | 94.00 | -0.80 [-2.40, +0.93] | 19 / 25 |
| pointmaze-large-navigate-v0/hiql | 93.47 | 94.67 | -1.20 [-2.40, +0.00] | 5 / 14 |
| pointmaze-large-navigate-v0/saw | 83.47 | 83.47 | +0.00 [+0.00, +0.00] | 0 / 0 |
| pointmaze-large-stitch-v0/crl | 51.20 | 51.20 | +0.00 [-3.33, +3.33] | 83 / 83 |
| pointmaze-large-stitch-v0/hiql | 69.60 | 69.60 | +0.00 [-2.53, +2.67] | 45 / 45 |
| pointmaze-large-stitch-v0/saw | 73.20 | 69.07 | +4.13 [+1.60, +6.67] | 52 / 21 |

Paired 95% bootstrap intervals use 10,000 draws of reset index within goal and stream, shared across affected cases and checkpoints, conditional on these training weights. Raw counts and resource means pool episodes. Success and differences weight goals, checkpoints, training seeds and cells equally in that order. The margin arm is complete New Recovery including its extension policy. First-only variants control their own opportunities. Repeated programs can diverge after the first target.

[Scores](scores.csv) · [Paired contrasts](contrasts.csv) · [By checkpoint and goal](breakdown.csv) · [Profiles and receipt hashes](profile.csv) · [Coverage](summary.json)
