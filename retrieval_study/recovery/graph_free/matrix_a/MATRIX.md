# Graph-free recovery on the 45-cell navigation matrix

Each cell gives **graph-free success %** / New Recovery success % (change in percentage points). Each dataset has the same weight. Within a cell, average over training seeds, 800k, 900k and 1M checkpoints, and all five goals. The 27,150 starts are paired with the original evaluation.

| Dataset | HIQL | CRL | SAW |
|---|---:|---:|---:|
| PointMaze Large Navigate | **93.47** / 94.67 (-1.20) | **93.20** / 94.00 (-0.80) | **83.47** / 83.47 (+0.00) |
| PointMaze Giant Navigate | **72.37** / 81.30 (-8.93) | **63.60** / 48.67 (+14.93) | **91.07** / 92.67 (-1.60) |
| PointMaze Large Stitch | **69.60** / 69.60 (+0.00) | **51.20** / 51.20 (+0.00) | **73.20** / 69.07 (+4.13) |
| PointMaze Giant Stitch | **43.20** / 33.87 (+9.33) | **8.67** / 6.27 (+2.40) | **22.13** / 11.20 (+10.93) |
| AntMaze Large Navigate | **92.92** / 92.92 (+0.00) | **89.33** / 89.67 (-0.33) | **90.33** / 90.67 (-0.33) |
| AntMaze Giant Navigate | **67.83** / 67.92 (-0.08) | **13.67** / 12.00 (+1.67) | **75.33** / 74.33 (+1.00) |
| AntMaze Large Stitch | **75.33** / 74.33 (+1.00) | **57.67** / 51.33 (+6.33) | **84.67** / 79.67 (+5.00) |
| AntMaze Giant Stitch | **5.00** / 4.67 (+0.33) | **1.00** / 0.00 (+1.00) | **9.33** / 7.33 (+2.00) |
| AntMaze Teleport Navigate | **42.11** / 42.44 (-0.33) | **51.67** / 53.00 (-1.33) | **44.33** / 44.33 (+0.00) |
| AntMaze Teleport Stitch | **33.89** / 34.67 (-0.78) | **27.00** / 26.00 (+1.00) | **35.67** / 35.33 (+0.33) |
| HumanoidMaze Medium Navigate | **91.83** / 91.50 (+0.33) | **70.67** / 66.00 (+4.67) | **89.00** / 88.33 (+0.67) |
| HumanoidMaze Large Navigate | **53.08** / 51.25 (+1.83) | **34.00** / 29.67 (+4.33) | **50.33** / 53.00 (-2.67) |
| HumanoidMaze Giant Navigate | **30.89** / 20.33 (+10.56) | **22.33** / 17.00 (+5.33) | **51.33** / 41.00 (+10.33) |
| HumanoidMaze Large Stitch | **35.33** / 30.78 (+4.56) | **18.33** / 15.33 (+3.00) | **30.00** / 28.00 (+2.00) |
| HumanoidMaze Giant Stitch | **15.67** / 12.00 (+3.67) | **6.33** / 4.33 (+2.00) | **10.33** / 8.00 (+2.33) |
| **Mean** | **54.83** / 53.48 (+1.35) | **40.58** / 37.63 (+2.95) | **56.04** / 53.76 (+2.28) |

**Overall**  **50.48** / 48.29 (+2.19) across the three algorithms. Raw counts give greater weight to the cells with more training seeds or larger batches. Differences use unrounded data.

[Paired intervals and wins](RESULTS.md) · [All arms](scores.csv) · [Training seeds](by_seed.csv) · [Goal and checkpoint results](breakdown.csv) · [Report](../README.md)
