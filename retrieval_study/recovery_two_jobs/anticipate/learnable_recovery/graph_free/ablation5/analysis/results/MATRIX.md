# Recovery success by task and policy

27,150 paired starts per arm across 45 cells, 68 trained actors and 204 checkpoints. 1,020 checkpoint–goal batches. All arms use the same native tasks and deadlines.

Success percentages give equal weight to goals within each checkpoint, checkpoints within each training seed, training seeds within each cell, then cells. The algorithms share the resets within each recorded stream.

[Protocol](../../PROTOCOL.md) · [Matrix CSV](matrix.csv) · [Paired changes](contrasts.csv) · [Counts and durations](scores.csv) · [Seed means](by_seed.csv) · [Per-goal records](by_goal.csv)

[Effect sizes and costs](RESULTS.md)

The timing comparison uses a common 40% assistance ceiling. Realized use varies with the trajectory. All other columns use each controller’s full schedule. A bold number marks the largest unrounded success rate in that row among the displayed columns.

## Ranking and planning

Goal only removes the stall term from the score. Nearest start takes the future endpoint of the closest eligible trajectory. TTGS-L2 uses the same trigger but replans at each grant and can change the whole commanded goal. Full New is the archived graph controller with its own extension rule.

| Scope | Vanilla | Full New | Graph-free | Goal only | Nearest start | TTGS-L2 |
|---|---:|---:|---:|---:|---:|---:|
| **Overall** | 35.44 | 48.29 | **50.48** | 50.22 | 37.72 | 48.59 |
| CRL | 22.04 | 37.63 | **40.58** | 40.12 | 25.73 | 36.61 |
| HIQL | 38.90 | 53.48 | **54.83** | 54.81 | 42.16 | 52.88 |
| SAW | 45.36 | 53.76 | 56.04 | 55.72 | 45.26 | **56.29** |
| AntMaze | 44.42 | 48.92 | 49.84 | 49.81 | 44.64 | **50.94** |
| HumanoidMaze | 31.99 | 37.10 | 40.63 | 40.34 | 28.09 | **41.79** |
| PointMaze | 26.28 | 61.33 | **63.76** | 63.17 | 39.36 | 53.58 |
| Navigate | 52.01 | 63.34 | **64.92** | 64.56 | 56.04 | 63.26 |
| Stitch | 16.49 | 31.09 | **33.98** | 33.82 | 16.77 | 31.84 |
| AntMaze Giant Navigate · CRL | 7.33 | 12.00 | **13.67** | 13.00 | 8.00 | **13.67** |
| AntMaze Giant Navigate · HIQL | 68.42 | 67.92 | 67.83 | 67.92 | 65.17 | **68.50** |
| AntMaze Giant Navigate · SAW | 75.00 | 74.33 | 75.33 | 75.67 | 74.00 | **76.00** |
| AntMaze Giant Stitch · CRL | 0.00 | 0.00 | 1.00 | 1.00 | 0.00 | **2.00** |
| AntMaze Giant Stitch · HIQL | 3.00 | 4.67 | 5.00 | 5.00 | 3.33 | **7.67** |
| AntMaze Giant Stitch · SAW | 3.33 | 7.33 | 9.33 | 9.00 | 3.33 | **11.00** |
| AntMaze Large Navigate · CRL | 84.33 | **89.67** | 89.33 | 89.33 | 87.00 | 86.00 |
| AntMaze Large Navigate · HIQL | 92.58 | 92.92 | 92.92 | 93.08 | 92.17 | **93.25** |
| AntMaze Large Navigate · SAW | **91.67** | 90.67 | 90.33 | 90.00 | 91.00 | 90.67 |
| AntMaze Large Stitch · CRL | 16.67 | 51.33 | 57.67 | 57.33 | 21.33 | **63.67** |
| AntMaze Large Stitch · HIQL | 70.67 | 74.33 | 75.33 | **75.89** | 68.67 | 75.11 |
| AntMaze Large Stitch · SAW | 66.67 | 79.67 | 84.67 | 83.33 | 67.33 | **85.67** |
| AntMaze Teleport Navigate · CRL | 51.67 | **53.00** | 51.67 | 51.67 | 52.00 | 52.67 |
| AntMaze Teleport Navigate · HIQL | 42.56 | 42.44 | 42.11 | 42.00 | 41.11 | **42.78** |
| AntMaze Teleport Navigate · SAW | **44.67** | 44.33 | 44.33 | 44.33 | 43.67 | **44.67** |
| AntMaze Teleport Stitch · CRL | 11.00 | 26.00 | 27.00 | 28.00 | 17.33 | **31.33** |
| AntMaze Teleport Stitch · HIQL | 35.00 | 34.67 | 33.89 | 34.00 | 32.78 | **35.56** |
| AntMaze Teleport Stitch · SAW | 35.00 | 35.33 | 35.67 | 36.00 | 35.33 | **36.67** |
| HumanoidMaze Giant Navigate · CRL | 6.33 | 17.00 | 22.33 | 19.67 | 7.67 | **25.33** |
| HumanoidMaze Giant Navigate · HIQL | 10.00 | 20.33 | 30.89 | 30.89 | 8.78 | **32.44** |
| HumanoidMaze Giant Navigate · SAW | 36.67 | 41.00 | 51.33 | 53.00 | 31.33 | **54.67** |
| HumanoidMaze Giant Stitch · CRL | 0.33 | 4.33 | 6.33 | 6.00 | 0.67 | **7.33** |
| HumanoidMaze Giant Stitch · HIQL | 3.00 | 12.00 | 15.67 | 17.33 | 3.67 | **21.67** |
| HumanoidMaze Giant Stitch · SAW | 3.33 | 8.00 | 10.33 | 11.33 | 2.67 | **18.67** |
| HumanoidMaze Large Navigate · CRL | 22.67 | 29.67 | **34.00** | 31.00 | 15.67 | 32.33 |
| HumanoidMaze Large Navigate · HIQL | 48.50 | 51.25 | 53.08 | 53.67 | 37.92 | **55.75** |
| HumanoidMaze Large Navigate · SAW | 47.00 | **53.00** | 50.33 | 48.00 | 38.33 | 47.00 |
| HumanoidMaze Large Stitch · CRL | 12.33 | 15.33 | 18.33 | 19.00 | 9.67 | **19.67** |
| HumanoidMaze Large Stitch · HIQL | 27.78 | 30.78 | 35.33 | 33.67 | 21.89 | **35.56** |
| HumanoidMaze Large Stitch · SAW | 28.00 | 28.00 | **30.00** | 29.67 | 18.33 | 25.67 |
| HumanoidMaze Medium Navigate · CRL | 60.00 | 66.00 | **70.67** | 69.67 | 57.33 | 70.33 |
| HumanoidMaze Medium Navigate · HIQL | 88.83 | 91.50 | 91.83 | 92.50 | 86.50 | **93.17** |
| HumanoidMaze Medium Navigate · SAW | 85.00 | 88.33 | 89.00 | **89.67** | 81.00 | 87.33 |
| PointMaze Giant Navigate · CRL | 15.07 | 48.67 | **63.60** | 62.53 | 43.20 | 62.27 |
| PointMaze Giant Navigate · HIQL | 37.33 | **81.30** | 72.37 | 70.47 | 67.77 | 61.33 |
| PointMaze Giant Navigate · SAW | 67.47 | **92.67** | 91.07 | 91.33 | 85.07 | 87.47 |
| PointMaze Giant Stitch · CRL | 0.00 | 6.27 | **8.67** | 8.53 | 0.00 | 0.00 |
| PointMaze Giant Stitch · HIQL | 0.00 | 33.87 | 43.20 | **44.13** | 1.20 | 31.87 |
| PointMaze Giant Stitch · SAW | 0.00 | 11.20 | 22.13 | 21.33 | 0.27 | **35.87** |
| PointMaze Large Navigate · CRL | 42.93 | **94.00** | 93.20 | 93.07 | 64.40 | 67.33 |
| PointMaze Large Navigate · HIQL | 42.27 | **94.67** | 93.47 | 93.47 | 82.93 | 89.73 |
| PointMaze Large Navigate · SAW | 80.00 | **83.47** | **83.47** | **83.47** | 83.07 | **83.47** |
| PointMaze Large Stitch · CRL | 0.00 | 51.20 | 51.20 | **52.00** | 1.73 | 15.20 |
| PointMaze Large Stitch · HIQL | 13.60 | **69.60** | **69.60** | 68.13 | 18.53 | 48.80 |
| PointMaze Large Stitch · SAW | 16.67 | 69.07 | **73.20** | 69.60 | 24.13 | 59.60 |

## Intervention timing and handback

Compare Periodic and Random time against Capped stall. Compare Skip 50 and Recheck against unrestricted Graph-free. Skip 50 omits only the step-50 decision. Recheck can withhold the second grant if motion or progress resumes.

| Scope | Graph-free | Capped stall | Periodic | Random time | Skip 50 | Recheck |
|---|---:|---:|---:|---:|---:|---:|
| **Overall** | 50.48 | 50.45 | **51.00** | 50.61 | 50.17 | 44.67 |
| CRL | 40.58 | 40.50 | **42.79** | 41.77 | 40.31 | 32.50 |
| HIQL | **54.83** | 54.80 | 54.68 | 54.14 | 54.48 | 50.07 |
| SAW | 56.04 | **56.05** | 55.53 | 55.93 | 55.73 | 51.45 |
| AntMaze | **49.84** | **49.84** | 48.71 | 48.16 | 49.59 | 48.14 |
| HumanoidMaze | 40.63 | 40.64 | 43.95 | **44.04** | 40.33 | 38.11 |
| PointMaze | **63.76** | 63.63 | 63.25 | 62.51 | 63.34 | 47.66 |
| Navigate | 64.92 | 64.93 | **65.19** | 64.08 | 64.72 | 61.83 |
| Stitch | 33.98 | 33.90 | 34.79 | **35.22** | 33.55 | 25.06 |
| AntMaze Giant Navigate · CRL | 13.67 | 13.67 | **24.33** | 16.33 | 13.33 | 15.67 |
| AntMaze Giant Navigate · HIQL | 67.83 | 67.83 | 52.17 | 52.75 | **68.17** | 67.92 |
| AntMaze Giant Navigate · SAW | **75.33** | **75.33** | 64.33 | 62.00 | 73.33 | 74.67 |
| AntMaze Giant Stitch · CRL | **1.00** | **1.00** | 0.67 | 0.67 | 0.67 | 0.00 |
| AntMaze Giant Stitch · HIQL | 5.00 | 5.00 | **6.67** | 4.33 | 5.00 | 3.33 |
| AntMaze Giant Stitch · SAW | 9.33 | 9.33 | 11.00 | **13.67** | 8.00 | 8.00 |
| AntMaze Large Navigate · CRL | **89.33** | **89.33** | 87.33 | 88.00 | **89.33** | **89.33** |
| AntMaze Large Navigate · HIQL | 92.92 | 92.92 | 91.58 | 91.08 | 92.75 | **93.00** |
| AntMaze Large Navigate · SAW | 90.33 | 90.33 | 89.67 | 86.67 | 90.33 | **91.00** |
| AntMaze Large Stitch · CRL | 57.67 | 57.67 | 62.67 | **65.33** | 57.00 | 38.33 |
| AntMaze Large Stitch · HIQL | **75.33** | **75.33** | 74.44 | 73.89 | 74.89 | 74.67 |
| AntMaze Large Stitch · SAW | **84.67** | **84.67** | 81.67 | 82.33 | **84.67** | 81.00 |
| AntMaze Teleport Navigate · CRL | 51.67 | 51.67 | 47.33 | 48.00 | 51.67 | **52.67** |
| AntMaze Teleport Navigate · HIQL | 42.11 | 42.11 | 39.56 | 40.33 | 42.22 | **42.44** |
| AntMaze Teleport Navigate · SAW | 44.33 | 44.33 | 41.33 | 40.00 | 44.33 | **44.67** |
| AntMaze Teleport Stitch · CRL | 27.00 | 27.00 | 32.67 | **33.00** | 27.00 | 19.67 |
| AntMaze Teleport Stitch · HIQL | 33.89 | 33.89 | **35.00** | 32.22 | 33.67 | 34.56 |
| AntMaze Teleport Stitch · SAW | 35.67 | 35.67 | 34.33 | **36.33** | **36.33** | 35.67 |
| HumanoidMaze Giant Navigate · CRL | 22.33 | 22.33 | 25.33 | **26.33** | 22.00 | 18.67 |
| HumanoidMaze Giant Navigate · HIQL | 30.89 | 30.89 | 42.11 | **42.33** | 28.78 | 23.78 |
| HumanoidMaze Giant Navigate · SAW | 51.33 | 51.33 | **63.00** | 61.67 | 51.67 | 50.33 |
| HumanoidMaze Giant Stitch · CRL | 6.33 | 6.33 | 11.67 | **14.00** | 6.33 | 4.33 |
| HumanoidMaze Giant Stitch · HIQL | 15.67 | 15.67 | 22.00 | **24.00** | 15.00 | 11.67 |
| HumanoidMaze Giant Stitch · SAW | 10.33 | 10.33 | 18.00 | **23.33** | 10.67 | 6.67 |
| HumanoidMaze Large Navigate · CRL | 34.00 | 34.00 | **36.67** | 34.00 | 35.33 | 29.33 |
| HumanoidMaze Large Navigate · HIQL | 53.08 | 53.08 | **57.42** | 53.58 | 52.75 | 51.75 |
| HumanoidMaze Large Navigate · SAW | 50.33 | 50.33 | **54.00** | **54.00** | 49.00 | 50.00 |
| HumanoidMaze Large Stitch · CRL | 18.33 | 18.33 | 18.67 | **20.00** | 16.33 | 17.33 |
| HumanoidMaze Large Stitch · HIQL | 35.33 | 35.33 | 36.11 | **37.44** | 34.44 | 30.67 |
| HumanoidMaze Large Stitch · SAW | 30.00 | 30.00 | 29.67 | 26.67 | **31.00** | 28.67 |
| HumanoidMaze Medium Navigate · CRL | **70.67** | 70.33 | 67.33 | 66.67 | 69.33 | 67.33 |
| HumanoidMaze Medium Navigate · HIQL | 91.83 | 92.00 | 92.67 | 89.50 | 92.00 | **93.17** |
| HumanoidMaze Medium Navigate · SAW | 89.00 | 89.33 | 84.67 | 87.00 | **90.33** | 88.00 |
| PointMaze Giant Navigate · CRL | 63.60 | 63.60 | **69.60** | 64.40 | 63.47 | 49.60 |
| PointMaze Giant Navigate · HIQL | **72.37** | **72.37** | 71.67 | 72.30 | **72.37** | 67.30 |
| PointMaze Giant Navigate · SAW | **91.07** | **91.07** | 90.53 | 90.93 | **91.07** | 73.07 |
| PointMaze Giant Stitch · CRL | **8.67** | 8.13 | 7.47 | 7.20 | 8.53 | 0.13 |
| PointMaze Giant Stitch · HIQL | **43.20** | **43.20** | 33.60 | 32.00 | 42.80 | 15.33 |
| PointMaze Giant Stitch · SAW | **22.13** | **22.13** | 15.87 | 17.07 | 18.67 | 2.00 |
| PointMaze Large Navigate · CRL | 93.20 | 93.20 | **94.27** | 92.27 | 93.20 | 77.20 |
| PointMaze Large Navigate · HIQL | 93.47 | 93.47 | **94.53** | 94.13 | 93.47 | 90.40 |
| PointMaze Large Navigate · SAW | 83.47 | 83.47 | 83.07 | **83.73** | 83.07 | 82.67 |
| PointMaze Large Stitch · CRL | 51.20 | 50.93 | **55.87** | 50.40 | 51.07 | 7.87 |
| PointMaze Large Stitch · HIQL | 69.60 | 68.93 | 70.67 | **72.13** | 68.93 | 51.07 |
| PointMaze Large Stitch · SAW | 73.20 | 73.07 | 71.87 | **73.60** | 73.47 | 55.33 |
