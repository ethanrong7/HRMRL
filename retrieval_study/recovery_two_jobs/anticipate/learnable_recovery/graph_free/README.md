# Recovery without an explicit route search

The [controller](controller.py) checks progress every 50 actions. When a stall has local support in the training data, it gives the frozen actor a temporary XY goal selected from up to 16 logged trajectories. The [selector](selector.py) fits a spatial score using pairs of positions ten actions apart within an episode. It ranks real endpoints 50 actions ahead. The original task goal and deadline stay fixed. See [usage and equations](USING.md) and [what the score identifies](../../../../recovery/mechanism/).

## Evaluation panels

| Panel | What changes | Interpretation |
| --- | --- | --- |
| [Historical navigation panel](matrix_a/RESULTS.md) | 45 cells with three late checkpoints per fit | Includes the mass-free spatial score. The historical arm names are preserved. |
| [Paired ablations](ablation5/) | Same 27,150 starts with 11 programs | The repeated vanilla, margin and symmetric rows overlap with the historical panel. Count them once. |
| [Fresh resets](confirmation/RESULTS.md) | 2,250 starts at 1M, one existing actor per cell | New initial conditions with already trained weights. Its shortest-path ranking control differs from triggered TTGS-L2. |
| [Manipulation](transfer/) | 300 starts with XYZ targets | Separate pilot with a different command window. |

Open [matrix.html](ablation5/matrix.html) locally for the interactive results or use the [Markdown table](ablation5/analysis/results/MATRIX.md). The viewer works offline. Its optional smoke test runs with `node ablation5/test_explore.js` from this directory.

## Audit the matrix

Run `python -B verify_panel.py` here to reproduce the main macro means, goals, paired wins and losses, and overall paired 95% intervals. The [results directory](ablation5/analysis/results/) contains the following files.

- `episodes.csv` gives one row per paired reset. Each controller column is binary success. The join key is `key, goal, episode`. Reset, actor and controller RNG seeds are separate.
- `inputs.csv` records SHA-256 hashes of the training archive, checkpoint and inference artifact, plus the horizon. It identifies the assets without distributing them.
- `profile.csv` links each checkpoint and goal to its seed, original reset stream, worker timings and source digests.
- `by_goal.csv`, `by_seed.csv` and `matrix.csv` report progressively aggregated measurements. `scores.csv` and `contrasts.csv` include subgroup estimates. `costs.csv` measures processing in the evaluation harness.
- `summary.json` records coverage, exact fractional percentages, bootstrap settings and manifest digests.

A rescue is success with assistance on a start where the unaided actor failed. A harm is the reverse. Intervals use 10,000 shared resamples of reset indices per goal and reset stream. Shorter runs share the corresponding prefix. This conditions on the evaluated actors, goals and selection decisions. A fresh actor replication is still needed to estimate variation across training runs.

The archived runners instrumented the policies to record events. This release provides the core decision logic and a reader for the outcomes. The original ablation harness uses external checkpoints and raw traces. Those inputs remain outside this repository.
