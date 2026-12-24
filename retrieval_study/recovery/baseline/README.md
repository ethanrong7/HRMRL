# Graph-based comparison

The original New Recovery controller is called `margin` in the archived evaluation. It builds a graph from within-episode position changes. It can extend a recovery when there is enough evidence of route progress. The [symmetric controller](../../recovery_two_jobs/anticipate/learnable_recovery/graph_free/) shares the local retrieval idea but uses a different ranking and extension schedule. Their contrast measures the combined change.

Run from this directory using Python 3.12, NumPy and SciPy. The training archive must use the original OGBench coordinates, observations and binary terminal flags. Supply a fresh list of seeds for each synchronous batch.

```python
import recovery
import point_recovery
from gate import Gate

index = recovery.build(dataset, training_npz, cache_dir=None)
if dataset.startswith("pointmaze-"):
    guide = point_recovery.create(index, seeds, dataset=dataset)
else:
    guide = Gate(index, seeds, "margin", None, dataset)

# For every timestep from zero, keep the simulator goal unchanged.
command = guide.goals(t, observations, native_goals, active)
actions = actor(observations, command)
```

The portable version maps the 15 navigation archives to their native observation widths in `recovery._spec`. It enables PointMaze Stitch directly and keeps only the two route interpolation functions used by the walking controller from `forecast.py`. The original fixed seed list, cues, transition checks, episode boundaries and deadlines are necessary to reproduce a particular comparison. The timing and data loader used by an external environment remain the caller's responsibility.

Run `python -B test_recovery.py` and `python -B test_margin.py` to check the replay index and the Point, Ant and Humanoid interfaces using synthetic trajectories.
