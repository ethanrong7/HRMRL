# Use the graph-free selector

Copy [controller.py](controller.py) and [selector.py](selector.py) together, or import them from this directory. Inference needs NumPy and SciPy. The output is a target for the existing frozen actor. Do not change the evaluation goal or the simulator's native reward. These two modules have no dependency on a value model, original recovery code, route index, saved simulator state or TTGS artifacts.

## Rank a menu you already have

If the caller already supplies up to 16 **real endpoints** 50 actions later, use their coordinates in the original order. Keep all other native goal fields unchanged. The same precomputation is reusable for different goals, seeds and actors on one archive.

```python
import numpy as np
from selector import Model

with np.load(training_npz, allow_pickle=False) as data:
    xy = data["observations"][:, :2].astype(np.float32)
    model = Model(xy, data["terminals"].reshape(-1), variant="symmetric")

# Call only for a nonempty menu of supported segments.
scores = model.score(current_xy, goal_xy, candidate_endpoints_xy)
chosen = int(np.argmax(scores))  # ties retain the first candidate
actor_goal = native_goal.copy()
actor_goal[:2] = candidate_endpoints_xy[chosen]
```

## Retrieve the candidates and reproduce the controller

```python
from controller import Recovery

recovery = Recovery("pointmaze-giant-stitch-v0", training_npz)
ranked = recovery.rank(current_xy, goal_xy)
# Each result contains the raw start row, target XY and regression score.
# An empty list means there is no eligible segment.

# For a complete rollout, start a new synchronous batch with reset.
recovery.reset(batch_size)
# For each timestep beginning at t=0, call commands once.
actor_goals, charged, selected = recovery.commands(observations, native_goals, active)
actions = actor(observations, actor_goals)
```

Use batched row-major floating observations and native actor goals. Supply a Boolean active mask. Rows that finish early must remain inactive until the batch ends. The controller stores separate histories. The selected mask marks actual XY substitutions. A second window without support counts against the intervention allowance and uses the original goal. The method assumes a complete training archive with terminal markers, the maze coordinate convention and fixed physical unit scales used in the study. Do not transfer this XY API to a manipulation task. See the separate [XYZ experiment](transfer/README.md).

## What it computes

For each episode take positions every five actions, pairing each start with the observation ten actions later inside the same episode. Let X and Y denote their bilinear features at spacing 0.75. Set D = Y − X. Fit a single symmetric moment matrix

```text
M = (DᵀD + 0.0025 (XᵀX + YᵀY)) / 2 + 0.0001 I
K(a,b) = φ(a)ᵀ M⁻¹ φ(b)
R(y) = K(y,g) − K(y,o) K(o,g) / K(o,o)
```

Here o is the current position, g the task goal and y a candidate endpoint. Two linear solves give the responses to the origin and the destination. The production code avoids dividing by unsupported boundaries and divides by R(g) only if sufficiently positive. Choose the largest response. The scores can encode reachability but are uncalibrated. The subtraction sets the supported origin response to zero. This alone does not establish avoidance of a return to the stall. The mass term attenuates more distant contributions. Motion reversal leaves the final estimator invariant. The method never outputs a route.

The menu uses at most 2,048 nearby logged starts as a search pool, a 0.75 radius, displacement above 0.03 and the nearest 16 distinct episodes. The spatial index performs only a local query. Every 50 steps, the original trigger considers displacement below 1 and progress below 0.5 when outside the goal margin (Point 1, walking 0.5). An eligible stall receives one 50-step redirect and a second if still outside the margin and active. Restore native control for the cooldown before another stall. The repeated controller can diverge from New's conditional extensions.

The archived matrix used an instrumented comparator runner. The standalone [controller](controller.py) keeps its scheduling and local selection logic. Run `python -B test_controller.py` from this directory to check the interface on synthetic trajectories.
