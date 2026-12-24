# Offline recovery diagnostics

Frozen-policy experiments on whether commands, subgoals and movement evidence from an offline archive improve recovery. [Study index](STUDIES.md) summarizes p01–p28, including failed screens and controls. [Aggregate results](results/) keep dataset and goal summaries separate from individual trajectories. The included [p28 protocol](P28_PROTOCOL.md) and [decision](P28_DECISION.md) cover repeatability across disjoint donor episodes.

## Local checks

Use Python 3.12 with NumPy and SciPy. Run these commands from this directory.

```bash
python -B -m unittest tests.test_sham tests.test_rank
python -B -m tests.test_statistics
python -B -m tests.test_repeatability
```

The tests use synthetic data. They exercise action bounds and the Sham radius, donor separation and timing across all five observation schemas, and paired statistics against an explicit calculation.

## Reuse the controller or statistics

Import `methods.p28_repeatability.Controller` and construct it with training `observations`, `actions`, `terminals`, and `seed=241224`. These are aligned numeric arrays with one row per observation and action. A terminal marks the last observation of an episode. The p23 representation reads maze XY from columns 0–1 and cube XYZ from columns 19–21. The archived observation and action widths are Point 2/2, Ant 29/8, Humanoid 69/21, Cube 28/5, and Scene 40/5. Use the original encoding and normalized actions in [−1, 1]. The controller derives donor episode IDs from the terminal markers.

Call `reset(initial_observations, goals)` separately for each arm. Call `propose(t, observations, goals, active, native_actions, mode)` before each simulator step. The `active` mask has one Boolean per row and `native_actions` comes from the frozen actor using the untouched native goals. Results are `(targets, actions, metadata)` with an optional fourth mixing array in earlier controllers. A fully `NaN` row leaves the corresponding native input in effect. Keep the simulator's native goal and deadline. The portable [rollout](methods/rollout.py) accepts a caller-provided evaluator and frozen actor, uses batches of ten, and verifies shared prefixes. Its `evaluate` interface also needs the evaluator's reset, native-goal, array digest, success and dataset functions used in `rollout()` and `pair_arm()`. p23's envelope and p04's transfer test additionally take `controller.actor = actor`. p26's response test takes `controller.horizon` before reset and `controller.observe(t, obs, native, executed, active)` after clipping and before the simulator step.

To score your own p28 case table, run `python -B -m methods.p28_report cases.csv`. The CSV needs `dataset`, `task`, `slot`, `offered`, `t`, `error`, `vanilla`, `aim_a`, `blind_a`, `sham_a`, `aim_b`, `blind_b`, and `sham_b`. Outcomes and offers are binary. Each dataset has five native goals with ten ordered slots per goal. Set `t` blank and `error` to zero when there was no offer. Otherwise use the first offer step and the Euclidean norm of its requested displacement. The CLI emits the same within-goal permutation and paired bootstrap statistics and applies the panel gate. Published aggregate tables summarize the original audit and contain no case rows to feed this CLI.

The snapshot includes controller and scoring logic for representative pilots, along with aggregate findings for the earlier studies. Use your own compatible archive, frozen actor and simulator to reproduce rollouts. Timing and split seeds preserve the frozen methods. Native-state and action parity is part of the experimental protocol. Retrospective handoff, predictive and closed-loop results answer different questions. Intervals are conditional on the evaluated starts and checkpoints.
