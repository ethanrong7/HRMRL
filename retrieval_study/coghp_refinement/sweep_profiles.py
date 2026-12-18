"""Locked Table 1 dataset slate and paired CoGHP settings."""

# Name, official episode cap, and overrides shared by both policies.
SWEEP = {
    'antmaze-medium-navigate-v0': (1000, dict(feature_dim=128, num_subgoals=3, subgoal_steps=25)),
    'antmaze-large-navigate-v0': (1000, dict(feature_dim=128, num_subgoals=1, subgoal_steps=50)),
    'antmaze-giant-navigate-v0': (1000, dict(feature_dim=128, num_subgoals=2, subgoal_steps=50)),
    'antmaze-teleport-navigate-v0': (1000, dict(feature_dim=128, num_subgoals=2, subgoal_steps=50)),
    'antmaze-medium-stitch-v0': (1000, dict(feature_dim=128, num_subgoals=3, subgoal_steps=25)),
    'antmaze-large-stitch-v0': (1000, dict(feature_dim=128, num_subgoals=1, subgoal_steps=50)),
    'antmaze-teleport-stitch-v0': (1000, dict(feature_dim=128, num_subgoals=2, subgoal_steps=50)),
    'humanoidmaze-medium-navigate-v0': (2000, dict(feature_dim=128, num_subgoals=1, subgoal_steps=100, discount=0.995)),
    'humanoidmaze-medium-stitch-v0': (2000, dict(feature_dim=128, num_subgoals=1, subgoal_steps=100, discount=0.995)),
    'humanoidmaze-giant-navigate-v0': (4000, dict(feature_dim=128, num_subgoals=2, subgoal_steps=100, discount=0.995)),
    'cube-single-play-v0': (200, dict(feature_dim=32, num_subgoals=1, subgoal_steps=10, gc_enc=None)),
    'cube-double-play-v0': (500, dict(feature_dim=128, num_subgoals=1, subgoal_steps=10, gc_enc=None, lr=3e-5)),
    'scene-play-v0': (750, dict(feature_dim=256, num_subgoals=1, subgoal_steps=10, gc_enc=None)),
}

SWEEP_CHECKPOINTS = (50_000, 100_000)
SWEEP_EPISODES_PER_GOAL = 50
