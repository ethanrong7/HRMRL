"""Evaluate OGBench play tasks with matched environment and action-space RNGs."""

from contextlib import contextmanager
from functools import cached_property
from hashlib import file_digest
import os
from pathlib import Path
import sys
from unittest.mock import patch

# Configure CPU evaluation before importing the runner or numerical libraries.
os.environ.update(JAX_PLATFORMS='cpu', JAX_ENABLE_X64='0', JAX_THREEFRY_PARTITIONABLE='false',
                  JAX_DEFAULT_MATMUL_PRECISION='highest', XLA_PYTHON_CLIENT_PREALLOCATE='false',
                  OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', MUJOCO_GL='disable')

from package import configure_imports

configure_imports()

import gymnasium as gym
from ogbench.manipspace.envs.manipspace_env import ManipSpaceEnv
import pilot


class SeededActionReset(gym.Wrapper):
    def reset(self, *, seed=None, options=None):
        if seed is None:
            raise ValueError('Paired manipulation evaluation requires an explicit reset seed.')
        # OGBench synthesizes goal observations with random actions while
        # resetting. Gym's environment seed does not seed the action space.
        self.action_space.seed(pilot.derive_seed(seed, 3))
        return self.env.reset(seed=seed, options=options)


@contextmanager
def paired_action_spaces():
    # The environment creates a Box on every access. Cache it so the reset
    # procedure samples from the same Box seeded by the wrapper.
    seeded_space = cached_property(ManipSpaceEnv.action_space.fget)
    seeded_space.__set_name__(ManipSpaceEnv, 'action_space')
    with patch.object(ManipSpaceEnv, 'action_space', seeded_space):
        yield


def main():
    if sys.argv[1:2] != ['evaluate'] or '--out' not in sys.argv[2:-1]:
        raise SystemExit('Use evaluate with an explicit --out directory.')
    output = Path(sys.argv[sys.argv.index('--out') + 1])
    make_environment = pilot.make_environment

    def paired_environment(dataset):
        if not dataset.startswith(('cube-', 'scene-')):
            raise ValueError(f'Expected an OGBench play dataset, got {dataset}.')
        return SeededActionReset(make_environment(dataset))

    with patch.object(pilot, 'make_environment', paired_environment), paired_action_spaces():
        pilot.main()

    with Path(__file__).open('rb') as stream:
        code_hash = file_digest(stream, 'sha256').hexdigest()
    pilot.write(output / 'evaluation-reset.json', dict(reset_seed='protocol.episode_seed',
                action_space_seed='derive_seed(episode_seed, 3)', code_sha256=code_hash))


if __name__ == '__main__':
    main()
