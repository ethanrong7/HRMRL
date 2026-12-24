"""Expose the archived original M8 and context M8 as p02/p03 action arms."""

from hashlib import sha256

import numpy as np

from .frozen_m8_bank import MovementBank
from .frozen_m8_context import wrap


COMMAND_BUDGET = 40
CALIBRATION = {
    28: (2_564_488, 0.33183814883232043,
         '6c5f8e820cff5deb114f7d1623172d7d46a5c5ce39e9f093cfd61951363579d8',
         '2aa4834f04b80feeef03030f620bddcc895b98f5e0efff6ea06d62b7cec26df8'),
    40: (1_218_853, 0.3866476818919179,
         '2dfd8270b0434c9ca3fb7191c352713b2d91940d083ba5419d82a53944844672',
         'ab6ef24d07000a4fc71e59e669663c6bc63ff4e6eb99898cb215e44db9adacdf'),
}


def calibration_sha(values, dtype):
    return sha256(np.asarray(values, dtype=dtype).tobytes()).hexdigest()


class Control:
    """Use the frozen train-only calibration, independent of the worker's fit seed."""

    def __init__(self, obs, act, terminals, seed):
        observations = np.asarray(obs)
        if observations.shape not in ((1_001_000, 28), (1_001_000, 40)):
            raise ValueError('M8 requires one original Cube or Scene training archive')
        ends = np.flatnonzero(np.asarray(terminals).reshape(-1))
        np.testing.assert_array_equal(ends, np.arange(1, 1001) * 1001 - 1)
        self.bank = MovementBank(observations, act, terminals)
        segments, threshold, expected_indices, expected_distances = CALIBRATION[observations.shape[1]]
        actual_indices = calibration_sha(self.bank.calib, '<i8')
        actual_distances = calibration_sha(self.bank.calibration_distances, '<f8')
        if (self.bank.receipt['eligible_episodes'] != 1000 or len(self.bank.rows) != segments
                or self.bank.threshold != threshold or actual_indices != expected_indices
                or actual_distances != expected_distances):
            raise ValueError('Training archive or calibrated replay bank differs from frozen M8')
        self.context = wrap(self.bank, mode='context')
        self.stats = dict(self.bank.receipt, command_budget=COMMAND_BUDGET,
                          calibration_indices_sha256=actual_indices,
                          calibration_distances_sha256=actual_distances,
                          context_columns=self.context.context)

    def reset(self, initial_obs, goals):
        self.initial = np.array(initial_obs, copy=True)
        self.commands = np.zeros(len(goals), dtype=np.int32)
        self.queries = np.zeros(len(goals), dtype=np.int32)

    def propose(self, t, obs, goals, active, native_actions, mode):
        if mode not in ('m8', 'context'):
            raise ValueError(f'Unknown archived replay arm {mode!r}')
        queried = active & (self.commands < COMMAND_BUDGET)
        indices = np.flatnonzero(queried)
        supported = np.zeros(len(active), dtype=bool)
        distance = np.zeros(len(active), dtype=np.float64)
        actions = np.full(native_actions.shape, np.nan, dtype=np.float32)
        if len(indices):
            batch, targets = obs[indices], goals[indices]
            if mode == 'm8':
                result = self.bank.query(batch, targets)
            else:
                result = self.context.query(batch, targets, self.initial[indices])
            selected = indices[result['supported']]
            supported[selected] = True
            actions[selected] = result['proposal'][result['supported']]
            distance[indices] = result['dist'][:, -1]
            self.commands[selected] += 1
            self.queries[indices] += 1
        return None, actions, dict(offered=supported, queried=queried, replay_distance=distance,
                                   commands=self.commands.copy(), queries=self.queries.copy())
