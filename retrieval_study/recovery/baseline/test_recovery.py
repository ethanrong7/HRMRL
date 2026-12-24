"""Small deterministic fixtures for the shared replay-only recovery controller."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

import recovery


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def fixture(self, dataset, n=24, length=151):
        spec = recovery._spec(dataset)
        obs = np.zeros((n, length, spec.obs_dim), np.float32)
        step = np.arange(length, dtype=np.float32)
        for i in range(n):
            direction = 1 if i % 2 else -1
            if spec.manipulation:
                obs[i, :, 19] = direction * step * .025
                obs[i, :, 12] = direction * step * .03
                obs[i, :, 17] = i * .001
            else:
                obs[i, :, 0] = direction * step * .1
                obs[i, :, 1] = i * .001
        if spec.scene:
            obs[..., 28] = 1
            obs[..., 32] = 1
        if dataset.startswith('ant'):
            obs[..., 2:] = 9  # Deliberately differs from original goal.
        terminals = np.zeros((n, length), bool)
        terminals[:, -1] = True
        obs = obs.reshape(-1, spec.obs_dim)
        path = self.root / f'{dataset}.npz'
        np.savez(path, observations=obs, terminals=terminals.reshape(-1))
        return obs, terminals.reshape(-1)

    def first_activation(self, dataset):
        obs, term = self.fixture(dataset)
        index = recovery.build(dataset, self.root, self.root / 'cache')
        reload = recovery.build(dataset, self.root, self.root / 'cache')
        np.testing.assert_array_equal(index.rows, reload.rows)
        np.testing.assert_array_equal(index.targets, reload.targets)
        self.assertFalse(np.any(np.cumsum(term)[index.rows] != np.cumsum(term)[index.rows + 49]))
        current = obs[:1].copy()
        final = current.copy()
        if index.spec.manipulation:
            final[:, 19] = 3.
            final[:, 12] = -5.  # Arbitrary arm target is irrelevant to goal distance.
        else:
            final[:, 0] = 10.
            if dataset.startswith('ant'):
                final[:, 2:] = -8.
        controllers = [recovery.Controller(index, mode, [123]) for mode in ('ranked', 'random', 'random')]
        before = index.spec.window
        for t in range(before):
            for controller in controllers:
                np.testing.assert_array_equal(controller.goals(t, current, final, [True]), final)
        outputs = [c.goals(before, current, final, [True]) for c in controllers]
        ranked, random, replicate = [c.events[0][0] for c in controllers]
        self.assertEqual(ranked['candidate_rows'], random['candidate_rows'])
        self.assertEqual(random, replicate)
        self.assertEqual(len(set(ranked['candidate_episodes'])), len(ranked['candidate_episodes']))
        self.assertLessEqual(len(ranked['candidate_rows']), recovery.MAX_CANDIDATES)
        self.assertEqual(ranked['score'], max(ranked['candidate_scores']))
        for event in (ranked, random):
            self.assertFalse(term[event['train_row']:event['endpoint_row']].any())
            expected = obs[event['endpoint_row']].copy()
            if not index.spec.manipulation:
                expected[2:] = final[0, 2:]
            np.testing.assert_array_equal(event['target'], expected)
        if not index.spec.manipulation:
            self.assertGreater(outputs[0][0, 0], 0.)  # Route/goal-aware preference.
        for t in range(before + 1, before + recovery.HORIZON):
            np.testing.assert_array_equal(controllers[0].goals(t, current, final, [True]), outputs[0])
        for t in range(before + recovery.HORIZON, before + recovery.HORIZON + recovery.COOLDOWN):
            np.testing.assert_array_equal(controllers[0].goals(t, current, final, [True]), final)
        self.assertEqual(len(controllers[0].events[0]), 1)
        controllers[0].goals(before + recovery.HORIZON + recovery.COOLDOWN, current, final, [True])
        self.assertEqual(len(controllers[0].events[0]), 2)

    def test_navigation(self):
        for dataset in ('pointmaze-large-navigate-v0', 'antmaze-giant-navigate-v0'):
            with self.subTest(dataset=dataset):
                self.first_activation(dataset)

    def test_manipulation(self):
        for dataset in ('cube-single-play-v0', 'scene-play-v0'):
            with self.subTest(dataset=dataset):
                self.first_activation(dataset)

    def test_no_candidate_no_fallback_and_no_inactive_trigger(self):
        dataset = 'pointmaze-giant-navigate-v0'
        self.fixture(dataset)
        index = recovery.build(dataset, self.root, None)
        controller = recovery.Controller(index, 'ranked', [0, 1, 2])
        obs = np.array([[200., 200.], [0., 0.], [0., 0.]], np.float32)
        final = obs + np.array([[10., 0.], [10., 0.], [0., 0.]], np.float32)
        for t in range(151):
            np.testing.assert_array_equal(controller.goals(t, obs, final, [True, False, True]), final)
        self.assertEqual(controller.events, [[], [], []])

    def test_reject_validation_file(self):
        with self.assertRaisesRegex(ValueError, 'training split'):
            recovery.build('pointmaze-large-navigate-v0', self.root / 'pointmaze-large-navigate-v0-val.npz', None)


if __name__ == '__main__':
    unittest.main()
