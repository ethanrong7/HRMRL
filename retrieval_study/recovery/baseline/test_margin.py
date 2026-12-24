"""Check every supported interface without a simulator or private archive."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np

import point_recovery
import recovery
from gate import Gate


class Margin(unittest.TestCase):
    def test_xy_interfaces(self):
        cases = Path(__file__).resolve().parents[2] / "recovery_two_jobs/anticipate/learnable_recovery/graph_free/ablation5/analysis/results/by_seed.csv"
        with cases.open() as f:
            datasets = sorted({r["dataset"] for r in csv.DictReader(f)})
        self.assertEqual(len(datasets), 15)
        with tempfile.TemporaryDirectory() as root:
            for dataset in datasets:
                with self.subTest(dataset=dataset):
                    dim = recovery._spec(dataset).obs_dim
                    obs = np.zeros((16, 201, dim), dtype=np.float32)
                    obs[:, :, 0] = np.linspace(0, 8, 201)
                    obs[:, :, 1] = np.arange(16)[:, None] / 100
                    terminal = np.zeros(obs.shape[:2])
                    terminal[:, -1] = 1
                    path = Path(root) / (dataset + ".npz")
                    np.savez(path, observations=obs.reshape(-1, dim), terminals=terminal.ravel())
                    index = recovery.build(dataset, path, cache_dir=None)
                    if dataset.startswith("pointmaze-"):
                        guide = point_recovery.create(index, [3], dataset=dataset)
                    else:
                        guide = Gate(index, [3], "margin", None, dataset)
                    current = obs[:1, 0].copy()
                    goal = obs[:1, -1].copy()
                    for t in range(151):
                        y = guide.goals(t, current, goal, np.array([True]))
                        self.assertEqual(y.shape, goal.shape)
                        if t < 50:
                            np.testing.assert_array_equal(y, goal)
                        elif t == 50:
                            self.assertFalse(np.array_equal(y, goal))
                    np.testing.assert_array_equal(goal, obs[:1, -1])


if __name__ == "__main__":
    unittest.main()
