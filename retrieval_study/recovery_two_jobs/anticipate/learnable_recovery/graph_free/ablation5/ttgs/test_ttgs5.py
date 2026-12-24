"""Independent routing, scaling, fallback, grant, and target-accounting checks."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.sparse.csgraph import dijkstra

import ttgs5 as module

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import controller


class TTGS5(unittest.TestCase):
    def test_reverse_dijkstra(self):
        # Nonuniform point density and large gaps exercise soft penalties.
        rng = np.random.default_rng(347)
        xy = np.vstack([rng.uniform(0, 2, (144, 2)), rng.uniform(6, 8, (96, 2))])
        w = module.graph(xy, .05)
        self.assertGreater(w[0, 180], 24000)
        self.assertTrue(np.isinf(w.diagonal()).all())
        self.assertTrue((w >= 1.).all())
        expected = dijkstra(w, directed=True, indices=np.array([0, 31, 222]))
        for i, dst in enumerate((0, 31, 222)):
            pred, cost = module.tree(w, dst)
            np.testing.assert_allclose(cost, expected[i], rtol=1e-12)
            self.assertEqual(int(pred[dst]), -1)
            for src in range(len(w)):
                if src != dst:
                    # Extreme soft penalties can absorb an increment below one float64 ulp.
                    self.assertLessEqual(cost[pred[src]], cost[src])
                    visited = set()
                    u = src
                    while u != dst:
                        self.assertNotIn(u, visited)
                        visited.add(u)
                        u = int(pred[u])
                        self.assertTrue(0 <= u < len(w))
                    self.assertAlmostEqual(cost[src], w[src, pred[src]] + cost[pred[src]])

    def test_choices(self):
        path = np.array([[1., 0.], [2., 0.], [3., 0.], [5., 0.]])
        radius2 = 2.1 ** 2
        # Farthest reachable, no backwards motion, one step, native, final fallback.
        for x, goal, k, expected in [
            (1., 5.5, 0, (0, 2)), (1., 5.5, 2, (2, 3)),
            (0., 5.5, 0, (0, 1)), (4., 5.5, 2, (2, -1)),
            (1., 10., 2, (2, -1)), (5., 10., 1, (3, -1))
        ]:
            result = module.choose(np.array([x, 0.]), np.array([goal, 0.]), path, radius2, k)
            self.assertEqual(result, expected)
        self.assertEqual(module.choose(np.array([0., 0.]), np.array([1., 0.]), path[:1], 1., 0),
                         (0, -1))

    def test_grants_and_normalization(self):
        # Repeated paths from x=0 to x=10 with nonphysical reset jumps.
        obs = np.zeros((40, 101, 3), np.float32)
        obs[:, :, 0] = np.linspace(0, 10, 101)
        obs[:, :, 2] = np.arange(40)[:, None] + 1
        terminals = np.zeros((40, 101), np.uint8)
        terminals[:, -1] = 1
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
            path = Path(folder) / "fixture.npz"
            np.savez(path, observations=obs.reshape(-1, 3), terminals=terminals.ravel())
            p = module.Planner("antmaze-large-stitch-v0", path, None, None)
        self.assertAlmostEqual(p.unit, .1)
        self.assertAlmostEqual(p.radius2, 4.8**2)
        support = type("TestSupport", (), {
            "spec": controller._Spec(.5),
            "has_candidate": lambda self, xy: True})()
        adapter = p.adapter(controller, support, [0, 1])
        native = np.array([[10., 0., -1.], [0., 0., 0.]])
        state = np.zeros((2, 3))
        previous = 0.
        for t in range(251):
            if t == 52:
                state[0, 0] = 6.
            if t == 101:
                state[0, 0] = 0.
            cmd = adapter.goals(t, state, native, np.ones(2, bool))
            np.testing.assert_array_equal(cmd[1], native[1])
            if t < 50 or 150 <= t < 200:
                np.testing.assert_array_equal(cmd[0], native[0])
            else:
                np.testing.assert_array_equal(cmd[0], adapter.events[0][-1]["target"])
                if 52 <= t <= 100:
                    np.testing.assert_array_equal(cmd[0], native[0])
                else:
                    self.assertGreater(cmd[0, 2], previous)
        self.assertFalse(adapter.events[1])
        self.assertEqual([e["t"] for e in adapter.events[0]], [50, 100, 200, 250])
        self.assertEqual([e["stage"] for e in adapter.events[0]], [1, 2, 1, 2])
        for e in adapter.events[0]:
            d = e["diagnostics"]
            self.assertEqual(d["changed_steps"], d["graph_steps"])
            self.assertEqual(d["native_steps"] + d["graph_steps"], e["exposed_steps"])
        self.assertEqual(adapter.events[0][0]["diagnostics"]["changed_steps"], 2)


if __name__ == "__main__":
    unittest.main()
