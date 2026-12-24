"""Local numerical checks. Run with python -B -m tests.test_rank."""

import unittest

import numpy as np

from methods.p26_rank import features, scores


def integrate(da, dx):
    a = np.vstack((np.zeros(da.shape[1]), np.cumsum(da, axis=0)))
    x = np.vstack((np.zeros((2, dx.shape[1])), np.cumsum(dx, axis=0)))
    return a, x


class RankTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(250126)
        self.a = self.rng.normal(size=(11, 3))
        self.x = self.rng.normal(size=(12, 5))

    def test_prefix_alignment(self):
        # Isolated command increase on the last completed transition. Only
        # x[11]-x[10] is aligned. An off-by-one pairing reverses the sign.
        a = np.zeros((11, 1))
        x = np.zeros((12, 1))
        a[10], x[11] = 3., 7.
        f = features(a, x)
        np.testing.assert_array_equal(f['paired'], [1.])
        np.testing.assert_array_equal(f['shift'], [-1.])
        x[0] = 500.
        for key, value in features(a, x).items():
            np.testing.assert_array_equal(value, f[key])
        x[10:] = 7.
        np.testing.assert_array_equal(features(a, x)['paired'], [-1.])
        with self.assertRaises(ValueError):
            features(np.vstack((a, [[1.]])), x)
        with self.assertRaises(ValueError):
            features(a, x[:-1])

    def test_direct_formula_and_leading_axes(self):
        a = self.rng.normal(size=(2, 1, 4, 11, 3))
        x = self.rng.normal(size=(2, 1, 4, 12, 5))
        f = features(a, x)
        self.assertEqual(f['paired'].shape, (2, 1, 4, 15))
        self.assertEqual(f['shift'].shape, (2, 1, 4, 15))
        self.assertEqual(f['raw'].shape, (2, 1, 4, 80))
        for index in np.ndindex(a.shape[:-2]):
            u, z = a[index], x[index]
            da = np.stack([u[i] - u[i-1] for i in range(1, 11)])
            dx = np.stack([z[i+1] - z[i] for i in range(1, 11)])
            da -= da.mean(0)
            dx -= dx.mean(0)
            for key, shift in [('paired', 0), ('shift', 5)]:
                cross = sum(np.outer(da[j], dx[(j-shift) % 10]) for j in range(10))
                np.testing.assert_allclose(f[key][index], (cross / np.linalg.norm(cross)).ravel(), atol=1e-14)
            raw = np.r_[da.ravel() / np.linalg.norm(da), dx.ravel() / np.linalg.norm(dx)]
            np.testing.assert_allclose(f['raw'][index], raw / np.sqrt(2), atol=1e-14)
        with self.assertRaises(ValueError):
            features(a, x[0])

    def test_joint_permutation(self):
        da, dx = np.diff(self.a, axis=0), np.diff(self.x[1:], axis=0)
        permutation = self.rng.permutation(10)
        original = features(self.a, self.x)
        reordered = features(*integrate(da[permutation], dx[permutation]))
        np.testing.assert_allclose(original['paired'], reordered['paired'], atol=1e-14)
        self.assertFalse(np.allclose(original['raw'], reordered['raw']))
        unpaired = features(*integrate(da, dx[permutation]))
        self.assertFalse(np.allclose(original['paired'], unpaired['paired']))

    def test_zero_and_constant_increments(self):
        a, x = integrate(np.ones((10, 3)), -np.ones((10, 5)))
        with np.errstate(all='raise'):
            for result in features(a, x).values():
                np.testing.assert_array_equal(result, np.zeros_like(result))
            for data in [(a, self.x), (self.a, x)]:
                f = features(*data)
                self.assertFalse(f['paired'].any() or f['shift'].any())
                self.assertAlmostEqual(np.linalg.norm(f['raw']), 1.)
        with self.assertRaises(ValueError):
            features(self.a, self.x * np.nan)

    def test_scores(self):
        first = features(self.a, self.x)
        passive = features(-self.a, self.x)
        donors = features(np.stack((self.a, -self.a, self.a)), np.stack((self.x, self.x, 0*self.x)))
        out = scores(first, passive, donors)
        self.assertEqual(set(out), {'paired', 'shift', 'passive', 'raw'})
        for v in out.values():
            self.assertEqual(v.shape, (3,))
        np.testing.assert_allclose(out['paired'], [1., -1., 0.], atol=1e-14)
        np.testing.assert_allclose(out['passive'], [-1., 1., 0.], atol=1e-14)
        np.testing.assert_allclose(out['raw'], [1., 0., 1/np.sqrt(2)], atol=1e-14)
        np.testing.assert_allclose(out['shift'], donors['paired'] @ first['shift'], atol=1e-14)
        self.assertFalse(np.allclose(out['shift'], out['paired']))
        empty = features(np.empty((0, 11, 3)), np.empty((0, 12, 5)))
        self.assertTrue(all(s.shape == (0,) for s in scores(first, passive, empty).values()))
        with self.assertRaises(ValueError):
            scores(donors, passive, donors)


if __name__ == '__main__':
    unittest.main()
