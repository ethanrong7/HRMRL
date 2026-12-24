"""Numerical tests for the fixed-radius actuator direction control."""

import unittest

import numpy as np

from methods import p28_sham as sham


DIMS = (2, 5, 8, 21)


class TestSham(unittest.TestCase):
    def check_action(self, native, aim, seed):
        original, desired = native.copy(), aim.copy()
        action, fallback = sham.command_with_fallback(native, aim, seed)
        np.testing.assert_array_equal(action, sham.command(native, aim, seed))
        np.testing.assert_array_equal(original, native)
        np.testing.assert_array_equal(desired, aim)
        self.assertEqual(action.dtype, np.float32)
        self.assertEqual(action.shape, native.shape)
        self.assertTrue((np.abs(action) <= 1).all())
        r = np.linalg.norm(aim.astype(float) - native)
        actual = np.linalg.norm(action.astype(float) - native)
        self.assertLessEqual(abs(r - actual), 2e-6)
        self.assertLessEqual(abs(float(np.linalg.norm(aim-native)) -
                                 float(np.linalg.norm(action-native))), 2e-6)
        return action, fallback

    def test_many_saturations(self):
        rng = np.random.default_rng(241224028)
        for d in DIMS:
            for j in range(120):
                native = rng.uniform(-1, 1, d).astype(np.float32)
                cap = rng.choice([-1., 1.], d).astype(np.float32)
                saturated = rng.random(d) < (j % 5) / 4
                native[saturated] = cap[saturated] * (1 if j % 2 else .9999999)
                aim = np.clip(native + rng.normal(size=d) * (.01, .5, 3.)[j % 3], -1, 1).astype(np.float32)
                self.check_action(native, aim, d * 1000 + j)

    def test_center_faces_and_singleton(self):
        for d in DIMS:
            center = np.zeros(d, np.float32)
            face = np.ones(d, np.float32)
            self.assertFalse(self.check_action(center, center, 5)[1])
            self.assertFalse(self.check_action(face, face, 5)[1])
            # Inward folding makes all directions feasible for this radius.
            close = face.copy()
            close[0] = .5
            self.assertFalse(self.check_action(face, close, 0)[1])
            # The maximal radius at a corner leaves only its antipode.
            action, fallback = self.check_action(face, -face, 2**100)
            self.assertTrue(fallback)
            np.testing.assert_array_equal(action, -face)
            action, fallback = self.check_action(center, face, 72)
            self.assertTrue(fallback)
            np.testing.assert_array_equal(np.abs(action), face)

    def test_interior_matches_first_normalized_gaussian(self):
        for d in DIMS:
            center = np.zeros(d, np.float32)
            aim = center.copy()
            aim[0] = .5
            for seed in range(10):
                g = np.random.default_rng(seed).standard_normal(d)
                actual, fallback = self.check_action(center, aim, seed)
                self.assertFalse(fallback)
                np.testing.assert_allclose(actual, .5*g/np.linalg.norm(g), atol=4e-8, rtol=0)

    def test_aim_is_used_only_for_radius(self):
        for d in DIMS:
            center = np.zeros(d, np.float32)
            # Interior and corner fallback both ignore the goal direction.
            for x in (.03, 1.):
                aim = np.full(d, x, np.float32)
                np.testing.assert_array_equal(sham.command(center, aim, 7), sham.command(center, -aim, 7))
            choices = {sham.command(center, aim, seed).tobytes() for seed in range(12)}
            self.assertGreater(len(choices), 1)

    def test_invalid_inputs(self):
        center = np.zeros(2, np.float32)
        for aim in (np.array([0., np.nan]), np.array([0., 1.1]), np.zeros(1), np.zeros((1, 2))):
            with self.assertRaises(ValueError):
                sham.command(center, aim, 1)
        for seed in (-1, 1.5, True):
            with self.assertRaises(ValueError):
                sham.command(center, center, seed)


if __name__ == '__main__':
    unittest.main()
