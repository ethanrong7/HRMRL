"""Fixed-radius direction control for the normalized actuator box."""

import numpy as np


ATTEMPTS = 64


def _corner_ray(center, radius, rng):
    """Biased fallback using a corner far enough to intersect the shell.

    Start with an independent random sign per coordinate. If the corner is
    too near, flip signs toward the farther endpoint in random order. Every
    flip weakly increases distance. The farthest corner is at least as far as
    the feasible aim. The line segment stays in the convex actuator box.
    """
    corner = rng.integers(0, 2, size=center.size) * 2.0 - 1.0
    delta = corner - center
    length = np.linalg.norm(delta)
    if length < radius:
        for i in rng.permutation(center.size):
            if corner[i] * center[i] > 0:
                corner[i] *= -1
                delta[i] = corner[i] - center[i]
                length = np.linalg.norm(delta)
                if length >= radius:
                    break
    return center + (min(1.0, radius / length) * delta)


def command_with_fallback(native, aim, seed):
    """Return (float32 action, used_corner_ray). No state is shared across calls.

    Only the distance to aim enters the sampler. The first feasible normalized
    Gaussian direction is uniform on the feasible part of the sphere. At
    exactly saturated actuators, folding signs inward conditions on a necessary
    orthant without changing that law. After ATTEMPTS misses the corner ray
    is feasible but no longer uniform. A zero-radius request has one answer.
    """
    center = np.asarray(native, dtype=np.float64)
    target = np.asarray(aim, dtype=np.float64)
    if center.ndim != 1 or not center.size or target.shape != center.shape:
        raise ValueError('Expected matching nonempty action vectors')
    if not ((np.abs(center) <= 1).all() and (np.abs(target) <= 1).all()):
        raise ValueError('Both actions must be finite and inside [-1, 1]')
    if type(seed) is not int or seed < 0:
        raise ValueError('Expected a nonnegative integer seed')
    radius = np.linalg.norm(target - center)
    if radius == 0:
        return center.astype(np.float32), False
    rng = np.random.default_rng(seed)
    draws = rng.standard_normal((ATTEMPTS, center.size))
    faces = np.abs(center) == 1
    draws[:, faces] = -center[faces] * np.abs(draws[:, faces])
    lengths = np.linalg.norm(draws, axis=1)
    draws *= (radius / np.where(lengths > 0, lengths, 1.0))[:, None]
    draws += center
    valid = (lengths > 0) & (np.abs(draws) <= 1).all(axis=1)
    if valid.any():
        return draws[valid.argmax()].astype(np.float32), False
    return _corner_ray(center, radius, rng).astype(np.float32), True


def command(native, aim, seed):
    """Return a seeded feasible float32 alternative at the requested radius."""
    return command_with_fallback(native, aim, seed)[0]
