"""Rank other demonstrations using already standardized, complete past transitions."""

import numpy as np


def _flat(block):
    return block.reshape(block.shape[:-2] + (block.shape[-2] * block.shape[-1],))


def _unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, length, out=np.zeros_like(v), where=length != 0)


def features(a, x):
    """Encode (..., 11, A) actions and (..., 12, D) consecutive observations.

    Action i connects x[i] to x[i+1]. The ten pairs use i = 1,...,10.
    x[11] is observed before the candidate action, which is excluded.
    """
    a = np.asarray(a, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if (a.ndim < 2 or x.ndim < 2 or a.shape[:-2] != x.shape[:-2]
            or a.shape[-2] != 11 or x.shape[-2] != 12 or not a.shape[-1] or not x.shape[-1]):
        raise ValueError('Expected matching (...,11,A) actions and (...,12,D) states')
    if not (np.isfinite(a).all() and np.isfinite(x).all()):
        raise ValueError('Nonfinite action or observation')

    da = np.diff(a, axis=-2)
    dx = np.diff(x[..., 1:, :], axis=-2)
    da -= da.mean(axis=-2, keepdims=True)
    dx -= dx.mean(axis=-2, keepdims=True)

    def association(response):
        # The constant covariance divisor cancels in the Frobenius normalization.
        return _unit(_flat(np.einsum('...ta,...td->...ad', da, response)))

    raw = np.concatenate((_unit(_flat(da)), _unit(_flat(dx))), axis=-1)
    return {'paired': association(dx),
            'shift': association(np.roll(dx, 5, axis=-2)),
            'raw': _unit(raw)}


def scores(first, passive, donors):
    """Compare two unbatched histories to m donors. Shift only the first history."""
    paired, raw = donors['paired'], donors['raw']
    if paired.ndim != 2 or raw.ndim != 2 or len(paired) != len(raw):
        raise ValueError('Expected donor feature matrices with one common batch axis')

    def similarity(bank, query):
        if query.shape != bank.shape[1:]:
            raise ValueError('Expected one unbatched history matching the donor dimensions')
        return np.einsum('ij,j->i', bank, query)

    return {'paired': similarity(paired, first['paired']),
            'shift': similarity(paired, first['shift']),
            'passive': similarity(paired, passive['paired']),
            'raw': similarity(raw, first['raw'])}
