"""Sparse trajectory-difference potential with continuous bilinear features."""

from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


SPACING = 0.75
STRIDE = 5
LAG = 10
RIDGE = 1e-4
CORNERS = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.int64)
KNOT = np.dtype([("x", np.int64), ("y", np.int64)])


def _coordinates(points, name):
    if np.iscomplexobj(points):
        raise ValueError(f"{name} must contain real coordinates")
    coordinates = np.asarray(points, dtype=np.float64)
    if not np.isfinite(coordinates).all() or (np.abs(coordinates) > SPACING * 2**52).any():
        raise ValueError(f"{name} contains non-finite or out-of-range coordinates")
    return coordinates


def _hats(xy):
    scaled = xy / SPACING
    floor = np.floor(scaled)
    offset = scaled - floor
    knots = floor.astype(np.int64)[:, None, :] + CORNERS
    weights = np.where(CORNERS, offset[:, None, :], 1.0 - offset[:, None, :]).prod(axis=2)
    return knots.view(KNOT).reshape(len(xy), len(CORNERS)), weights


def _lookup(knots, queries):
    positions = np.searchsorted(knots, queries)
    present = positions < len(knots)
    present[present] = knots[positions[present]] == queries[present]
    return positions, present


def _array_bytes(matrix):
    return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes


class Potential:
    """Fit once on the offline archive, then solve for each origin and goal."""

    def __init__(self, xy, terminals):
        started = perf_counter()
        xy = _coordinates(xy, "Training XY")
        end_flags = np.asarray(terminals)
        if xy.ndim != 2 or xy.shape[1] != 2 or not len(xy):
            raise ValueError("Training XY must have shape (N, 2) with at least one row")
        if end_flags.shape != (len(xy),) or not np.isin(end_flags, (0, 1)).all():
            raise ValueError("Terminals must be a flat binary vector with one entry per training row")

        ends = np.flatnonzero(end_flags)
        if not len(ends) or ends[-1] != len(xy) - 1:
            ends = np.r_[ends, len(xy) - 1]
        starts = np.r_[0, ends[:-1] + 1]
        source = np.concatenate([
            np.arange(start, end - LAG + 1, STRIDE, dtype=np.intp)
            for start, end in zip(starts, ends)
        ])
        self.num_pairs = len(source)
        self._factor = None
        self._knots = np.empty(0, dtype=KNOT)
        self.factor_bytes = 0
        if self.num_pairs:
            rows, pair_positions = np.unique(np.r_[source, source + LAG], return_inverse=True)
            before, after = pair_positions.reshape(2, -1)
            keys, weights = _hats(xy[rows])
            self._knots, feature_index = np.unique(keys, return_inverse=True)
            features = coo_matrix(
                (weights.ravel(), (np.repeat(np.arange(len(rows)), len(CORNERS)), feature_index.ravel())),
                shape=(len(rows), len(self._knots)),
            ).tocsr()
            features.eliminate_zeros()
            differences = features[after] - features[before]
            gram = (differences.T @ differences).tocsc()
            gram.setdiag(gram.diagonal() + RIDGE)
            gram.eliminate_zeros()
            self._factor = splu(gram, permc_spec="COLAMD")
            self.factor_bytes = (
                _array_bytes(self._factor.L) + _array_bytes(self._factor.U)
                + self._factor.perm_r.nbytes + self._factor.perm_c.nbytes
            )
        self.num_knots = len(self._knots)
        self.fit_s = perf_counter() - started

    def query(self, origin_xy, goal_xy, points_xy):
        """Evaluate the field with value zero at origin and one at goal."""
        origin = _coordinates(origin_xy, "Origin")
        goal = _coordinates(goal_xy, "Goal")
        points = _coordinates(points_xy, "Query XY")
        if origin.shape != (2,) or goal.shape != (2,):
            raise ValueError("Origin and goal must each have shape (2,)")
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("Query XY must have shape (N, 2)")

        keys, weights = _hats(np.vstack((origin, goal, points)))
        boundary, inverse = np.unique(keys[:2], return_inverse=True)
        change = np.zeros(len(boundary), dtype=np.float64)
        np.add.at(change, inverse.reshape(2, -1)[0], -weights[0])
        np.add.at(change, inverse.reshape(2, -1)[1], weights[1])
        relevant = change != 0
        if not relevant.any():
            return np.zeros(len(points), dtype=np.float64)
        boundary = boundary[relevant]
        change = change[relevant]
        # Scaling the right-hand side leaves the normalized field unchanged.
        scale = np.max(np.abs(change))
        change /= scale

        boundary_index, fitted = _lookup(self._knots, boundary)
        coefficients = np.zeros(len(self._knots), dtype=np.float64)
        if fitted.any():
            coefficients[boundary_index[fitted]] = change[fitted]
            coefficients = self._factor.solve(coefficients)

        # Any knot absent from D has a diagonal ridge term only. Include its
        # exact coefficient at the boundary instead of truncating its hat.
        additional_knots = boundary[~fitted]
        additional = change[~fitted] / RIDGE
        norm = scale * (change[fitted] @ coefficients[boundary_index[fitted]] + change[~fitted] @ additional)
        if norm <= 0 or not np.isfinite(norm):
            raise FloatingPointError("The field normalization is outside the representable range")

        knot_index, present = _lookup(self._knots, keys)
        evaluations = np.zeros_like(weights)
        evaluations[present] = coefficients[knot_index[present]]
        knot_index, present = _lookup(additional_knots, keys)
        evaluations[present] = additional[knot_index[present]]
        values = np.einsum("ij,ij->i", evaluations, weights)
        field = (values[2:] - values[0]) / norm
        field[np.all(points == origin, axis=1)] = 0.0
        field[np.all(points == goal, axis=1)] = 1.0
        if not np.isfinite(field).all():
            raise FloatingPointError("The evaluated field is outside the representable range")
        return field
