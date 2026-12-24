"""Sparse paired and visitation energies on the same trilinear cube-position basis."""

from itertools import product
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import splu


SPACING = 0.5
STRIDE = 5
LAG = 10
RIDGE = 1e-4
CHUNK_PAIRS = 16_384
CORNERS = np.array(list(product((0, 1), repeat=3)), dtype=np.int64)
KNOT = np.dtype([("x", np.int64), ("y", np.int64), ("z", np.int64)])
MODES = ("field", "isotropic")


def _coordinates(value, name):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must contain real coordinates")
    result = np.asarray(value, dtype=np.float64)
    if not np.isfinite(result).all() or (np.abs(result) > SPACING * 2**52).any():
        raise ValueError(f"{name} contains non-finite or out-of-range coordinates")
    return result


def _hats(points):
    scaled = points / SPACING
    floor = np.floor(scaled)
    offset = scaled - floor
    knots = floor.astype(np.int64)[:, None, :] + CORNERS
    weights = np.where(CORNERS, offset[:, None, :], 1.0 - offset[:, None, :]).prod(axis=2)
    return knots.view(KNOT).reshape(len(points), len(CORNERS)), weights, offset


def _lookup(knots, queries):
    positions = np.searchsorted(knots, queries)
    present = positions < len(knots)
    present[present] = knots[positions[present]] == queries[present]
    return positions, present


def _sparse_bytes(matrix):
    return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes


def _design(columns, values, size):
    matrix = coo_matrix(
        (values.ravel(), (np.repeat(np.arange(len(values)), len(CORNERS)), columns.ravel())),
        shape=(len(values), size),
    ).tocsr()
    matrix.eliminate_zeros()
    return matrix


def _batches(before, after):
    for start in range(0, len(before), CHUNK_PAIRS):
        yield before[start:start + CHUNK_PAIRS], after[start:start + CHUNK_PAIRS]


def _paired_gram(before, after, columns, weights, size):
    gram = csr_matrix((size, size))
    for source, target in _batches(before, after):
        left = _design(columns[source], weights[source], size)
        right = _design(columns[target], weights[target], size)
        differences = right - left
        gram += differences.T @ differences
    return gram


def _visit_gram(before, after, columns, offsets, size, scale):
    gram = csr_matrix((size, size))
    if scale == 0.0:
        return gram
    for source, target in _batches(before, after):
        visits = np.r_[source, target]
        knot_columns = columns[visits]
        fractions = offsets[visits, None, :]
        factors = np.where(CORNERS, fractions, 1.0 - fractions)
        for axis, other in enumerate(((1, 2), (0, 2), (0, 1))):
            derivative = (2 * CORNERS[:, axis] - 1) * factors[:, :, other[0]] * factors[:, :, other[1]] / SPACING
            design = _design(knot_columns, derivative, size)
            gram += design.T @ design
    return gram * scale


def _factor(gram):
    gram = gram.tocsc()
    gram.setdiag(gram.diagonal() + RIDGE)
    gram.eliminate_zeros()
    factor = splu(gram, permc_spec="COLAMD")
    visible_bytes = (_sparse_bytes(factor.L) + _sparse_bytes(factor.U)
                     + factor.perm_r.nbytes + factor.perm_c.nbytes)
    return factor, visible_bytes


class Energies:
    """Fit both operators once from cube XYZ in native observation units."""

    def __init__(self, xyz, terminals):
        start = perf_counter()
        xyz = _coordinates(xyz, "Training XYZ")
        terminals = np.asarray(terminals)
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz):
            raise ValueError("Training XYZ must have shape (N, 3) with at least one row")
        if terminals.shape != (len(xyz),) or not np.isin(terminals, (0, 1)).all():
            raise ValueError("Terminals must be a flat binary vector with one entry per training row")

        ends = np.flatnonzero(terminals)
        if not len(ends) or ends[-1] != len(xyz) - 1:
            ends = np.r_[ends, len(xyz) - 1]
        starts = np.r_[0, ends[:-1] + 1]
        source = np.concatenate([
            np.arange(lo, hi - LAG + 1, STRIDE, dtype=np.intp) for lo, hi in zip(starts, ends)
        ])

        self._knots = np.empty(0, dtype=KNOT)
        self._factors = dict.fromkeys(MODES)
        stats = dict(
            num_pairs=len(source), num_knots=0, isotropic_scale=0.0,
            field_fit_s=0.0, isotropic_fit_s=0.0, field_factor_bytes=0, isotropic_factor_bytes=0,
            fit_visible_bytes_estimate=int(xyz.nbytes + terminals.nbytes + source.nbytes),
        )
        if len(source):
            rows, pair_positions = np.unique(np.r_[source, source + LAG], return_inverse=True)
            before, after = pair_positions.reshape(2, -1)
            coordinates = xyz[rows]
            moves = coordinates[after] - coordinates[before]
            # Two visits per pair share one sample's mass, across three axes.
            scale = float(np.einsum("ij,ij->i", moves, moves).mean() / 6)
            keys, weights, offsets = _hats(coordinates)
            self._knots, feature_index = np.unique(keys, return_inverse=True)
            columns = feature_index.reshape(len(rows), len(CORNERS))
            size = len(self._knots)
            # Visible arrays only. Sparse library internals and allocator
            # overhead are tracked by the worker's process RSS separately.
            visible = sum(a.nbytes for a in (
                xyz, terminals, source, rows, pair_positions, coordinates, moves,
                keys, weights, offsets, columns, self._knots,
            ))
            del coordinates, moves, keys
            fitters = (
                ("field", _paired_gram, (weights, size)),
                ("isotropic", _visit_gram, (offsets, size, scale)),
            )
            for name, fit, parameters in fitters:
                then = perf_counter()
                gram = fit(before, after, columns, *parameters)
                self._factors[name], stats[f"{name}_factor_bytes"] = _factor(gram)
                stats[f"{name}_fit_s"] = perf_counter() - then
                visible += _sparse_bytes(gram) + stats[f"{name}_factor_bytes"]
                del gram
            # Include the largest per-chunk corner tensors and sparse designs.
            chunk_buffer = min(CHUNK_PAIRS, len(source)) * len(CORNERS) * 160
            stats.update(
                num_knots=size, isotropic_scale=scale,
                fit_visible_bytes_estimate=int(visible + chunk_buffer),
            )
        stats["factor_bytes"] = stats["field_factor_bytes"] + stats["isotropic_factor_bytes"]
        stats["fit_s"] = perf_counter() - start
        self.stats = stats

    def query(self, origin_xyz, goal_xyz, points_xyz):
        """Evaluate both fields with value zero at origin and one at goal."""
        origin = _coordinates(origin_xyz, "Origin")
        goal = _coordinates(goal_xyz, "Goal")
        points = _coordinates(points_xyz, "Query XYZ")
        if origin.shape != (3,) or goal.shape != (3,):
            raise ValueError("Origin and goal must each have shape (3,)")
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Query XYZ must have shape (N, 3)")

        keys, weights, _ = _hats(np.vstack((origin, goal, points)))
        boundary, inverse = np.unique(keys[:2], return_inverse=True)
        change = np.zeros(len(boundary), dtype=np.float64)
        source, final = inverse.reshape(2, -1)
        np.add.at(change, source, -weights[0])
        np.add.at(change, final, weights[1])
        nonzero = change != 0
        if not len(points) or not nonzero.any():
            return {name: np.zeros(len(points), dtype=np.float64) for name in MODES}
        boundary, change = boundary[nonzero], change[nonzero]
        scale = np.max(np.abs(change))
        change /= scale

        boundary_index, fitted = _lookup(self._knots, boundary)
        rhs = np.zeros(len(self._knots), dtype=np.float64)
        rhs[boundary_index[fitted]] = change[fitted]
        # Unseen knots have zero design columns and only their diagonal ridge.
        # Evaluating these coefficients preserves the basis beyond the archive.
        additional_knots = boundary[~fitted]
        additional = change[~fitted] / RIDGE
        ridge_term = change[~fitted] @ additional
        knot_index, present = _lookup(self._knots, keys)
        additional_index, outside = _lookup(additional_knots, keys)
        evaluated = np.zeros_like(weights)
        evaluated[outside] = additional[additional_index[outside]]
        at_origin = np.all(points == origin, axis=1)
        at_goal = np.all(points == goal, axis=1)
        result = {}
        for name, factor in self._factors.items():
            coefficients = factor.solve(rhs) if fitted.any() else rhs
            norm = scale * (change[fitted] @ coefficients[boundary_index[fitted]] + ridge_term)
            if norm <= 0 or not np.isfinite(norm):
                raise FloatingPointError("The field normalization is outside the representable range")
            evaluated[present] = coefficients[knot_index[present]]
            values = np.einsum("ij,ij->i", evaluated, weights)
            field = (values[2:] - values[0]) / norm
            field[at_origin] = 0.0
            field[at_goal] = 1.0
            if not np.isfinite(field).all():
                raise FloatingPointError("The evaluated field is outside the representable range")
            result[name] = field
        return result
