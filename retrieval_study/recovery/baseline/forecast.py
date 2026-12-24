"""Route interpolation routines used by the margin controller."""
import numpy as np

NEIGHBORS = 4


def _lookup(index, xy):
    """Exactly the graph interpolation support and weights of proceed/score.py."""
    bins = np.asarray(index.spec.graph_bins)
    gaps, nodes = index.graph_tree.query(
        xy, k=NEIGHBORS, distance_upper_bound=float(np.linalg.norm(bins)), workers=1)
    weights = np.exp(-.5 * (gaps / np.mean(bins)) ** 2).astype(np.float32)
    return nodes, weights


def _distances(nodes, weights, routes):
    values = np.r_[routes, np.inf][nodes]
    connected = np.isfinite(values)
    nearest_supported = connected[..., 0]
    values[~connected] = 0
    weighted = weights * connected
    denominator = weighted.sum(axis=-1, dtype=np.float64)
    # Referencing the nearest center avoids differences due to rounding on
    # constant surfaces. The nearest center must itself reach the goal.
    origin = values[..., 0].copy()
    values -= origin[..., None]
    numerator = np.einsum("...i,...i->...", values, weighted)
    result = np.divide(numerator, denominator, out=np.zeros_like(origin),
                       where=denominator > 0)
    result += origin
    result[~nearest_supported | (denominator <= 0)] = np.nan
    return result, denominator
