"""Distance to an observed PointMaze goal region on the existing replay graph."""

from collections import OrderedDict

import numpy as np
from scipy.sparse.csgraph import dijkstra


CACHE_SIZE = 32


def _terminal_nodes(index, goal, radius):
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("The terminal radius must be finite and nonnegative")
    goal = np.asarray(goal)
    if goal.shape != (2,) or not np.isfinite(goal).all():
        raise ValueError("Expected a finite XY goal")
    return tuple(sorted(index.graph_tree.query_ball_point(goal, radius)))


def _solve(index, terminals):
    # ReplayIndex.graph already reverses the observed directed edges and
    # retains their stride costs. Starting from every admissible terminal
    # on that graph gives the minimum forward replay cost to the region.
    if not terminals:
        return None
    return dijkstra(index.graph, directed=True, indices=np.asarray(terminals, dtype=np.int64),
                    min_only=True)


def region_routes(index, goal, radius=1.0):
    """Return directed cost to the closest reachable terminal, or None if empty."""
    return _solve(index, _terminal_nodes(index, goal, radius))


def install_region(index, radius=1.0, fallback=False):
    """Replace only this index's route lookup, with a bounded terminal-set cache.

    With fallback=True, keep the original route array whenever it exists.
    The regional lookup is used only when the original returns None.
    Return the original lookup so the caller can restore it.
    """
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("The terminal radius must be finite and nonnegative")
    original = getattr(index._routes, "_region_original", index._routes)
    cache = OrderedDict()

    def routes(goal):
        if fallback:
            distances = original(goal)
            if distances is not None:
                return distances
        terminals = _terminal_nodes(index, goal, radius)
        if not terminals:
            return None
        if terminals in cache:
            cache.move_to_end(terminals)
        else:
            cache[terminals] = _solve(index, terminals)
            if len(cache) > CACHE_SIZE:
                cache.popitem(last=False)
        return cache[terminals]

    routes._region_original = original
    index._routes = routes
    return original
