"""Opt-in PointMaze recovery: regional V2 with at most one advancing continuation.

The frozen actor and simulator are owned by the caller. This module only
chooses command goals through the existing Retry controller interface.
"""

from collections import OrderedDict
from copy import copy
from dataclasses import replace
from pathlib import Path

import numpy as np

import recovery
from retry import Retry
from region import install_region


DATASETS = frozenset(f"pointmaze-{size}-{kind}-v0" for size in ("large", "giant")
                     for kind in ("navigate", "stitch"))
MARGIN = 1.
GAIN = 5.


def _route_distances(index, points, routes):
    """Four-neighbor route interpolation, exactly as used in R6b."""
    xy = np.asarray(points, dtype=np.float64)
    if routes is None:
        return np.full(xy.shape[:-1], np.nan)
    bins = np.asarray(index.spec.graph_bins)
    gaps, nodes = index.graph_tree.query(
        xy, k=4, distance_upper_bound=float(np.linalg.norm(bins)), workers=1)
    weights = np.exp(-.5 * (gaps / np.mean(bins)) ** 2).astype(np.float32)
    values = np.r_[routes, np.inf][nodes]
    connected = np.isfinite(values)
    nearest_supported = connected[..., 0]
    values[~connected] = 0
    weighted = weights * connected
    denominator = weighted.sum(axis=-1, dtype=np.float64)
    # Reference the nearest center to preserve exact zero increments on
    # constant route-distance surfaces, including near the eligibility cutoff.
    origin = values[..., 0].copy()
    values -= origin[..., None]
    numerator = np.einsum("...i,...i->...", values, weighted)
    result = np.divide(numerator, denominator, out=np.zeros_like(origin), where=denominator > 0)
    result += origin
    result[~nearest_supported | (denominator <= 0)] = np.nan
    return result


class PointRecovery(Retry):
    """The deployed R6b margin arm without experimental diagnostic work."""

    def __init__(self, index, seeds):
        dataset = getattr(index, "dataset", None)
        if (dataset not in DATASETS or not isinstance(index, recovery.ReplayIndex)
                or index.spec != recovery._spec(dataset) or hasattr(index._routes, "_region_original")):
            raise ValueError("Expected an unmodified native PointMaze Large/Giant replay index")
        if not recovery.CHECK_INTERVAL == recovery.HORIZON == recovery.COOLDOWN == 50:
            raise ValueError("PointMaze recovery requires the verified 50-action V2 contract")
        private = copy(index)
        private.distance_cache = OrderedDict()
        private.spec = replace(index.spec, goal_margin=MARGIN)
        install_region(private, radius=MARGIN)
        super().__init__(private, seeds)

    def _extend(self, t, i, obs, final, out, native):
        xy, goal = obs[i, :2], final[i, :2]
        if np.linalg.norm(xy-goal) <= self.index.spec.goal_margin:
            return
        routes = self.index._routes(goal)
        current = _route_distances(self.index, xy[None], routes)[0]
        if not np.isfinite(current):
            return
        ids, gaps = self.index.candidates(xy)
        if not len(ids):
            return
        scores = self.index.ranked_scores(xy, xy, goal, ids, gaps)
        gains = current-_route_distances(self.index, self.index.targets[ids], routes)
        finite = np.isfinite(gains)
        if not finite.any():
            return
        highest = np.max(gains[finite])
        if highest < GAIN:
            return
        j = int(np.argmax(np.where(finite & (gains == highest), scores, -np.inf)))
        k = ids[j]

        origin = self.interventions[i][-1][0]
        self.targets[i] = final[i]
        self.targets[i, :2] = self.index.targets[k]
        out[i] = self.targets[i]
        self.until[i] = t+recovery.HORIZON
        self.next_allowed[i] = self.until[i]+recovery.COOLDOWN
        self.interventions[i].append((np.array(xy,dtype=np.float64),
                                      np.array(self.targets[i,:2],dtype=np.float64)))
        row = int(self.index.rows[k])
        self.events[i].append(dict(
            t=t, duration=recovery.HORIZON, extension=True, native_t=native["t"],
            previous_t=native["t"], extension_number=1,
            target=self.targets[i].tolist(), train_row=row, endpoint_row=row+recovery.HORIZON,
            train_episode=int(self.index.episodes[k]), start_gap=float(gaps[j]), score=float(scores[j]),
            stall_motion=float(np.linalg.norm(xy-origin)),
            stall_progress=float(np.linalg.norm(origin-goal)-np.linalg.norm(xy-goal)),
            goal_distance=float(np.linalg.norm(xy-goal)), candidate_graph_gain=float(highest),
            candidate_rows=self.index.rows[ids].tolist(), candidate_episodes=self.index.episodes[ids].tolist(),
            candidate_scores=scores.tolist(), candidate_gaps=gaps.tolist()))

    def goals(self, t, obs, final_goals, active):
        out = super().goals(t,obs,final_goals,active)
        if t % recovery.CHECK_INTERVAL:
            return out
        for i in np.flatnonzero(active):
            if not self.events[i]:
                continue
            last = self.events[i][-1]
            if last["t"] == t:
                last["extension"] = False
            elif not last.get("extension",False) and t-last["t"] == recovery.HORIZON:
                assert self.until[i] == t and self.next_allowed[i] == t+recovery.COOLDOWN
                self._extend(t,i,obs,final_goals,out,last)
        return out


def create(index, seeds, *, dataset=None):
    """Create an independent controller for a prevalidated training replay index."""
    if dataset is not None and index.dataset != dataset:
        raise ValueError("Replay dataset does not match the caller's frozen policy case")
    return PointRecovery(index,seeds)


def build(dataset, data_path, cache_dir, seeds):
    """Build/reuse the standard training replay cache and create the controller."""
    if dataset not in DATASETS:
        raise ValueError("Unsupported PointMaze recovery dataset")
    path = Path(data_path).expanduser()
    if not path.is_dir() and path.name != dataset+".npz":
        raise ValueError("Expected the named native PointMaze training archive")
    return create(recovery.build(dataset,path,cache_dir),seeds,dataset=dataset)
