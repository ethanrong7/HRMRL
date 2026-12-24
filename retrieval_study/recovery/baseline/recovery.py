"""Parameter-free, offline replay-fragment recovery for state-based OGBench.

All distances and hyperparameters below are fixed before rollouts. Navigation
uses the pilot's 50-step stall window, 50-step temporary goal, and a further
50 steps of original-goal control. Manipulation uses a 100-step stall window
to allow for longer approach/repositioning phases; the intervention remains a
50-step logged fragment followed by a 50-step original-goal cooldown.

Observation indices follow ogbench/manipspace/envs/{cube_env,scene_env}.py.
The six UR5 joints and their velocities occupy [0:12]. Effector XYZ is [12:15]
(in 10x meters), opening [17] (3x fraction), contact [18], and cube XYZ [19:22]
(10x meters). Scene adds the second entry of each binary button one-hot at
29 and 33, drawer displacement at 36 (18x meters), and window displacement
at 38 (15x meters). Goal distance uses object variables, excluding arbitrary
arm posture in the environment's rendered goal observation. Distances are
in units of 4 cm for cube XYZ, drawer and window; one button toggle is one
unit. Start support and movement additionally include end-effector XYZ and
gripper opening, with exact button-state matching implicit in the support
cutoff (a toggle costs 2.5, exceeding the radius 2). The actor receives the
entire logged state endpoint for manipulation, never a fabricated goal.

Graph nodes are occupied bins of observed task variables, and directed edges
are observed within-episode five-step transitions. Shortest paths are a coarse
route proxy; merging states within a cell may discard dynamical constraints.
No map, simulator, validation set, success labels, or trainable parameters are
used. A missing replay-supported candidate leaves the original goal in use.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


HORIZON = 50
COOLDOWN = 50
CHECK_INTERVAL = 50
STRIDE = 5
MAX_CANDIDATES = 16
MAX_NEIGHBORS = 2048
CACHE_VERSION = '1'


@dataclass(frozen=True)
class Spec:
    obs_dim: int
    task_columns: tuple[int, ...]
    task_scales: tuple[float, ...]
    graph_bins: tuple[float, ...]
    window: int
    stall_motion: float
    stall_progress: float
    goal_margin: float
    radius: float
    escape_scale: float
    manipulation: bool = False
    scene: bool = False

    def task(self, observations):
        return observations[..., self.task_columns] / np.asarray(self.task_scales, np.float32)

    def local(self, observations):
        task = self.task(observations)
        if not self.manipulation:
            return task
        if self.scene:
            task[..., 3:5] *= 2.5
        effector = observations[..., 12:15] / np.float32(0.6)
        opening = observations[..., 17:18] / np.float32(1.0)
        return np.concatenate((task, effector, opening), axis=-1)

    def errors(self, task, goal):
        delta = np.abs(task - goal)
        if not self.scene:
            return np.linalg.norm(delta, axis=-1, keepdims=True)
        cube = np.linalg.norm(delta[..., :3], axis=-1, keepdims=True)
        return np.concatenate((cube, delta[..., 3:]), axis=-1)


def _spec(dataset):
    # Use the original XY contract and each native observation dimension.
    if dataset in {f'{body}maze-{size}-{kind}-v0'
                   for body in ('point', 'ant', 'humanoid') for size in ('large', 'giant')
                   for kind in ('navigate', 'stitch')} | {
                       'antmaze-teleport-navigate-v0', 'antmaze-teleport-stitch-v0',
                       'humanoidmaze-medium-navigate-v0'}:
        dim = {'pointmaze': 2, 'antmaze': 29, 'humanoidmaze': 69}[dataset.split('-')[0]]
        return Spec(dim, (0, 1), (1., 1.), (0.5, 0.5), 50, 1., .5, 3., .75, 3.)
    if dataset == 'cube-single-play-v0':
        return Spec(28, (19, 20, 21), (.4, .4, .4), (.75, .75, .75),
                    100, .75, .25, 1., 2., 1., manipulation=True)
    if dataset == 'scene-play-v0':
        return Spec(40, (19, 20, 21, 29, 33, 36, 38), (.4, .4, .4, 1., 1., .72, .60),
                    (.75, .75, .75, 1., 1., .75, .75),
                    100, .75, .25, 1., 2., 1., manipulation=True, scene=True)
    raise ValueError(f'Unsupported recovery dataset {dataset!r}')


def _validate_observations(observations, spec):
    if observations.ndim != 2 or observations.shape[1] != spec.obs_dim:
        raise ValueError(f'Expected state observations of shape (N, {spec.obs_dim}); got {observations.shape}')
    if not np.isfinite(observations).all():
        raise ValueError('Non-finite offline observations')
    if spec.scene:
        for i in (28, 32):
            one_hot = observations[:, i:i + 2]
            if not ((one_hot == 0) | (one_hot == 1)).all() or not (one_hot.sum(axis=1) == 1).all():
                raise ValueError('Expected two binary button one-hots in scene observations')


def _preprocess(path, spec):
    # Use compact raw states, including actual final observations. A terminal
    # row cannot start a fragment across the next episode's reset boundary.
    with np.load(path, allow_pickle=False) as raw:
        observations = raw['observations'].astype(np.float32, copy=False)
        terminals = raw['terminals'].reshape(-1)
    _validate_observations(observations, spec)
    if len(terminals) != len(observations) or not len(terminals) or not terminals[-1]:
        raise ValueError('Expected raw OGBench episodes, with a terminal final row')
    if not ((terminals == 0) | (terminals == 1)).all():
        raise ValueError('Terminal markers must be binary')
    ends = np.flatnonzero(terminals)
    starts = np.concatenate(([0], ends[:-1] + 1))
    lengths = (ends - starts) // STRIDE + 1
    rows = np.concatenate([np.arange(start, end + 1, STRIDE, dtype=np.int64)
                           for start, end in zip(starts, ends)])
    episodes = np.repeat(np.arange(len(ends), dtype=np.int32), lengths)
    # Sample every fifth observed state; the 50-step horizon is a multiple
    # of five, so every stored endpoint is also a graph sample.
    sampled = observations[rows]
    bins = np.asarray(spec.graph_bins, np.float32)
    cells = np.rint(spec.task(sampled) / bins).astype(np.int32)
    unique, inverse = np.unique(cells, axis=0, return_inverse=True)
    inverse = inverse.astype(np.int32, copy=False)
    connected = (episodes[1:] == episodes[:-1]) & (inverse[1:] != inverse[:-1])
    edge_from = inverse[:-1][connected]
    edge_to = inverse[1:][connected]
    graph = csr_matrix((np.ones(len(edge_from), np.float32), (edge_to, edge_from)),
                       shape=(len(unique), len(unique)))
    # Reverse graph for single-goal Dijkstra. Duplicate observed edges carry
    # the same lag cost, rather than counting visits as a larger route cost.
    graph.sum_duplicates()
    graph.data.fill(STRIDE)
    shift = HORIZON // STRIDE
    idx = np.flatnonzero(episodes[:-shift] == episodes[shift:])
    endpoint = idx + shift
    if spec.manipulation:
        targets = sampled[endpoint]
    else:
        targets = sampled[endpoint, :2]
    return dict(local=spec.local(sampled[idx]), end_local=spec.local(sampled[endpoint]),
                targets=targets, episodes=episodes[idx], rows=rows[idx],
                end_task=spec.task(sampled[endpoint]), end_node=inverse[endpoint],
                graph_centers=unique.astype(np.float32) * bins,
                graph_indices=graph.indices, graph_indptr=graph.indptr,
                graph_data=graph.data)


class ReplayIndex:
    def __init__(self, dataset, spec, arrays):
        self.dataset = dataset
        self.spec = spec
        self.local = arrays['local']
        self.end_local = arrays['end_local']
        self.targets = arrays['targets']
        self.episodes = arrays['episodes']
        self.rows = arrays['rows']
        self.end_task = arrays['end_task']
        self.end_node = arrays['end_node']
        self.graph_centers = arrays['graph_centers']
        n_nodes = len(self.graph_centers)
        self.graph = csr_matrix((arrays['graph_data'], arrays['graph_indices'], arrays['graph_indptr']),
                                shape=(n_nodes, n_nodes))
        self.tree = cKDTree(self.local)
        self.graph_tree = cKDTree(self.graph_centers)
        self.distance_cache = OrderedDict()

    def candidates(self, current_local):
        """Nearest supported starts, one per episode (ties by raw row)."""
        n_rows = len(self.rows)
        candidates = np.empty(0, dtype=np.int64)
        if not n_rows:
            return candidates, np.empty(0, dtype=np.float64)
        cap = min(MAX_NEIGHBORS, n_rows)
        k = min(64, cap)
        while True:
            gaps, idx = self.tree.query(current_local, k=k, distance_upper_bound=self.spec.radius, workers=1)
            gaps, idx = np.atleast_1d(gaps), np.atleast_1d(idx)
            mask = np.isfinite(gaps) & (idx < n_rows)
            idx, gaps = idx[mask], gaps[mask]
            order = np.lexsort((self.rows[idx], gaps))
            idx, gaps = idx[order], gaps[order]
            # Exclude stationary/no-op endpoints (less than 1% of a typical
            # escape). Selection otherwise depends only on local start gap.
            moving = np.linalg.norm(self.end_local[idx] - current_local, axis=1) > .01 * self.spec.escape_scale
            idx, gaps = idx[moving], gaps[moving]
            _, first = np.unique(self.episodes[idx], return_index=True)
            keep = np.sort(first)[:MAX_CANDIDATES]
            candidates, candidate_gaps = idx[keep], gaps[keep]
            if len(candidates) == MAX_CANDIDATES or k == cap or not mask.all():
                return candidates, candidate_gaps
            k = min(2 * k, cap)

    def _routes(self, goal_task):
        gap, goal_node = self.graph_tree.query(goal_task, workers=1)
        if not np.isfinite(gap) or gap > np.linalg.norm(self.spec.graph_bins):
            return None
        goal_node = int(goal_node)
        if goal_node in self.distance_cache:
            self.distance_cache.move_to_end(goal_node)
        else:
            distances = dijkstra(self.graph, directed=True, indices=goal_node)
            self.distance_cache[goal_node] = distances
            if len(self.distance_cache) > 32:
                self.distance_cache.popitem(last=False)
        return self.distance_cache[goal_node]

    def ranked_scores(self, current_local, current_task, goal_task, idx, gaps):
        """Equal-scale reachability, escape and task-progress terms.

        Route progress is clipped to +/-1 after dividing observed graph cost
        by the fragment horizon. For unsupported or disconnected routes the
        graph contributes zero when neither state is connected, +/-1 when the
        endpoint enters/leaves a connected component. Euclidean task progress
        is always measured on the real goal variables. Scene endpoints are
        additionally penalized for undoing any already-within-margin object.
        """
        spec = self.spec
        escape = np.linalg.norm(self.end_local[idx] - current_local, axis=1)
        reach_score = -gaps / spec.radius
        escape_score = np.clip(escape / spec.escape_scale, 0, 1)
        current_error = spec.errors(current_task, goal_task)
        end_error = spec.errors(self.end_task[idx], goal_task)
        progress = (np.linalg.norm(current_error) - np.linalg.norm(end_error, axis=1)) / spec.escape_scale
        goal_score = np.clip(progress, -1, 1)
        route_score = np.zeros(len(idx), dtype=np.float64)
        distances = self._routes(goal_task)
        if distances is not None:
            _, current_node = self.graph_tree.query(current_task, workers=1)
            before, after = distances[current_node], distances[self.end_node[idx]]
            finite = np.isfinite(after)
            if np.isfinite(before):
                route_score[~finite] = -1
                route_score[finite] = np.clip((before - after[finite]) / HORIZON, -1, 1)
            else:
                route_score[finite] = 1
        regression = np.zeros(len(idx), dtype=np.float64)
        if spec.scene:
            # Button error is exactly 0/1 (solved only at zero), while
            # continuous object error is measured in per-object tolerances.
            margins = np.array([1., .5, .5, 1., 1.])
            solved = current_error < margins
            regressed = (end_error >= margins) & solved
            regression = regressed.sum(axis=1)
        return reach_score + escape_score + goal_score + route_score - regression


def build(dataset, data_path, cache_dir):
    """Build/reuse an index keyed by raw training file identity and algorithm version."""
    spec = _spec(dataset)
    path = Path(data_path).expanduser().resolve()
    if path.is_dir():
        path = path / f'{dataset}.npz'
    if path.name.endswith('-val.npz'):
        raise ValueError('Recovery index must use the training split')
    identity = path.stat()
    descriptor = (CACHE_VERSION, dataset, str(path), identity.st_size, identity.st_mtime_ns)
    key = hashlib.sha256(repr(descriptor).encode()).hexdigest()[:20]
    if cache_dir is None:
        arrays = _preprocess(path, spec)
    else:
        cache = Path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        destination = cache / f'{dataset}-{key}.npz'
        if destination.exists():
            with np.load(destination, allow_pickle=False) as saved:
                arrays = dict(saved)
        else:
            arrays = _preprocess(path, spec)
            with tempfile.NamedTemporaryFile(dir=cache, suffix='.npz', delete=False) as out:
                temp_path = Path(out.name)
                try:
                    np.savez(out, **arrays)
                    out.flush()
                    os.fsync(out.fileno())
                    os.replace(temp_path, destination)
                finally:
                    temp_path.unlink(missing_ok=True)
    return ReplayIndex(dataset, spec, arrays)


class Controller:
    def __init__(self, index, mode, seeds):
        if mode not in ('ranked', 'random'):
            raise ValueError(f'Invalid controller mode {mode!r}')
        self.index = index
        self.mode = mode
        self.rngs = [np.random.default_rng(int(seed)) for seed in seeds]
        n = len(self.rngs)
        self.events = [[] for _ in range(n)]
        self.targets = None
        self.until = np.zeros(n, dtype=np.int64)
        self.next_allowed = np.zeros(n, dtype=np.int64)
        self.history = deque(maxlen=index.spec.window // CHECK_INTERVAL + 1)

    def goals(self, t, obs, final_goals, active):
        """Return actor-only goals at rollout step t; call once for t=0,1,..."""
        observations = np.asarray(obs)
        originals = np.asarray(final_goals)
        active = np.asarray(active, dtype=bool)
        expected = (len(self.events), self.index.spec.obs_dim)
        if observations.shape != expected or originals.shape != expected or active.shape != expected[:1]:
            raise ValueError(f'Expected observation and goal batches of shape {expected}')
        if self.targets is None:
            self.targets = originals.copy()
        spec = self.index.spec
        if t % CHECK_INTERVAL == 0:
            local = spec.local(observations)
            task = spec.task(observations)
            goals = spec.task(originals)
            self.history.append((local, task))
            if len(self.history) == self.history.maxlen:
                old_local, old_task = self.history[0]
                motion = np.linalg.norm(local - old_local, axis=1)
                errors = spec.errors(task, goals)
                old_errors = spec.errors(old_task, goals)
                progress = np.linalg.norm(old_errors, axis=1) - np.linalg.norm(errors, axis=1)
                if spec.scene:
                    remaining = np.any(errors > np.array([1., .5, .5, 1., 1.]), axis=1)
                else:
                    remaining = np.max(errors, axis=1) > spec.goal_margin
                trigger = active & (t >= self.next_allowed) & remaining
                trigger &= (motion < spec.stall_motion) & (progress < spec.stall_progress)
                for row in np.flatnonzero(trigger):
                    idx, gaps = self.index.candidates(local[row])
                    if not len(idx):
                        continue
                    scores = self.index.ranked_scores(local[row], task[row], goals[row], idx, gaps)
                    selected = int(np.argmax(scores)) if self.mode == 'ranked' else int(self.rngs[row].integers(len(idx)))
                    i = idx[selected]
                    self.targets[row] = originals[row]
                    if spec.manipulation:
                        self.targets[row] = self.index.targets[i]
                    else:
                        self.targets[row, :2] = self.index.targets[i]
                    self.until[row] = t + HORIZON
                    self.next_allowed[row] = t + HORIZON + COOLDOWN
                    self.events[row].append(dict(
                        t=int(t), duration=HORIZON, target=self.targets[row].tolist(),
                        train_row=int(self.index.rows[i]), endpoint_row=int(self.index.rows[i] + HORIZON),
                        train_episode=int(self.index.episodes[i]), start_gap=float(gaps[selected]),
                        stall_motion=float(motion[row]), stall_progress=float(progress[row]),
                        goal_distance=float(np.linalg.norm(errors[row])), score=float(scores[selected]),
                        candidate_rows=self.index.rows[idx].tolist(), candidate_episodes=self.index.episodes[idx].tolist(),
                        candidate_scores=scores.tolist(), candidate_gaps=gaps.tolist(),
                    ))
        use_recovery = active & (t < self.until)
        return np.where(use_recovery[:, None], self.targets, originals)
