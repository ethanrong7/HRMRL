"""The native stall opportunity, isolated from New Recovery's route ranking."""

from copy import deepcopy
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree


WINDOW = 50
COOLDOWN = 50
STRIDE = 5
MAX_CANDIDATES = 16
MAX_NEIGHBORS = 2048


class LocalSupport:
    """Use the original route-free candidate-existence check with no graph objects."""

    def __init__(self, observations, terminals):
        columns = observations.shape[1]
        if columns not in (2, 29, 69):
            raise ValueError('Expected PointMaze, AntMaze or HumanoidMaze observations')
        self.spec = SimpleNamespace(goal_margin=1.0 if columns == 2 else 0.5,
                                    stall_motion=1., stall_progress=.5, radius=.75, escape_scale=3.)
        xy = observations[:, :2].astype(np.float32, copy=True)
        terminals = np.asarray(terminals).reshape(-1)
        assert len(xy) == len(terminals) and len(xy) and terminals[-1]
        assert np.isin(terminals, [0, 1]).all() and np.isfinite(xy).all()
        ends = np.flatnonzero(terminals)
        starts = np.r_[0, ends[:-1] + 1]
        rows_by_episode = [np.arange(lo, hi - WINDOW + 1, STRIDE, dtype=np.int64)
                           for lo, hi in zip(starts, ends, strict=True)]
        self.rows = np.concatenate(rows_by_episode)
        self.episodes = np.repeat(np.arange(len(ends), dtype=np.int32),
                                  [len(rows) for rows in rows_by_episode])
        self.end_local = xy[self.rows + WINDOW]
        self.tree = cKDTree(xy[self.rows])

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

    def has_candidate(self, xy):
        return bool(len(self.candidates(xy)[0]))


class ScheduledPolicy:
    """Reuse the first opportunity and run one or two fixed-duration proposals."""

    def __init__(self, support, selector, roster, variant, mode, repeat_windows):
        self.support = support
        self.selector = selector
        self.roster = roster
        self.variant = variant
        self.limit = 1 if mode == 'first' else repeat_windows
        self.first_only = mode == 'first'
        self.histories = [[] for _ in roster]
        self.previous_xy = None
        self.proposal_s = 0.
        self.next_allowed = np.zeros(len(roster), dtype=int)

    def commands(self, t, states, goals, active):
        xy = states[:, :2]
        goal_xy = goals[:, :2]
        if t % WINDOW == 0:
            if self.previous_xy is not None:
                self._check(t, xy, goal_xy, states, goals, active)
            self.previous_xy = xy.copy()
        commands = goals.copy()
        exposed = np.zeros(len(active), dtype=bool)
        selected = exposed.copy()
        for i in np.flatnonzero(active):
            history = self.histories[i]
            if history and t < history[-1]['t'] + WINDOW:
                last = history[-1]
                last['exposed_steps'] += 1
                exposed[i] = True
                if last['target_xy'] is not None:
                    commands[i, :2] = last['target_xy']
                    selected[i] = True
        return commands, exposed, selected

    def _check(self, t, xy, goal_xy, states, goals, active):
        # Recovery.Spec.task divides by float32 unit scale, preserving live input precision.
        motion = np.linalg.norm(xy - self.previous_xy, axis=1)
        distance = np.linalg.norm(xy - goal_xy, axis=1)
        progress = np.linalg.norm(self.previous_xy - goal_xy, axis=1) - distance
        spec = self.support.spec
        for i in np.flatnonzero(active & (distance > spec.goal_margin)):
            history = self.histories[i]
            if history and self.first_only:
                continue
            followup = bool(history and history[-1]['stage'] == 1 and self.limit == 2
                            and t == history[-1]['t'] + WINDOW)
            if followup:
                self._propose(i, t, 2, states, goals, motion, progress)
            elif (t >= self.next_allowed[i] and motion[i] < spec.stall_motion
                  and progress[i] < spec.stall_progress and self.support.has_candidate(xy[i])):
                self._propose(i, t, 1, states, goals, motion, progress)

    def _propose(self, i, t, stage, states, goals, motion, progress):
        history = self.histories[i]
        begin = perf_counter()
        target, diagnostics = self.selector.propose(
            states[i].copy(), goals[i].copy(), episode={'controller_seed': self.roster[i]['controller_seed']},
            variant=self.variant, t=t, history=deepcopy(history))
        self.proposal_s += perf_counter() - begin
        if target is not None:
            target = np.asarray(target)
            if target.shape != (2,) or not np.isfinite(target).all():
                raise ValueError('A selector must return a finite XY target or None')
            target = target.tolist()
        if not isinstance(diagnostics, dict):
            raise ValueError('A selector must return diagnostic metadata in a dict')
        self.next_allowed[i] = t + WINDOW + COOLDOWN
        history.append(dict(t=t, stage=stage, target_xy=target,
                            origin_xy=states[i, :2].tolist(), previous_xy=self.previous_xy[i].tolist(),
                            previous_motion=float(motion[i]), goal_progress=float(progress[i]),
                            exposed_steps=0, diagnostics=diagnostics))

    def events(self, row):
        return self.histories[row]
