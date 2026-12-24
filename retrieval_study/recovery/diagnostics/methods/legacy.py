"""Shared goal and effect controller. No access to evaluator state, episode outcome or task ID."""
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from .effectbank import EffectBank
from .representation import represent, write_position
from .potential import Potential
from .fields3d import Energies


WINDOW = 50
K = 16
MIN_EFFECT = .2


def mixing(mode, weight):
    if mode == 'effect':
        return weight
    if mode == 'scalar':
        return np.full_like(weight, weight.mean())
    if mode == 'rotate':
        return np.roll(weight, 1)
    if mode == 'direct':
        return np.ones_like(weight)
    if mode == 'goal':
        return np.zeros_like(weight)
    raise ValueError(mode)


class Controller:
    def __init__(self, obs_train, act_train, terminals, seed):
        start = perf_counter()
        coords, context = represent(obs_train)
        self.z, self.c = coords, context
        self.bank = EffectBank(coords, context, act_train, terminals, seed)
        self.effect = np.asarray(self.bank.mix, dtype=np.float64)
        assert self.effect.shape == (act_train.shape[1],) and np.isfinite(self.effect).all()
        self.field = (Potential if coords.shape[-1] == 2 else Energies)(coords, terminals)
        ends = np.flatnonzero(terminals)
        rows = np.arange(len(coords)-WINDOW, dtype=np.int32)
        ep = np.searchsorted(ends, rows)
        mask = (rows + WINDOW <= ends[ep]) & (
            np.linalg.norm(coords[WINDOW:] - coords[:-WINDOW], axis=1) >= MIN_EFFECT)
        self.src = rows[mask]
        self.ep = ep[mask]
        self.tree = cKDTree(context[self.src])
        # Exact upper bound on distance of a supported query to its desired displacement.
        # Includes large recorded jumps, if any. No goals are used for this bound.
        self.max_reach = float(self.bank.radius + np.linalg.norm(np.ptp(coords, axis=0)))
        self.stats = dict(mix=self.effect.tolist(), radius=float(self.bank.radius),
                          rows=len(self.src), seconds=perf_counter()-start,
                          bank=self.bank.stats)

    def reset(self, initial_obs, goals):
        start = represent(initial_obs)[0]
        self.saved = start.copy()
        self.end = np.zeros(len(goals), dtype=int)
        self.ready = self.end.copy()
        self.subgoal = represent(goals)[0].copy()
        self.request = np.linalg.norm(start-self.subgoal, axis=1) >= MIN_EFFECT

    def waypoint(self, z, g, c):
        dist, candidates = self.tree.query(c, k=min(len(self.src), 512), distance_upper_bound=.75)
        indices = np.atleast_1d(candidates)[np.isfinite(np.atleast_1d(dist))]
        if not len(indices):
            return None
        _, slots = np.unique(self.ep[indices], return_index=True)
        rows = self.src[indices[np.sort(slots)[:K]]]
        ends = self.z[rows + WINDOW]
        scores = self.field.query(z, g, ends)
        if isinstance(scores, dict):
            scores = scores['field']
        return ends[int(np.argmax(scores))].copy()

    def _commands(self, context, remaining, use):
        accepted = np.zeros(len(use), dtype=bool)
        commands = np.full((len(use), len(self.effect)), np.nan, dtype=np.float32)
        dist = np.zeros(len(use))
        d = np.linalg.norm(remaining, axis=1)
        slots = np.flatnonzero(use & (d >= MIN_EFFECT) & (d <= self.max_reach))
        if len(slots):
            med, gap, mask = self.bank.query(context[slots], remaining[slots])
            if not np.isfinite(gap).all():
                raise ValueError('Nonfinite distance to movement bank')
            dist[slots] = gap
            commands[slots[mask]] = med[mask]
            accepted[slots] = mask
        return commands, accepted, dist

    def propose(self, t, obs, goals, active, native_actions, mode):
        z, context = represent(obs)
        goal = represent(goals)[0]
        weights = mixing(mode, self.effect)
        allowed = active & self.request & (t >= self.ready) & (np.linalg.norm(goal-z, axis=1) >= MIN_EFFECT)
        # First look for evidence of the requested effect at the live configuration.
        # Within a live window, use the exact same query for its remaining effect.
        live = active & (t < self.end)
        wanted = np.where(live[:,None], self.subgoal, goal)
        cmds, supported, gap = self._commands(context, wanted-z, live | allowed)
        event = allowed & supported
        self.subgoal[event] = goal[event]
        spatial = np.zeros_like(active)
        if t % WINDOW == 0:
            motion = np.linalg.norm(z-self.saved, axis=1)
            advance = np.linalg.norm(goal-self.saved, axis=1)-np.linalg.norm(goal-z, axis=1)
            due = allowed & ~event & (motion < 1.) & (advance < .5)
            if t:
                for j in np.flatnonzero(due):
                    replacement = self.waypoint(z[j], goal[j], context[j])
                    if replacement is not None:
                        self.subgoal[j] = replacement
                        spatial[j] = True
            self.saved[:] = z
        if spatial.any():
            suggestions, ok, alternative_gap = self._commands(context, self.subgoal-z, spatial)
            cmds[spatial] = suggestions[spatial]
            supported[spatial] = ok[spatial]
            gap[spatial] = alternative_gap[spatial]
        event |= spatial
        self.end[event] = t + WINDOW
        self.ready[event] = t + 2*WINDOW
        live |= event
        changed = live & np.any(self.subgoal != goal, axis=1)
        targets = np.full_like(goals, np.nan)
        targets[changed] = write_position(goals[changed], self.subgoal[changed])
        used = live & supported & (weights > 0).any()
        cmds[~used] = np.nan
        mix = np.where(used[:,None], weights[None,:], 0.)
        meta = dict(offered=event, spatial=spatial, supported=supported, distance=gap)
        return targets, cmds, meta, mix
