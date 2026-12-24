"""Drop-in maze controller for the frozen primary rule. NumPy + SciPy only.

The menu implementation is from recovery.ReplayIndex.candidates. ScheduledPolicy
is from navigation_beyond_ttgs/harness/timing.py. Both user-owned functions
are retained in isolation so deployment needs no historical checkout or planner.
"""
from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree
if __package__:
    from .selector import Selector
else:
    from selector import Selector

MAX_NEIGHBORS=2048
MAX_CANDIDATES=16
WINDOW=COOLDOWN=50


@dataclass(frozen=True)
class _Spec:
    goal_margin: float
    stall_motion: float=1.
    stall_progress: float=.5
    radius: float=.75
    escape_scale: float=3.


class _Menu:
    def __init__(self,model,dataset):
        if not dataset.startswith(('pointmaze-','antmaze-','humanoidmaze-')):
            raise ValueError('Expected a supported OGBench maze with XY as task coordinates')
        self.spec=_Spec(1. if dataset.startswith('pointmaze-') else .5)
        ends=np.flatnonzero(model.ends)
        parts=[np.arange(a,b-WINDOW+1,5,dtype=np.int64)
               for a,b in zip(np.r_[0,ends[:-1]+1],ends,strict=True)]
        self.rows=np.concatenate(parts)
        self.episodes=np.repeat(np.arange(len(ends),dtype=np.int32),[len(x) for x in parts])
        self.end_local=model.xy[self.rows+WINDOW]
        self.tree=cKDTree(model.xy[self.rows])

    def has_candidate(self,xy):
        return bool(len(self.candidates(xy)[0]))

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


class Recovery:
    """One precomputation per dataset. Call reset before every synchronous batch."""
    def __init__(self,dataset,training_path):
        self.selector=Selector(training_path)
        self.model=self.selector.prepare('symmetric')
        self.support=_Menu(self.selector,dataset)
        self.selector.bind_support(self.support)
        self.policy=None

    def rank(self,origin_xy,goal_xy):
        """Return rows of the original archive, +50 endpoints and scores, best first."""
        o=np.asarray(origin_xy)
        g=np.asarray(goal_xy)
        if o.shape!=(2,) or g.shape!=(2,) or not (np.isfinite(o).all() and np.isfinite(g).all()):
            raise ValueError('Provide finite XY vectors')
        ids,_=self.support.candidates(o)
        if not len(ids):
            return []
        pts=self.support.end_local[ids]
        scores=self.model.score(o,g,pts)
        return [dict(row=int(self.support.rows[ids[i]]),target=pts[i].copy(),score=float(scores[i]))
                for i in np.argsort(-scores,kind='stable')]

    def reset(self,batch_size):
        if batch_size<1:
            raise ValueError('Empty batch')
        # The production rule is deterministic. It consumes no sampler state.
        self.policy=ScheduledPolicy(self.support,self.selector,[dict(controller_seed=0) for _ in range(batch_size)],'symmetric','repeat',2)
        self.t=0

    def commands(self,observations,goals,active):
        """Return (actor goals, charged mask, selected mask). Preserve original goals for the simulator."""
        o,g,a=np.asarray(observations),np.asarray(goals),np.asarray(active,dtype=bool)
        if self.policy is None:
            raise ValueError('Call reset first')
        n=len(self.policy.roster)
        if (o.ndim!=2 or g.ndim!=2 or len(o)!=n or len(g)!=n or a.shape!=(n,)
            or min(o.shape[1],g.shape[1])<2 or not np.issubdtype(g.dtype,np.floating)):
            raise ValueError('Expect batched states, floating goals and 1D active mask')
        result=self.policy.commands(self.t,o,g,a)
        self.t+=1
        return result
