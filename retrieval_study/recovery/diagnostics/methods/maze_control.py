"""Archived graph-free maze controls with a single-window handoff ablation."""

import re
from time import perf_counter

import numpy as np

from .frozen_maze_field import Control as Selector
from .frozen_maze_schedule import LocalSupport, ScheduledPolicy, WINDOW


def parameters(mode):
    if mode in ('field', 'isotropic'):
        return mode, 'repeat', None
    match = re.fullmatch(r'first_(field|isotropic)(?:_k([1-9][0-9]?))?', mode)
    if match is None:
        raise ValueError(f'Unknown archived maze control {mode!r}')
    variant, cap = match.groups()
    limit = int(cap) if cap is not None else WINDOW
    if limit > WINDOW:
        raise ValueError(f'The handoff cap must be within the archived {WINDOW}-step window')
    return variant, 'first', limit


class Controller:
    def __init__(self, obs_train, act_train, terminals, seed):
        observations = np.asarray(obs_train)
        if observations.ndim != 2:
            raise ValueError('Expected batched maze observations')
        self.seed = seed
        start = perf_counter()
        self.support = LocalSupport(observations, terminals)
        support_seconds = perf_counter() - start
        self.selector = Selector(observations, terminals)
        self.stats = dict(support_rows=len(self.support.rows), menu_rows=len(self.selector.sources),
                          support_seconds=support_seconds, menu_seconds=self.selector.menu_s,
                          menu_bytes=self.selector.menu_bytes, goal_margin=self.support.spec.goal_margin,
                          frozen_window=WINDOW,
                          fields={name: dict(pairs=value.num_pairs, knots=value.num_knots,
                                             factor_bytes=value.factor_bytes, fit_seconds=value.fit_s)
                                  for name, value in self.selector.fields.items()})

    def reset(self, initial_obs, goals):
        self.policy = None
        self.mode = None
        self.issued = np.zeros(len(goals), dtype=np.int32)

    def propose(self, t, obs, goals, active, native_actions, mode):
        if self.policy is None:
            variant, schedule, self.limit = parameters(mode)
            roster = [{'controller_seed': self.seed} for _ in goals]
            self.policy = ScheduledPolicy(self.support, self.selector, roster, variant, schedule, 2)
            self.mode = mode
        elif self.mode != mode:
            raise ValueError('Reset the controller before changing maze arms')

        commands, exposed, selected = self.policy.commands(t, obs, goals, active)
        emit = selected if self.limit is None else selected & (self.issued < self.limit)
        targets = np.full_like(goals, np.nan)
        targets[emit] = commands[emit]
        self.issued[emit] += 1

        offered = np.zeros(len(active), dtype=bool)
        available = offered.copy()
        stage = np.zeros(len(active), dtype=np.int32)
        menu = np.zeros_like(stage)
        source = np.full(len(active), -1, dtype=np.int64)
        score = np.zeros(len(active), dtype=np.float64)
        for row in np.flatnonzero(exposed):
            event = self.policy.events(row)[-1]
            if event['t'] != t:
                continue
            evidence = event['diagnostics']
            offered[row] = True
            available[row] = event['target_xy'] is not None
            stage[row] = event['stage']
            menu[row] = evidence['menu_size']
            source[row] = evidence.get('row', -1)
            score[row] = evidence.get('score', 0.)
        return targets, None, dict(offered=offered, target_available=available,
                                   stage=stage, menu_size=menu, source_row=source, score=score,
                                   issued_steps=self.issued.copy())
