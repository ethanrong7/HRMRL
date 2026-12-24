"""Decompose p02 scalar usage by offer number. No changes to candidate proposals."""
import numpy as np
from .legacy import Controller as Original, WINDOW


class Controller(Original):
    def reset(self, initial_obs, goals):
        super().reset(initial_obs, goals)
        self.n = np.zeros(len(goals), dtype=int)

    def propose(self, t, obs, goals, active, native_actions, mode):
        target, override, meta, weights = super().propose(
            t, obs, goals, active, native_actions, "scalar")
        self.n += meta['offered']
        allow = {'first': self.n == 1, 'second': self.n == 2, 'later': self.n > 1}[mode]
        # Only suppress execution. This preserves the exact state-dependent offer
        # process, including the original cooldown even when help is withheld.
        target[~allow] = np.nan
        override[~allow] = np.nan
        weights[~allow] = 0
        meta['window'] = self.n.copy()
        meta['allow'] = allow
        return target, override, meta, weights
