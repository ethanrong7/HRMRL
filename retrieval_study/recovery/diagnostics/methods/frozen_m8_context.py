"""Retrieve a residual motion in the presence of other moving objects."""
import numpy as np

XYZ = slice(19, 22)
# Same binary-state and slider coordinates as the native object observations.
# Every non-cube object contributes one independent position or switch state.
OTHER = {28: (), 40: (29, 33, 36, 38)}
LAGS = (10, 20, 30, 40)


class ResidualQuery:
    def __init__(self, bank, mode):
        assert mode in ('residual', 'null', 'transport', 'intent', 'context')
        self.bank = bank
        self.mode = mode
        self.context = list(OTHER[bank.obs.shape[1]])
        self.coefficients = {}
        self.receipt = dict(bank.receipt, mode=mode, context=self.context)
        # Check the fixed length OGBench training archive. No lag crosses resets.
        n = bank.receipt['raw_episodes']
        self.length, rem = divmod(len(bank.obs), n)
        assert not rem and self.length > max(LAGS)
        assert np.array_equal(bank.rows // self.length, bank.episodes)
        assert np.array_equal(bank.targets // self.length, bank.episodes)
        if mode in ('intent', 'context'):
            self.magnitudes = all_displacements(bank.obs, self.length)
            assert len(self.magnitudes) - np.searchsorted(self.magnitudes, np.float32(.2)) == len(bank.rows)

    def fit(self, xyz):
        key = tuple(xyz)
        if key not in self.coefficients:
            x = self.bank.obs
            # Train on all changes locally including those below the motion cutoff.
            within = np.flatnonzero(np.linalg.norm(x[:, XYZ] - xyz, axis=1) <= self.bank.threshold)
            k = len(self.context)
            gram = np.zeros((k, k + 3))
            for lag in LAGS:
                t = within[within % self.length >= lag]
                src = t - lag
                delta = x[t] - x[src]
                u = delta[:, self.context].astype(np.float64)
                gram += u.T @ np.column_stack((u, delta[:, XYZ]))
            # Unit ridge, no intercept. Zero complementary change predicts zero shift.
            beta = np.linalg.solve(gram[:, :k] + np.eye(k), gram[:, k:])
            assert np.isfinite(beta).all()
            self.coefficients[key] = beta
        return self.coefficients[key]

    def query(self, obs, goal, initial=None):
        proxy = goal.copy()
        if self.mode != 'null' and self.context:
            beta = np.stack([self.fit(xyz) for xyz in goal[:, XYZ]])
            delta = goal[:, self.context] - obs[:, self.context]
            proxy[:, XYZ] -= np.einsum('ij,ijk->ik', delta, beta)
        q = self.bank.query(obs, proxy)
        if self.mode in ('intent', 'context'):
            assert initial is not None and initial.shape == obs.shape
            prior = motion_prior(self.magnitudes, self.bank.threshold, initial, goal)
            distance = q['dist'][:, -1]
            if self.mode == 'context' and self.context:
                neighbor = self.bank.obs[q['rows']][:, :, self.context]
                mismatch = neighbor - obs[:, None, self.context]
                shift = np.einsum('ijk,ikl->ijl', mismatch, beta)
                distance = np.sqrt(distance**2 + np.mean(np.sum(shift**2, axis=-1), axis=1))
            q['supported'] = distance <= self.bank.threshold * prior
        elif self.mode != 'transport':
            no_move = np.linalg.norm(proxy[:, XYZ] - obs[:, XYZ], axis=1)
            q['supported'] = q['supported'] & (q['dist'][:, -1] < no_move)
        return q


def all_displacements(x, length):
    cube = np.ascontiguousarray(x[:, XYZ]).reshape(-1, length, 3)
    # Identical norm convention and minimum motion cutoff to M8's archive.
    return np.sort(np.concatenate([np.linalg.norm(cube[:, lag:] - cube[:, :-lag],
                                                  axis=-1).ravel() for lag in LAGS]))


def motion_prior(sorted_d, radius, initial, goal):
    request = np.linalg.norm(goal[:, XYZ] - initial[:, XYZ], axis=1)
    low = np.searchsorted(sorted_d, request - radius)
    high = np.searchsorted(sorted_d, request + radius, side='right')
    first_active = np.searchsorted(sorted_d, np.float32(.2))
    fraction = (1. + high - np.clip(first_active, low, high)) / (1. + high - low)
    assert np.all((fraction > 0) & (fraction <= 1))
    return fraction


def wrap(bank, mode='residual'):
    return ResidualQuery(bank, mode)
