"""Episode-held-out retrieval of actions conditioned on an observed displacement."""

import numpy as np
from scipy.spatial import cKDTree


LAGS = (10, 20, 30, 40, 50)
MIN_MOVEMENT = 0.2
NEIGHBORS = 16
QUERY_LIMIT = 512
DIAGNOSTIC_TARGET = 512
MAX_PER_EPISODE = 8
BLOCK_ROWS = 65_536


def _inputs(coords, context, actions, terminals):
    coords, context, actions = map(np.asarray, (coords, context, actions))
    terminals = np.asarray(terminals).reshape(-1)
    for array in (coords, context, actions):
        if array.ndim != 2 or len(array) != len(terminals) or not array.shape[1]:
            raise ValueError("coords, context and actions must be aligned nonempty-width matrices")
    ends = np.flatnonzero(terminals)
    if not len(ends):
        raise ValueError("terminals must delimit at least one complete episode")
    lengths = np.diff(ends, prepend=-1)
    episode = np.repeat(np.arange(len(ends), dtype=np.int32), lengths)
    return coords, context, actions, ends, episode


def _moving_segments(coords, ends, episode, lo, hi):
    """Valid starts by lag, in increasing row order within each lag."""
    start = int(ends[lo - 1]) + 1 if lo else 0
    stop = int(ends[hi - 1]) + 1 if hi else 0
    by_lag = []
    for lag in LAGS:
        chunks = []
        for left in range(start, stop, BLOCK_ROWS):
            rows = np.arange(left, min(left + BLOCK_ROWS, stop))
            rows = rows[rows + lag <= ends[episode[rows]]]
            delta = coords[rows + lag] - coords[rows]
            squared_length = np.einsum("ij,ij->i", delta, delta)
            chunks.append(rows[squared_length >= MIN_MOVEMENT**2])
        by_lag.append(np.concatenate(chunks) if chunks else np.empty(0, dtype=np.intp))
    return by_lag


def _fit_sample(by_lag, max_rows, rng):
    counts = np.array([len(rows) for rows in by_lag])
    total = int(counts.sum())
    # Random index order also makes exact-distance tie resolution reproducible.
    ranks = rng.choice(total, size=min(total, max_rows), replace=False)
    lag_stops = counts.cumsum()
    which_lag = np.searchsorted(lag_stops, ranks, side="right")
    lag_starts = lag_stops - counts
    row = np.empty(len(ranks), dtype=np.intp)
    for slot, rows in enumerate(by_lag):
        take = which_lag == slot
        row[take] = rows[ranks[take] - lag_starts[slot]]
    return row, np.asarray(LAGS)[which_lag], total


def _episode_sample(by_lag, ends, lo, hi, rng):
    if lo == hi:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp), 0
    starts = ends[lo:hi] + 1
    start = int(ends[lo - 1]) + 1 if lo else 0
    boundaries = np.concatenate(([start], starts))
    offsets = np.array([np.searchsorted(rows, boundaries) for rows in by_lag])
    stops = np.diff(offsets, axis=1).cumsum(axis=0)
    eligible = np.flatnonzero(stops[-1])
    n_eligible = len(eligible)
    if not n_eligible:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp), 0
    if n_eligible > DIAGNOSTIC_TARGET:
        eligible = rng.choice(eligible, DIAGNOSTIC_TARGET, replace=False)
    per_episode = min(MAX_PER_EPISODE, DIAGNOSTIC_TARGET // len(eligible))
    rows, lags = [], []
    for ep in eligible:
        lag_stops = stops[:, ep]
        total = int(lag_stops[-1])
        ranks = rng.choice(total, size=min(total, per_episode), replace=False)
        which_lag = np.searchsorted(lag_stops, ranks, side="right")
        lag_starts = np.concatenate(([0], lag_stops[:-1]))
        for slot, rank in zip(which_lag, ranks):
            rows.append(by_lag[slot][offsets[slot, ep] + rank - lag_starts[slot]])
            lags.append(LAGS[slot])
    return np.array(rows, dtype=np.intp), np.array(lags, dtype=np.intp), n_eligible


class _DistinctEpisodeIndex:
    def __init__(self, features, actions, episode):
        self.tree = cKDTree(features)
        self.actions = actions
        self.episode = episode
        self.n_episodes = len(np.unique(episode))
        self._episode_trees = None

    def _predict_by_episode(self, query, count):
        """Find exact episode neighbors when one episode saturates a global query."""
        if self._episode_trees is None:
            order = np.argsort(self.episode, kind="stable")
            cuts = np.flatnonzero(np.diff(self.episode[order])) + 1
            self._episode_trees = [
                (cKDTree(self.tree.data[rows]), rows) for rows in np.split(order, cuts)
            ]
        best_dist = np.empty((len(query), self.n_episodes))
        best_idx = np.empty(best_dist.shape, dtype=np.intp)
        for col, (tree, rows) in enumerate(self._episode_trees):
            distance, index = tree.query(query)
            best_dist[:, col] = distance
            best_idx[:, col] = rows[index]
        nearest = np.argsort(best_dist, axis=1, kind="stable")[:, :count]
        distances = np.take_along_axis(best_dist, nearest, axis=1)
        indices = np.take_along_axis(best_idx, nearest, axis=1)
        return np.median(self.actions[indices], axis=1), distances[:, -1]

    def predict(self, query):
        action = np.zeros((len(query), self.actions.shape[1]), dtype=np.float64)
        support_distance = np.full(len(query), np.inf)
        count = min(NEIGHBORS, self.n_episodes)
        if not count or not len(query):
            return action, support_distance
        cap = min(QUERY_LIMIT, len(self.actions))
        k = min(2 * NEIGHBORS, cap)
        pending = np.arange(len(query))
        while len(pending):
            distance, index = self.tree.query(query[pending], k=k)
            distance = distance.reshape(-1, k)
            index = index.reshape(-1, k)
            remaining = []
            for row, pairs, metric in zip(pending, index, distance):
                _, positions = np.unique(self.episode[pairs], return_index=True)
                if len(positions) < count:
                    remaining.append(row)
                    continue
                positions = np.sort(positions)[:count]
                action[row] = np.median(self.actions[pairs[positions]], axis=0)
                if count == NEIGHBORS:
                    support_distance[row] = metric[positions[-1]]
            pending = np.asarray(remaining, dtype=np.intp)
            if k == cap:
                break
            k = min(2 * k, cap)
        for left in range(0, len(pending), DIAGNOSTIC_TARGET):
            rows = pending[left:left + DIAGNOSTIC_TARGET]
            action[rows], distance = self._predict_by_episode(query[rows], count)
            if count == NEIGHBORS:
                support_distance[rows] = distance
        return action, support_distance


def _episode_mae(prediction, actual, episode):
    """Average within each episode, then give every represented episode equal weight."""
    if not len(episode):
        return None
    _, inverse, counts = np.unique(episode, return_inverse=True, return_counts=True)
    error = np.abs(prediction - actual)
    error_by_episode = np.zeros((len(counts), error.shape[1]))
    np.add.at(error_by_episode, inverse, error)
    return (error_by_episode / counts[:, None]).mean(axis=0)


class EffectBank:
    """Fit first-action retrieval on 80% of episodes and calibrate on the next 10%."""

    def __init__(self, coords, context, actions, terminals, seed=241224, *, max_rows=180_000):
        if max_rows < 1:
            raise ValueError("max_rows must be positive")
        coords, context, actions, ends, episode = _inputs(coords, context, actions, terminals)
        self._ends = ends
        self._dims = (coords.shape[1], context.shape[1], actions.shape[1])
        self._fit_end = 8 * len(ends) // 10
        self._calibration_end = 9 * len(ends) // 10
        fit_seed, calibration_seed, self._validation_seed = (
            np.random.SeedSequence(seed).spawn(3)
        )
        by_lag = _moving_segments(coords, ends, episode, 0, self._fit_end)
        rows, lags, fit_segments = _fit_sample(by_lag, max_rows, np.random.default_rng(fit_seed))
        del by_lag
        fit_context = context[rows]
        displacement = coords[rows + lags] - coords[rows]
        fit_actions = actions[rows]
        fit_episodes = episode[rows]
        self._aware = _DistinctEpisodeIndex(
            np.concatenate((fit_context, displacement), axis=1), fit_actions, fit_episodes
        )
        self._blind = _DistinctEpisodeIndex(fit_context, fit_actions, fit_episodes)
        fit_rows = len(rows)

        by_lag = _moving_segments(coords, ends, episode, self._fit_end, self._calibration_end)
        rows, lags, eligible = _episode_sample(
            by_lag, ends, self._fit_end, self._calibration_end, np.random.default_rng(calibration_seed)
        )
        actual = actions[rows]
        aware, distance = self._aware.predict(
            np.concatenate((context[rows], coords[rows + lags] - coords[rows]), axis=1)
        )
        blind, _ = self._blind.predict(context[rows])
        finite = np.isfinite(distance)
        self._calibrated = bool(finite.any())
        self.radius = float(np.quantile(distance[finite], 0.95)) if self._calibrated else 0.0
        support = finite & (distance <= self.radius)
        self.mix = np.zeros(self._dims[2], dtype=np.float64)
        self._scalar_mix = 0.0
        # The specified mix uses the mean abs error of supported calibration segments.
        aware_mae = blind_mae = None
        if support.any():
            aware_mae = np.abs(aware[support] - actual[support]).mean(axis=0)
            blind_mae = np.abs(blind[support] - actual[support]).mean(axis=0)
            ratio = np.divide(aware_mae, blind_mae, out=np.ones_like(aware_mae), where=blind_mae > 0)
            self.mix = np.clip(1 - ratio, 0, 1)
            strengths = np.linspace(0, 1, 101)
            error = np.abs(
                blind[support, None, :]
                + strengths[None, :, None] * (aware - blind)[support, None, :]
                - actual[support, None, :]
            )
            self._scalar_mix = float(strengths[error.mean(axis=(0, 2)).argmin()])
        self.stats = {
            "seed": int(seed),
            "fit_episodes": self._fit_end,
            "calibration_episodes": self._calibration_end - self._fit_end,
            "validation_episodes": len(ends) - self._calibration_end,
            "trailing_rows_excluded": int(len(coords) - ends[-1] - 1),
            "lags": list(LAGS),
            "minimum_displacement": MIN_MOVEMENT,
            "context_dimensions": self._dims[1],
            "displacement_dimensions": self._dims[0],
            "action_dimensions": self._dims[2],
            "fit_eligible_segments": fit_segments,
            "fit_segments": fit_rows,
            "fit_index_episodes": self._aware.n_episodes,
            "fit_array_bytes": int(
                self._aware.tree.data.nbytes + self._blind.tree.data.nbytes
                + fit_actions.nbytes + fit_episodes.nbytes
            ),
            "calibration_eligible_episodes": eligible,
            "calibration_sampled_episodes": len(np.unique(episode[rows])),
            "calibration_segments": len(rows),
            "calibration_supported_segments": int(support.sum()),
            "calibration_aware_mae": None if aware_mae is None else aware_mae.tolist(),
            "calibration_blind_mae": None if blind_mae is None else blind_mae.tolist(),
            "support_radius": self.radius,
            "axis_mix": self.mix.tolist(),
            "calibrated_scalar_mix": self._scalar_mix,
        }

    def query(self, context_batch, desired_delta_batch):
        """Return aware action medians, 16th distinct-episode distance, and in-radius flags."""
        context_batch = np.asarray(context_batch)
        desired_delta_batch = np.asarray(desired_delta_batch)
        if (
            context_batch.ndim != 2 or desired_delta_batch.ndim != 2
            or len(context_batch) != len(desired_delta_batch)
            or context_batch.shape[1] != self._dims[1] or desired_delta_batch.shape[1] != self._dims[0]
        ):
            raise ValueError("invalid context or displacement batch dimensions")
        action, distance = self._aware.predict(np.concatenate((context_batch, desired_delta_batch), axis=1))
        return action, distance, self._calibrated & (distance <= self.radius)


def validation_diagnostics(bank, coords, context, actions, terminals):
    """Compare frozen mixes on the untouched final tenth of replay episodes.

    The context-only prediction stands in for the baseline command in this offline
    diagnostic. It is not a frozen actor rollout or a causal effect estimate.
    """
    coords, context, actions, ends, episode = _inputs(coords, context, actions, terminals)
    if not np.array_equal(ends, bank._ends):
        raise ValueError("validation must use the replay episode partition used to fit the bank")
    lo, hi = bank._calibration_end, len(ends)
    by_lag = _moving_segments(coords, ends, episode, lo, hi)
    rows, lags, eligible = _episode_sample(
        by_lag, ends, lo, hi, np.random.default_rng(bank._validation_seed)
    )
    query_context = context[rows]
    aware, distance, support = bank.query(query_context, coords[rows + lags] - coords[rows])
    blind, _ = bank._blind.predict(query_context)
    difference = aware - blind
    shuffle = np.roll(bank.mix, 1)
    predictions = {
        "blind": blind,
        "aware": aware,
        "selective": blind + difference * bank.mix,
        "shuffled": blind + difference * shuffle,
        "mean_scalar": blind + difference * bank.mix.mean(),
        "calibrated_scalar": blind + difference * bank._scalar_mix,
    }
    mae = {}
    for name, prediction in predictions.items():
        result = _episode_mae(prediction[support], actions[rows[support]], episode[rows[support]])
        mae[name] = None if result is None else result.tolist()
    finite_distance = distance[np.isfinite(distance)]
    return {
        "eligible_episodes": eligible,
        "sampled_episodes": len(np.unique(episode[rows])),
        "segments": len(rows),
        "supported_episodes": len(np.unique(episode[rows[support]])),
        "supported_segments": int(support.sum()),
        "context_dimensions": query_context.shape[1],
        "context_std": query_context.std(axis=0).tolist() if len(rows) else None,
        "distance_median": float(np.median(finite_distance)) if len(finite_distance) else None,
        "shuffled_axis_mix": shuffle.tolist(),
        "supported_episode_weighted_mae": mae,
    }
