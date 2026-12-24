"""Paired p28 statistics from verified case dictionaries. No I/O or model fitting.

Within a dataset, order cases by goal then slot. Repeatability uses only goals
with at least two offers and retains all zero contrasts in those goals. The
sensitivity check greedily pairs the closest two remaining starts in the same
goal by squared Euclidean distance in midranks of offer time and target error.
Break distance ties by the two ordered slot IDs. Drop the last unpaired start
of an odd group only for this check. Within each pair compare own to swapped B.

For reproducibility each panel uses PCG64 seed 241224028. Streams 0, 1 and 2
are the original stream and two fixed jumps for goal permutations, pair swaps
and reset bootstrap respectively. Both contrasts use the same permutations.
All gaps are Aim minus comparator in percentage points. All 50 resets enter
those gaps, with the two donor halves kept together in every bootstrap draw.
"""

from itertools import combinations
from math import lcm

import numpy as np

SEED = 241224028
PERMUTATIONS = 9999
BOOTSTRAPS = 5000
SCALE = lcm(*range(1, 10))  # Exact integer comparisons of permutation ties.
CONTROLS = ('vanilla', 'blind', 'sham')
OUTCOMES = ('vanilla', 'aim_a', 'blind_a', 'sham_a', 'aim_b', 'blind_b', 'sham_b')


def _rng(stream):
    return np.random.Generator(np.random.PCG64(SEED).jumped(stream))


def _midranks(x):
    # Twice the conventional zero-based midrank, so all distances are integers.
    return (x[:, None] > x).sum(1) + (x[:, None] >= x).sum(1) - 1


def _adjacent(group, times, errors):
    t, e = _midranks(times[group]), _midranks(errors[group])
    edges = sorted(((t[i] - t[j])**2 + (e[i] - e[j])**2, i, j)
                   for i, j in combinations(range(len(group)), 2))
    used = set()
    for _, i, j in edges:
        if i not in used and j not in used:
            used.update((i, j))
            yield group[i], group[j]


def _permutations(rng, n):
    """Each row is an independent Fisher-Yates permutation of the B slots."""
    idx = np.tile(np.arange(n, dtype=np.int64), (PERMUTATIONS, 1))
    draws = np.arange(PERMUTATIONS)
    for j in range(n - 1, 0, -1):
        k = rng.integers(0, j + 1, size=PERMUTATIONS, dtype=np.int64)
        idx[:, j], idx[draws, k] = idx[draws, k], idx[:, j].copy()
    return idx


def _repeatability(out, groups, pairs, differences):
    # For a goal of size n, n times the requested statistic is
    # (n * dot(A,B) - sum(A) * sum(B)) / (n - 1). The second term is
    # permutation invariant. Include it explicitly in all draws for clarity.
    rng = _rng(0)
    perm = [(g, _permutations(rng, len(g))) for g in groups]
    swap = 1 - 2 * _rng(1).integers(0, 2, size=(PERMUTATIONS, len(pairs)), dtype=np.int64)
    for name in ('blind', 'sham'):
        a, b = differences[name]
        own = same = opposite = 0
        null = np.zeros(PERMUTATIONS, dtype=np.int64)
        for g, idx in perm:
            x, y = a[g], b[g]
            n = len(g)
            weight = SCALE // (n - 1)
            offset = x.sum() * y.sum()
            own += weight * (n * (x @ y) - offset)
            null += weight * (n * (y[idx] @ x) - offset)
            same += int((x * y == 1).sum())
            opposite += int((x * y == -1).sum())
        # Each matched pair contributes two starts. Swapping B labels negates
        # the pair's entire signed contribution, including unchanged zeros.
        terms = np.array([(a[i] - a[j]) * (b[i] - b[j]) for i, j in pairs], dtype=np.int64)
        adjacent = int(terms.sum())
        usable = out['usable']
        out[name + '_same'] = same
        out[name + '_opposite'] = opposite
        out[name + '_cov'] = float(own / (SCALE * usable)) if usable else None
        out[name + '_p'] = (1 + int((null >= own).sum())) / (1 + PERMUTATIONS) if usable else None
        out[name + '_adj_cov'] = adjacent / (2 * len(pairs)) if pairs else None
        out[name + '_adj_p'] = ((1 + int(((swap @ terms) >= adjacent).sum())) / (1 + PERMUTATIONS)
                                if pairs else None)


def _panel(dataset, rows):
    rows = sorted(rows, key=lambda r: (r['task'], r['slot']))
    if [(r['task'], r['slot']) for r in rows] != [(g, i) for g in range(1, 6) for i in range(10)]:
        raise ValueError(f'{dataset} needs one row per goal and slot')
    for r in rows:
        if any(r[k] not in (0, 1) for k in (*OUTCOMES, 'offered')):
            raise ValueError('Offers and outcomes must be binary')
        if (not np.isfinite(r['error']) or r['error'] < 0 or
                (r['offered'] and (not isinstance(r['t'], (int, np.integer)) or r['t'] < 0)) or
                (not r['offered'] and (r['t'] is not None or r['error'] != 0))):
            raise ValueError('Invalid first offer time or target error')
    y = {k: np.array([r[k] for r in rows], dtype=np.int64) for k in OUTCOMES}
    offered = np.array([r['offered'] for r in rows], dtype=bool)
    times = np.array([r['t'] if r['offered'] else -1 for r in rows], dtype=np.int64)
    errors = np.array([r['error'] for r in rows], dtype=np.float64)
    groups = [np.flatnonzero(flags) + 10 * i for i, flags in enumerate(offered.reshape(5, 10))
              if flags.sum() >= 2]
    pairs = [p for g in groups for p in _adjacent(g, times, errors)]
    out = dict(dataset=dataset, n=len(rows), offered=int(offered.sum()),
               usable=sum(map(len, groups)), usable_goals=len(groups), adj_pairs=len(pairs))
    for mode in ('vanilla', 'aim', 'blind', 'sham'):
        hits = 2 * y['vanilla'] if mode == 'vanilla' else y[mode + '_a'] + y[mode + '_b']
        out[mode + '_pct'] = 100 * int(hits.sum()) / (2 * len(rows))

    # Each goal contributes ten sampled slots to each paired panel.
    idx = _rng(2).integers(0, 10, size=(5, BOOTSTRAPS, 10), dtype=np.int64)
    idx += 10 * np.arange(5)[:, None, None]
    differences = {}
    for name in CONTROLS:
        halves = []
        for half in ('a', 'b'):
            control = 'vanilla' if name == 'vanilla' else name + '_' + half
            d = y['aim_' + half] - y[control]
            halves.append(d)
            out[name + '_' + half + '_wins'] = int((d > 0).sum())
            out[name + '_' + half + '_losses'] = int((d < 0).sum())
        differences[name] = halves
        total = halves[0] + halves[1]
        unit = 100 / (2 * len(rows))
        lo, hi = np.quantile(total[idx].sum(axis=(0, 2)) * unit, [.025, .975])
        out[name + '_gap_pp'] = int(total.sum()) * unit
        out[name + '_lo_pp'] = float(lo)
        out[name + '_hi_pp'] = float(hi)
    _repeatability(out, groups, pairs, differences)
    return out


def analyze(rows):
    """Return one summary per dataset. Missing repeatability estimates are None."""
    panels = {}
    for row in rows:
        panels.setdefault(row['dataset'], []).append(row)
    return [_panel(ds, panels[ds]) for ds in sorted(panels)]
