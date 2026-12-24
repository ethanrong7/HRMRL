"""Synthetic validation of p28. Run python -B -m tests.test_statistics."""

from itertools import permutations
from math import isclose
import random

from methods.p28_statistics import analyze


def cases(name, offers):
    rng = random.Random(17)
    for g, count in enumerate(offers, 1):
        for j in range(10):
            offered = j < count
            row = dict(dataset=name, task=g, slot=j, offered=int(offered),
                       t=100 + j if offered else None, error=float(j % 3) if offered else 0.)
            for m in ('vanilla', 'aim_a', 'blind_a', 'sham_a', 'aim_b', 'blind_b', 'sham_b'):
                row[m] = rng.randrange(2) if offered else 0
            if name in ('same', 'opposite'):
                u = j % 2
                v = u if name == 'same' else 1 - u
                row.update(aim_a=u, blind_a=1-u, aim_b=v, blind_b=1-v)
            if name == 'ties':
                row.update(aim_a=1, blind_a=1, aim_b=1, blind_b=1, vanilla=0, t=100, error=2.)
            yield row


def explicit(rows, comparator):
    numerator = denominator = 0
    for g in range(1, 6):
        group = [r for r in rows if r['task'] == g and r['offered']]
        n = len(group)
        if n < 2:
            continue
        a, b = [[r['aim_' + h] - r[comparator + '_' + h] for r in group] for h in ('a', 'b')]
        numerator += sum(x*y for x, y in zip(a, b))
        numerator -= sum(a[i]*b[j] for i, j in permutations(range(n), 2)) / (n - 1)
        denominator += n
    return numerator / denominator if denominator else None


def test_statistics():
    panels = {'mixed': [1, 2, 3, 6, 9], 'none': [0] * 5,
              'same': [10] * 5, 'opposite': [10] * 5, 'ties': [10] * 5}
    rows = [row for label, counts in panels.items() for row in cases(label, counts)]
    result = analyze(rows)
    assert result == analyze(reversed(rows))
    out = {r['dataset']: r for r in result}
    assert out['mixed']['usable'] == 20 and out['mixed']['adj_pairs'] == 9
    assert out['none']['blind_p'] is None and out['none']['sham_adj_cov'] is None
    assert out['same']['blind_same'] == 50 and out['same']['blind_p'] == .0001
    assert out['opposite']['blind_opposite'] == 50 and out['opposite']['blind_p'] == 1
    assert out['ties']['blind_p'] == out['ties']['blind_adj_p'] == 1
    assert out['ties']['vanilla_lo_pp'] == out['ties']['vanilla_hi_pp'] == 100
    # Opposite halves cancel within every slot. Resampling halves separately would widen the interval.
    assert out['opposite']['blind_lo_pp'] == out['opposite']['blind_hi_pp'] == 0
    for label, data in out.items():
        panel = [r for r in rows if r['dataset'] == label]
        for control in ('blind', 'sham'):
            value = explicit(panel, control)
            actual = data[control + '_cov']
            assert actual is None if value is None else isclose(actual, value, abs_tol=1e-12)
        for c in ('vanilla', 'blind', 'sham'):
            net = sum(data[c + '_' + h + '_wins'] - data[c + '_' + h + '_losses'] for h in ('a', 'b'))
            assert data[c + '_gap_pp'] == net == data['aim_pct'] - data[c + '_pct']


if __name__ == '__main__':
    test_statistics()
    print('p28 synthetic statistics passed')
