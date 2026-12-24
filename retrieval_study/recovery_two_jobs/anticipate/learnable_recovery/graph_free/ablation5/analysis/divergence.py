"""First observable decision changes. Compare policies only along the common prefix."""
from itertools import zip_longest

import numpy as np

from receipts import I, OUTCOME

RULES = ('no_origin', 'nearest', 'recheck')
COMMON = ('t', 'origin_xy', 'previous_xy', 'previous_motion', 'goal_progress', 'stage')


def first_change(row, alternative):
    """A different request or endpoint, not necessarily a different actor action."""
    full = row['arms']['symmetric']
    other = row['arms'][alternative]
    if not full['events']:
        assert not other['events']
        return 'no_trigger'
    for j,(x,y) in enumerate(zip_longest(full['events'],other['events'])):
        assert x is not None
        if y is None or x['t'] != y['t']:
            assert alternative=='recheck' and x['stage']==2 and (y is None or y['t']>=x['t']+100)
            motion = x['previous_motion']>=1
            progress = x['goal_progress']>=.5
            assert motion or progress
            return 'withhold_both' if motion and progress else ('withhold_motion' if motion else 'withhold_progress')
        assert all(x[k]==y[k] for k in COMMON)
        assert x['diagnostics']['support_count']==y['diagnostics']['support_count']
        if x['target_xy']!=y['target_xy']:
            assert alternative!='recheck'
            if j==0:
                return 'initial_target'
            return 'followup_target' if x['stage']==2 else 'later_stall_target'
    assert all(full[k]==other[k] for k in OUTCOME)
    return 'same_requests'


def record(shard, doc):
    shard.changes = {arm:[first_change(row,arm) for row in doc['rows']] for arm in RULES}


def summarize(scope, panel):
    arms=panel[0].arms
    raw=np.concatenate([s.values for s in panel])
    native=raw[:,arms.index('vanilla'),I['success']].astype(bool)
    sym=raw[:,arms.index('symmetric')]
    for arm in RULES:
        labels=np.asarray([change for s in panel for change in s.changes[arm]])
        assert len(labels)==len(raw)
        other=raw[:,arms.index(arm)]
        delta=sym[:,I['success']]-other[:,I['success']]
        for name in sorted(set(labels)):
            mask=labels==name
            yield dict(scope=scope,alternative=arm,first_change=name,starts=int(mask.sum()),
                       native_wins=int(native[mask].sum()),
                       symmetric_wins=int(np.sum(mask & (delta>0))),other_wins=int(np.sum(mask & (delta<0))),
                       symmetric_rescues=int(np.sum(sym[mask,I['rescued']])),
                       other_rescues=int(np.sum(other[mask,I['rescued']])),
                       symmetric_harms=int(np.sum(sym[mask,I['harmed']])),
                       other_harms=int(np.sum(other[mask,I['harmed']])),
                       symmetric_authority=float(np.mean(sym[mask,I['authority']])),
                       other_authority=float(np.mean(other[mask,I['authority']])))
