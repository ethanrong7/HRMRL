"""Controlled changes to ranking and time. Uses the archived matcher and scheduler."""
from copy import copy
import numpy as np

CLOCK = ('periodic','random_time')
CAPPED = (*CLOCK,'cap_stall')

def configure(selector, horizon):
    assert horizon in (1000, 2000, 4000)
    base = selector.prepare('symmetric')
    # No refitting. The endpoint flag at scoring time ONLY disables origin subtraction.
    # Calling Model(...,'endpoint') instead would change the fitted operator.
    goal_only = copy(base)
    goal_only.variant = 'endpoint'
    assert goal_only.factor is base.factor
    selector.models['no_origin'] = goal_only
    for arm in (*CAPPED,'skip50','nearest','recheck'):
        selector.models[arm] = base
    original = selector.propose
    def propose(state, native_goal, *, episode, variant, t, history):
        if variant != 'nearest':
            return original(state, native_goal, episode=episode, variant=variant, t=t, history=history)
        support = selector.support
        ids, gaps = support.candidates(state[:2])
        info = dict(menu_size=len(ids),chosen=None,row=None,actor_calls=0,
                    actor_rows_padded=0,ncoef=0,factor_bytes=0,index_s=0.,proposal_s=0.)
        if not len(ids):
            return None, info
        assert np.all(gaps[1:]>=gaps[:-1])
        row = int(support.rows[ids[0]])
        y = support.end_local[ids[0]]
        assert np.array_equal(y,selector.xy[row+50])
        info.update(chosen=0,row=row,score=-float(gaps[0]),tied=False)
        return y.copy(), info
    selector.propose = propose
    selector.horizon = horizon

def times(arm, seed, horizon):
    if arm not in CLOCK:
        return ()
    bins = np.arange(0,horizon,250)
    if arm == 'periodic':
        return bins+100
    return bins+50*np.random.default_rng([int(seed),24122453]).integers(1,4,len(bins))

def change_schedule(policy, horizon):
    arm = policy.variant
    if arm not in (*CAPPED,'skip50','recheck'):
        return
    original = policy._check
    clocks=[frozenset(times(arm,entry['controller_seed'],horizon)) for entry in policy.roster]
    def check(t, xy, goal_xy, states, goals, active):
        if arm=='recheck':
            permitted = active.copy()
            moved = np.linalg.norm(xy-policy.previous_xy,axis=1)
            gain = np.linalg.norm(policy.previous_xy-goal_xy,axis=1)-np.linalg.norm(xy-goal_xy,axis=1)
            spec = policy.support.spec
            for i in np.flatnonzero(active):
                h = policy.histories[i]
                if h and h[-1]['stage']==1 and t==h[-1]['t']+50 and (moved[i]>=spec.stall_motion or gain[i]>=spec.stall_progress):
                    permitted[i]=False
                    policy.next_allowed[i]=t+100
            original(t,xy,goal_xy,states,goals,permitted)
            return
        if arm=='skip50':
            if t>50:
                original(t,xy,goal_xy,states,goals,active)
            return
        allowed = active & np.array([len(h)<2*(horizon//250) for h in policy.histories])
        if arm=='cap_stall':
            original(t,xy,goal_xy,states,goals,allowed)
            return
        motion=np.linalg.norm(xy-policy.previous_xy,axis=1)
        distance=np.linalg.norm(xy-goal_xy,axis=1)
        progress=np.linalg.norm(policy.previous_xy-goal_xy,axis=1)-distance
        for i in np.flatnonzero(allowed & (distance>policy.support.spec.goal_margin)):
            h=policy.histories[i]
            if h and h[-1]['stage']==1 and t==h[-1]['t']+50:
                policy._propose(i,t,2,states,goals,motion,progress)
            elif t in clocks[i] and t>=policy.next_allowed[i] and policy.support.has_candidate(xy[i]):
                policy._propose(i,t,1,states,goals,motion,progress)
    policy._check = check

def traces(ev):
    """Read-only Humanoid boundary measurements, including original goal, before serialization."""
    reset, evaluate = ev.reset_batch, ev.evaluate_arm
    native = {}
    def monitor(*args, **kwargs):
        roster, starts, goals = reset(*args, **kwargs)
        native['goals'] = goals[:,:2].copy()
        return roster, starts, goals
    def observe(envs,dataset,actor,task,episodes,factory,arm,cap):
        roster, records, states, actions = evaluate(envs,dataset,actor,task,episodes,factory,arm,cap)
        if arm in ('vanilla','symmetric','skip50','no_origin','nearest','ttgs','recheck'):
            for i, record in enumerate(records):
                n=record['steps']
                record['native_xy']=native['goals'][i].tolist()
                record['trace50']=np.round(states[:n+1:50,i][:,[0,1,23,38]],5).tolist()
        return roster, records, states, actions
    ev.reset_batch = monitor
    ev.evaluate_arm = observe
