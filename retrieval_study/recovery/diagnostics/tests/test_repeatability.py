"""Synthetic trajectories only. Exercise controller support, disjointness and timing."""
import numpy as np
from methods.p28_repeatability import Controller,MODES,partition
from methods.rollout import batched_metadata
from methods.representation import represent

def run(d,a):
    n=100*110
    rng=np.random.default_rng(9)
    obs=rng.normal(0,.01,(n,d)).astype(np.float32)
    track=represent(obs)[0]
    track[:,:2]+=np.tile(np.arange(110),100)[:,None]*.025
    if d in (28,40):
        obs[:,12:15]+=track
    actions=rng.uniform(-1,1,(n,a)).astype(np.float32)
    ends=np.arange(n)%110==109
    agent=Controller(obs,actions,ends,241224)
    initial=obs[::110][:10].copy()
    goal=obs[30::110][:10].copy()
    # Every synthetic eligible slot should be supported for this timing test.
    # Real archives use their separately calibrated 95th-percentile distance.
    agent.base.bank.radius=max(1.,agent.base.bank.radius)
    # Three starts cannot request assistance.
    goal[:3]=initial[:3]
    native=rng.uniform(-1,1,(10,a)).astype(np.float32)
    native[3]=1.
    active=np.ones(10,bool)
    sides=partition(80)
    pooled=[set(),set()]
    changes=[]
    for mode in MODES:
        agent.reset(initial,goal)
        tick=0
        for t in range(260):
            _,physical,stats=agent.propose(t,initial,goal,active,native,mode)
            flags=batched_metadata(stats)['offered']
            assert not flags[:3].any()
            if flags.any():
                assert 100<=t<150 and flags[3:].all()
                half=int(mode.endswith('_b'))
                for k in ['aim_ids','blind_ids']:
                    ids=stats[k][flags]
                    assert (sides[ids]==half).all() and all(len(set(x))==8 for x in ids)
                    pooled[half].update(ids.flatten())
                length=lambda x:np.linalg.norm(stats[x][flags].astype(float)-native[flags],axis=1)
                assert np.max(np.abs(length('aim')-length('sham')))<2e-6
                assert np.array_equal(physical[flags],stats[mode.split('_')[0]][flags])
                tick+=1
                if t==100:
                    changes.append(stats['sham_seed'][flags])
        assert tick==50
    assert not pooled[0].intersection(pooled[1])
    assert np.all(changes[0]!=changes[3])
    assert np.array_equal(changes[0],changes[2])
    print('passed',d,a)
if __name__ == '__main__':
    for dims in ((2, 2), (29, 8), (69, 21), (28, 5), (40, 5)):
        run(*dims)
