"""Test the value of displacement labels across disjoint physical donor pools."""
import hashlib
import numpy as np
from scipy.spatial import cKDTree
from .legacy import Controller as Base, WINDOW
from .representation import represent
from .p28_sham import command_with_fallback

SPLIT_SEED=241224028
MODES=('aim_a','blind_a','sham_a','aim_b','blind_b','sham_b')
K=8

def partition(n):
    order=np.random.default_rng(SPLIT_SEED).permutation(n)
    side=np.zeros(n,dtype=np.int8)
    side[order[n//2:]]=1
    return side

class Pool:
    def __init__(self,index,keep):
        self.episode=index.episode[keep]
        self.actions=index.actions[keep]
        self.tree=cKDTree(index.tree.data[keep])
        assert np.unique(self.episode).size>=K

    def nearest(self,x):
        k=min(32,self.tree.n)
        while True:
            _,ix=self.tree.query(x,k=k)
            _,first=np.unique(self.episode[ix],return_index=True)
            if len(first)>=K:
                selected=ix[np.sort(first)[:K]]
                return self.episode[selected],np.clip(np.median(self.actions[selected],axis=0),-1.,1.)
            if k==self.tree.n:
                raise ValueError("insufficient distinct episodes")
            k=min(self.tree.n,2*k)

class Controller:
    def __init__(self,obs_train,act_train,terminals,seed):
        self.base=Base(obs_train,act_train,terminals,seed)
        b=self.base.bank
        assert np.array_equal(b._aware.episode,b._blind.episode)
        assert np.array_equal(b._aware.actions,b._blind.actions)
        ids=partition(b._fit_end)
        self.pool=[[Pool(index,ids[index.episode]==side) for index in (b._aware,b._blind)]
                   for side in [0,1]]
        self.stats=dict(self.base.stats,split_seed=SPLIT_SEED,k_per_half=K,
          split_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
          split_rows=[int(p[0].tree.n) for p in self.pool])

    def reset(self,initial_obs,goals):
        self.base.reset(initial_obs,goals)
        self.mode=None
        self.left=np.full(len(goals),-1,dtype=int)
        self.destination=represent(goals)[0].copy()
        self.seed=[int.from_bytes(hashlib.sha256(x.tobytes()+g.tobytes()).digest()[:6],'big')
                   for x,g in zip(initial_obs,goals)]

    def propose(self,t,obs,goals,active,native,mode):
        assert mode in MODES
        if self.mode is None:
            self.mode=mode
        assert self.mode==mode
        pending=active & (self.left<0)
        previous=active & (self.left>=0) & (t<self.left+WINDOW)
        unused=(None,None,dict(offered=np.zeros_like(active)))
        if t==50:
            self.base.saved=represent(obs)[0].copy()
        if t<100 or not np.any(previous|pending):
            return unused
        z,c=represent(obs)
        if pending.any():
            # A spatial offer remains internal until it supports a physical action.
            _,phys,_,_=self.base.propose(t,obs,goals,pending,native,'direct')
            first=pending & np.isfinite(phys).all(1)
            self.left[first]=t
            self.destination[first]=self.base.subgoal[first]
        else:
            first=np.zeros_like(active)
        if not np.any(previous|first):
            return unused
        delta=self.destination-z
        _,ok,gap=self.base._commands(c,delta,previous|first)
        assert np.all(ok[first])
        if not ok.any():
            return unused
        part=int(mode.endswith('_b'))
        aware,blind=self.pool[part]
        m=dict(offered=ok,anchor=self.left,desired=self.destination,delta=delta,gap=gap,
               aim_ids=np.full((len(ok),K),-1),blind_ids=np.full((len(ok),K),-1),
               aim=np.zeros_like(native),blind=np.zeros_like(native),sham=np.zeros_like(native),
               fallback=np.zeros_like(ok),sham_seed=np.zeros(len(ok),dtype=np.int64))
        for i in np.flatnonzero(ok):
            m['aim_ids'][i],m['aim'][i]=aware.nearest(np.concatenate((c[i],delta[i])))
            m['blind_ids'][i],m['blind'][i]=blind.nearest(c[i])
            seed=(self.seed[i]<<14)+(t<<1)+part
            m['sham_seed'][i]=seed
            m['sham'][i],m['fallback'][i]=command_with_fallback(native[i],m['aim'][i],seed)
        physical=np.full_like(native,np.nan)
        physical[ok]=m[mode.split('_')[0]][ok]
        return None,physical,m
