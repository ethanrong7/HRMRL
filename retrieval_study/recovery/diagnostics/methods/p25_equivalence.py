"""Controlled actor-input diagnostic. The simulator goal is untouched."""
import numpy as np

class Controller:
    def __init__(self, obs_train, act_train, terminals, seed):
        assert seed==241224
        w=obs_train.shape[-1]
        if w in (29,67,69):
            self.replace=slice(2,None)
            self.rank=[0,1]
        elif w in (28,40):
            self.replace=slice(0,19)
            self.rank=[19,20,21]+([29,33,36,38] if w==40 else [])
        else:
            raise ValueError(f"No registered robot-only alternative for {w} channels")
        self.keep=np.ones(w,dtype=bool)
        self.keep[self.replace]=False
        assert self.keep[self.rank].all()
        ends=np.flatnonzero(terminals)
        assert len(ends)>=16 and ends[-1]+1==len(obs_train)
        a,b,c=np.random.SeedSequence(241224025).spawn(3)
        ids=np.random.default_rng(a).integers(np.r_[0,1+ends[:-1]],1+ends)
        self.saved=obs_train[ids].astype(np.float64)
        self.random_seed=b
        self.shuffle_seed=c
        self.pos=self.saved[:,self.rank]
        self.sd=self.pos.std(0).clip(.01)
        self.stats=dict(rows=ids.tolist(),rank=self.rank,scales=self.sd.tolist())

    def reset(self,initial_obs,goals):
        self.base=goals.copy()
        self.base.setflags(write=False)
        self.init=initial_obs.copy()
        self.idx=np.arange(len(goals))
        self.random=np.random.default_rng(self.random_seed).integers(len(self.saved),size=len(goals))
        self.local=np.random.default_rng(self.shuffle_seed).integers(1,16,size=len(goals))
        self.fixed=None

    def populate(self,mode):
        order=np.argsort(np.linalg.norm((self.pos[None]-self.base[:,None,self.rank])/self.sd,axis=-1),
                         axis=1,kind='stable')
        random_rank=np.argmax(order==self.random[:,None],axis=1)
        rank=dict(near=np.zeros_like(self.idx),far=np.full_like(self.idx,len(self.saved)-1),
                  random=random_rank,shuffle=self.local,initial=-np.ones_like(self.idx))[mode]
        src=self.init if mode=='initial' else self.saved[order[self.idx,rank]]
        fixed=self.base.copy()
        fixed[:,self.replace]=src[:,self.replace]
        assert np.isfinite(fixed).all()
        fixed.setflags(write=False)
        self.fixed=fixed
        self.mode=mode
        self.ranks=rank

    def propose(self,t,obs,goals,active,native_actions,mode):
        n=len(goals)
        out=np.full_like(goals,np.nan)
        meta={'offered':np.zeros(n,dtype=bool)}
        if t<50:
            return out,None,meta
        if t==50:
            assert self.fixed is None
            self.populate(mode)
            meta.update(offered=active.copy(),native_goal=self.base,rank=self.ranks)
        assert mode==self.mode and np.array_equal(self.base,goals)
        out[active]=self.fixed[active]
        assert np.array_equal(out[active][:,self.keep],goals[active][:,self.keep])
        return out,None,meta
