"""Change only the source of the supported commands of an archived controller."""
import numpy as np
from .legacy import Controller as Base

MODES=('direct','goal','early','late','one','skip','pulseback','middle')

def borrow(mode, first, within):
    if mode=='direct': return np.ones_like(first)
    if mode=='goal': return np.zeros_like(first)
    if mode=='early': return within
    if mode=='late': return ~within
    if mode=='one': return first
    if mode=='skip': return ~first
    if mode=='pulseback': return first|~within
    if mode=='middle': return ~first&within
    raise ValueError(mode)

class Controller:
    def __init__(self,obs_train,act_train,terminals,seed):
        self.base=Base(obs_train,act_train,terminals,seed)
        self.stats=self.base.stats

    def reset(self,initial_obs,goals):
        self.base.reset(initial_obs,goals)
        self.until=np.full(len(goals),-1,dtype=int)
        self.mode=None

    def propose(self,t,obs,goals,active,native_actions,mode):
        if self.mode is None:
            self.mode=mode
        assert self.mode==mode
        targets,physical,meta,_=self.base.propose(t,obs,goals,active,native_actions,'direct')
        supported=np.isfinite(physical).all(1)
        assert not np.any(supported&~active)
        first=supported&(self.until==-1)
        self.until[first]=self.base.end[first]
        assert np.all(t<self.until[first])
        within=(t<self.until)
        take=borrow(mode,first,within)
        result=np.full_like(native_actions,np.nan)
        result[supported&take]=physical[supported&take]
        meta['first_event']=meta['offered'].copy()
        meta['first_witness']=first
        meta['offered']=first|meta['first_event']
        meta['window_end']=self.base.end.copy()
        return targets,result,meta
