"""Separate the actuator residual outside a finite menu from ordinary goal steering."""
from time import perf_counter
import numpy as np
from .legacy import Controller as Baseline

SEED = 241224023
K = 16
MODES=('goal','direct','projected','scalar','rotate','missing')

def project(v,d):
    """Minimum-norm point in conv(v-d), active set with affine minimizers."""
    x=np.asarray(v,float)-np.asarray(d,float)
    active=[int(np.argmin(np.sum(x*x,axis=1)))]
    w=np.ones(1)
    for _ in range(96):
        r=w@x[active]
        candidate=x@r
        new=int(np.argmin(candidate))
        gap=float(r@r-candidate[new])
        if gap <= 1e-9:
            coeff=np.zeros(len(x))
            coeff[active]=w
            return coeff@v,coeff,max(0.,gap)
        if new in active:
            break
        active.append(new)
        w=np.append(w,0.)
        while True:
            s=x[active]
            if len(s)==1:
                w=np.ones(1)
                break
            part=np.linalg.lstsq((s[1:]-s[0]).T,-s[0],rcond=1e-13)[0]
            trial=np.concatenate(([1.-part.sum()],part))
            if trial.min()>=-1.e-12:
                w=np.maximum(trial,0.)
                w/=w.sum()
                break
            bad=trial< -1.e-12
            alpha=np.min(w[bad]/(w[bad]-trial[bad]))
            w=w+alpha*(trial-w)
            retain=w>1.e-12
            active=[a for k,a in enumerate(active) if retain[k]]
            w=w[retain]
            w/=w.sum()
    raise RuntimeError('Uncertified projection')

def choices(v,d):
    a=v[0]
    q,w,gap=project(v,d)
    sham=a+np.roll(v-a,1,axis=1)
    p,c,gap2=project(sham,d)
    residual=d-q
    proposed=np.clip(a+residual,-1.,1.)
    diff=d-a
    length=np.linalg.norm(diff)
    step=np.linalg.norm(proposed-a)
    if step>length+2.e-7:
        raise ValueError('Residual exceeds replay difference')
    fraction=min(step/length,1.) if length>0 else 0.
    opts=dict(goal=a,direct=d,projected=q,scalar=a+fraction*diff,
              rotate=np.clip(a+d-p,-1.,1.),missing=proposed)
    return opts,w,c,max(gap,gap2),length,step

class Controller:
    def __init__(self,obs_train,act_train,terminals,seed):
        self.base=Baseline(obs_train,act_train,terminals,seed)
        rng=np.random.default_rng(SEED)
        ends=np.flatnonzero(terminals)
        beginnings=np.r_[0,ends[:-1]+1]
        which=rng.choice(len(ends),size=K,replace=False)
        rows=rng.integers(beginnings[which],ends[which]+1)
        self.bank=obs_train[rows].copy()
        self.stats=dict(self.base.stats,goal_rows=rows.tolist(),goal_episodes=which.tolist())
        self.extras={}

    def reset(self,initial_obs,goals):
        self.base.reset(initial_obs,goals)
        self.fresh=np.ones(len(goals),dtype=bool)
        self.mode=None

    def predict(self,x,g):
        now=perf_counter()
        out=np.clip(self.actor(x,g),-1.,1.)
        self.cost['extra_seconds']+=perf_counter()-now
        self.cost['extra_rows']+=len(x)
        self.cost['extra_calls']+=1
        return out

    def propose(self,t,obs,goals,active,native_actions,mode):
        if self.mode is None:
            assert mode in MODES and mode not in self.extras
            self.mode=mode
            self.cost=dict(extra_seconds=0.,extra_rows=0,extra_calls=0,supported_commands=0,
                           scalar_diff=0,clamped=0,length_sum=0.,step_sum=0.,gap_max=0.,
                           inside=0,vertices=0)
            self.extras[mode]=self.cost
        assert mode==self.mode
        targets,physical,meta,_=self.base.propose(t,obs,goals,active,native_actions,'direct')
        held=np.flatnonzero(np.isfinite(physical).all(1))
        n,m=native_actions.shape
        output=np.full_like(native_actions,np.nan)
        # Only retain a complete witness for the first supported step in each episode.
        sent=self.fresh & np.isfinite(physical).all(1)
        meta['first_witness']=sent.copy()
        meta['first_event']=meta['offered'].copy()
        meta['offered']=meta['offered']|sent
        if sent.any():
            meta.update(vertices=np.zeros((n,K+2,m)),weights=np.zeros((n,K+2)),
                        rotated_weights=np.zeros((n,K+2)),desired=np.zeros((n,m)))
        if len(held):
            requested=goals.copy()
            flags=np.isfinite(targets).all(1)
            requested[flags]=targets[flags]
            base=native_actions.copy()
            if np.any(flags):
                cmd=self.predict(obs,requested)
                base[flags]=cmd[flags]
            batch=next(s for s in (1,3,6,10) if s>=len(held))
            ids=np.resize(held,batch)
            menu=self.predict(np.repeat(obs[ids],K,axis=0),np.tile(self.bank,(batch,1)))
            menu=menu.reshape(batch,K,m)
            for j,i in enumerate(held):
                v=np.vstack((base[i],native_actions[i],menu[j])).astype(float)
                d=physical[i].astype(float)
                opts,w,c,gap,length,step=choices(v,d)
                if mode!='goal':
                    output[i]=opts[mode]
                self.cost['supported_commands']+=1
                self.cost['scalar_diff']+=int(np.linalg.norm(opts['scalar']-opts['missing'])>1e-5)
                self.cost['clamped']+=int(np.linalg.norm(d-opts['projected'])>step+1.e-6)
                self.cost['inside']+=int(np.linalg.norm(d-opts['projected'])<=1.e-5)
                self.cost['vertices']+=int(np.sum(w>1.e-6))
                self.cost['length_sum']+=float(length)
                self.cost['step_sum']+=float(step)
                self.cost['gap_max']=max(gap,self.cost['gap_max'])
                if sent[i]:
                    meta['vertices'][i]=v
                    meta['weights'][i]=w
                    meta['rotated_weights'][i]=c
                    meta['desired'][i]=d
            self.fresh[sent]=False
        return targets,output,meta
