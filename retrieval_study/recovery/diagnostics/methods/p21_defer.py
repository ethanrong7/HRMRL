"""One temporary, component-selective goal intervention. No simulator/actor access."""
import numpy as np
from scipy.spatial import cKDTree

DURATION=50
CHECK=25
FUTURE=200

def coordinates(width):
    if width in (2,29,67,69):
        return np.array([0,1])
    if width in (28,40):
        return np.array([19,20,21]+([29,33,36,38] if width==40 else []))
    raise ValueError('Unrecognised observation schema')

def modify(goal,indices,values):
    changed=goal.copy()
    changed[indices]=values
    if len(goal)==40:
        for k in (29,33):
            assert changed[k] in (0,1)
            changed[k-1]=1-changed[k]
    return changed

def nearest_rows(tree,episodes,point):
    # Query until enough episodes, then include every tie at the boundary.
    amount=min(512,tree.n)
    while True:
        dist,idx=tree.query(point,k=amount)
        if len(np.unique(episodes[idx]))>=64 or amount==tree.n:break
        amount=min(amount*2,tree.n)
    all_idx=np.asarray(tree.query_ball_point(point,np.max(dist)+1e-11))
    dist2=np.square(tree.data[all_idx]-point).sum(1)
    ordered=all_idx[np.lexsort((all_idx,dist2))]
    distinct=np.unique(episodes[ordered],return_index=True)[1]
    return ordered[np.sort(distinct)[:64]]

def infer(s,w,e,x,g,rng):
    n,p=w.shape
    if n<16:return None
    a=np.maximum.reduce((s,e,np.broadcast_to(x,w.shape),np.broadcast_to(g,w.shape)))
    b=np.minimum.reduce((s,e,np.broadcast_to(x,w.shape),np.broadcast_to(g,w.shape)))
    r=np.maximum(0,np.column_stack((w-a,b-w)))
    valid=r>=.05
    eligible=np.flatnonzero(valid.sum(0)>=4)
    if not len(eligible):return None
    direction=eligible[r[:,eligible].mean(0).argmax()]
    k=direction%p
    supporters=np.flatnonzero(valid[:,direction])
    amps=r[supporters,direction]
    witness=supporters[np.argmin(abs(amps-np.median(amps)))]
    gain=abs(s-g)-abs(e-g)
    per= gain.sum(1)-gain[:,k]
    extent=r[:,direction]
    def cov(z):return float((extent-extent.mean())@(z-z.mean())/n)
    standard=cov(per)
    shifted=cov(np.roll(per,n//2))
    other=eligible[eligible!=direction]
    random_direction=rng.choice(other) if len(other) else direction
    kr=random_direction%p
    sample=np.flatnonzero(valid[:,random_direction])
    amount=abs(w[witness,k]-g[k])
    wr=sample[np.argmin(abs(abs(w[sample,kr]-g[kr])-amount))] if len(other) else witness
    return dict(k=int(k),rank=int(witness),sign=1 if direction<p else -1,
                kr=int(kr),rrank=int(wr),alternate=bool(len(other)),
                expected=standard,shuffled=shifted,votes=len(supporters),amplitude=float(extent[witness]),
                alternatives=len(eligible),size=float(amount),random_size=float(abs(w[wr,kr]-g[kr])),
                gain=per,extent=extent)

class Controller:
    def __init__(self,obs_train,act_train,terminals,seed):
        self.indices=coordinates(obs_train.shape[1])
        self.seed=seed
        self.raw=np.ascontiguousarray(obs_train[:,self.indices])
        self.sd=self.raw.std(0,dtype=float).clip(.01)
        ends=np.flatnonzero(terminals)
        rows=np.arange(0,len(terminals),5)
        ep=np.searchsorted(ends,rows)
        ok=rows+FUTURE<=ends[ep]
        self.rows=rows[ok];self.episode=ep[ok]
        self.tree=cKDTree(self.raw[self.rows]/self.sd)
        self.stats=dict(rows=len(self.rows),scale=self.sd.tolist(),axes=self.indices.tolist(),
            payload_bytes=sum(v.nbytes for v in (self.raw,self.sd,self.rows,self.episode,
                self.tree.data,self.tree.indices)),tree_nodes=self.tree.size)
    def reset(self,initial_obs,goals):
        self.dist=np.sum(abs(initial_obs[:,self.indices]-goals[:,self.indices])/self.sd,axis=1)
        self.when=np.full(len(goals),-1,dtype=int)
        self.wanted=goals.copy()
        self.rng=[np.random.default_rng(self.seed+i) for i in range(len(goals))]
        self.logs={}
    def choose(self,i,t,obs,goal,mode):
        x=obs[self.indices]/self.sd
        g=goal[self.indices]/self.sd
        group=nearest_rows(self.tree,self.episode,x)
        idx=self.rows[group]
        f=infer(*(self.raw[idx+off]/self.sd for off in (0,DURATION,FUTURE)),x,g,self.rng[i])
        if f is None:return
        k,j=f['k'],f['kr']
        r=idx[f['rank']]
        rand=idx[f['rrank']]
        mid=self.raw[r+DURATION].copy()
        one=goal[self.indices].copy()
        one[k]=mid[k]
        mix=mid.copy()
        mix[k]=goal[self.indices[k]]
        random=goal[self.indices].copy()
        random[j]=self.raw[rand+DURATION,j]
        options=dict(only=one,keep=mix,whole=mid,end=self.raw[r+FUTURE],random=random)
        self.when[i]=t
        self.wanted[i]=modify(goal,self.indices,options[mode])
        f.update(rows=idx,x=x,g=g,w=mid/self.sd,e=self.raw[r+FUTURE]/self.sd,
                 r=r,random_row=rand,radius=float(np.linalg.norm(self.tree.data[group[-1]]-x)))
        self.logs[i]=f
    def propose(self,t,obs,goals,active,native_actions,mode):
        if t and t%CHECK==0:
            dist=np.sum(abs(obs[:,self.indices]-goals[:,self.indices])/self.sd,axis=1)
            for i in np.flatnonzero(active&(self.when<0)&(dist>=self.dist)):
                self.choose(i,t,obs[i],goals[i],mode)
            self.dist=dist
        elapsed=t-self.when
        live=active&(self.when>=0)&(elapsed<DURATION)
        target=np.full_like(goals,np.nan)
        target[live]=self.wanted[live]
        sent=live&((elapsed==0)|(elapsed==DURATION-1))
        meta=dict(offered=sent)
        if sent.any():
            meta['now']=obs[:,self.indices]/self.sd
            for i in np.flatnonzero(sent):
                for name,v in self.logs[i].items():
                    if name not in meta:
                        meta[name]=np.zeros((len(goals),)+np.shape(v),dtype=np.asarray(v).dtype)
                    meta[name][i]=v
        return target,None,meta
