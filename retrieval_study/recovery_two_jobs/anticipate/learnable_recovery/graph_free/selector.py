"""Continuous regression on movements. No adjacency, value model or shortest-path search."""
from time import perf_counter
import numpy as np
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import splu

STEP=.75
LAG=10
STRIDE=5
RIDGE=1.e-4
MASS=.0025
CORNERS=np.array([[0,0],[0,1],[1,0],[1,1]],np.int64)
MODES=('main','reverse','symmetric','static','endpoint','visit','radial','random')


def starts(terminals,lag=LAG,stride=STRIDE):
    t=np.asarray(terminals).reshape(-1)
    if not len(t) or not t[-1] or not np.isin(t,[0,1]).all():
        raise ValueError('Need complete offline trajectories')
    end=np.flatnonzero(t)
    return np.concatenate([np.arange(i,j+1-lag,stride,dtype=np.int64) for i,j in zip(np.r_[0,end[:-1]+1],end)])


def features(x):
    a=np.asarray(x,dtype=np.float64)/STEP
    anchor=np.floor(a).astype(np.int64)
    frac=a-anchor
    ix=anchor[:,None,:]+CORNERS
    if (np.abs(ix)>1_000_000).any():
        raise ValueError('Invalid coordinates')
    keys=ix[:,:,0]*2_000_003+ix[:,:,1]
    w=np.where(CORNERS,frac[:,None,:],1.-frac[:,None,:])
    return keys,w


class Model:
    def __init__(self,xy,terminals,variant='main'):
        start=perf_counter()
        if variant not in MODES:
            raise ValueError(variant)
        self.variant=variant
        self.seconds=0.
        self.ncoef=self.storage=self.npairs=0
        self._last=None
        if variant in ('random','radial'):
            return
        xy=np.asarray(xy,dtype=np.float64)
        if xy.shape!=(len(terminals),2) or not np.isfinite(xy).all():
            raise ValueError('Expected finite XY')
        ix=starts(terminals)
        self.npairs=n=len(ix)
        if not n:
            raise ValueError('No within-trajectory pairs')
        rows=np.r_[ix,ix+LAG]
        keys,w=features(xy[rows])
        self.keys,loc=np.unique(keys,return_inverse=True)
        self.ncoef=m=len(self.keys)
        offsets=np.arange(0,len(rows)*4+1,4,dtype=np.int32)
        def design(v):
            return csr_matrix((v.ravel(),loc.ravel(),offsets),shape=(len(rows),m))
        if variant=='visit':
            # Isotropic gradient energy at observed positions, one global scale.
            scale=np.square(xy[ix+LAG]-xy[ix]).sum(axis=1).mean()/4.
            normal=0
            for axis in (0,1):
                grad=design((2*CORNERS[:,axis]-1)*w[:,:,1-axis]/STEP)
                normal=normal+scale*(grad.T@grad)
        else:
            z=design(w[:,:,0]*w[:,:,1])
            x,y=z[:n],z[n:]
            d=y-x
            normal=.5*(d.T@d)
            if variant!='static':
                normal=normal+.5*MASS*(x.T@x+y.T@y)
            if variant in ('main','reverse','endpoint'):
                cross=y.T@x
                normal=normal+(.5 if variant!='reverse' else -.5)*(cross-cross.T)
        normal=normal.tocsc()+eye(m,format='csc')*RIDGE
        normal.eliminate_zeros()
        self.factor=splu(normal,permc_spec='COLAMD')
        self.storage=self.keys.nbytes+sum(a.data.nbytes+a.indices.nbytes+a.indptr.nbytes for a in
                                        (self.factor.L,self.factor.U))+self.factor.perm_c.nbytes+self.factor.perm_r.nbytes
        self.seconds=perf_counter()-start

    def _lookup(self,q):
        k,w=features(q)
        ids=np.minimum(np.searchsorted(self.keys,k),len(self.keys)-1)
        return ids,(self.keys[ids]==k)*w[:,:,0]*w[:,:,1]

    def score(self,origin_xy,goal_xy,points_xy):
        pts=np.asarray(points_xy,dtype=np.float64).reshape(-1,2)
        if self.variant in ('radial','random'):
            return -np.linalg.norm(pts-goal_xy,axis=1)
        ids,w=self._lookup(np.vstack([origin_xy,goal_xy,pts]))
        rhs=np.zeros((self.ncoef,2))
        for j in (0,1):
            np.add.at(rhs[:,j],ids[j],w[j])
        sol=self.factor.solve(rhs)
        v=np.einsum('ij,ijk->ik',w,sol[ids])
        score=v[:,1].copy()
        if self.variant!='endpoint' and v[0,0]>1.e-14:
            score-=v[:,0]*(v[0,1]/v[0,0])
        if score[1]>1.e-14:
            score/=score[1]
        if not np.isfinite(score).all():
            raise FloatingPointError('Invalid regression scores')
        return score[2:]


class Selector:
    def __init__(self,path):
        with np.load(path,allow_pickle=False) as raw:
            self.xy=raw['observations'][:,:2].astype(np.float32,copy=True)
            self.ends=raw['terminals'].reshape(-1)
        self.models={}
        self.support=None

    def bind_support(self,support):
        self.support=support

    def prepare(self,variant):
        if variant not in self.models:
            self.models[variant]=Model(self.xy,self.ends,variant)
        return self.models[variant]

    def propose(self,state,native_goal,*,episode,variant,t,history):
        begin=perf_counter()
        model=self.prepare(variant)
        xy=state[:2]
        ids,gaps=self.support.candidates(xy)
        rows=self.support.rows[ids]
        pts=self.support.end_local[ids]
        diag=dict(menu_size=len(ids),actor_calls=0,actor_rows_padded=0,index_s=model.seconds,
                  array_factor_bytes=model.storage,ncoef=model.ncoef,pairs=model.npairs)
        if not len(ids):
            return None,dict(**diag,proposal_s=perf_counter()-begin)
        assert len(ids)<=16 and np.array_equal(self.xy[rows+50],pts)
        scores=model.score(xy,native_goal[:2],pts)
        j=(int(np.random.default_rng([int(episode['controller_seed']),len(history),83]).integers(len(ids)))
           if variant=='random' else int(np.argmax(scores)))
        return pts[j].copy(),dict(**diag,row=int(rows[j]),chosen=j,score=float(scores[j]),
            tied=bool(np.ptp(scores)==0),proposal_s=perf_counter()-begin)


def factory(dataset,training_path,actor):
    return Selector(training_path)
