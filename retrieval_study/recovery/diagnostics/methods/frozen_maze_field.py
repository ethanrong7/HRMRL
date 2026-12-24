"""Frozen candidate set, with temporal, visit-only and radial ranking controls."""
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from .potential import Potential, _hats, _array_bytes, SPACING, STRIDE, LAG, RIDGE, CORNERS


class Isotropic(Potential):
    """Ablate local transition pairing from the ranking energy."""
    def __init__(self, xy, terminals):
        start = perf_counter()
        ends = np.flatnonzero(terminals)
        src = np.concatenate([np.arange(i,j-LAG+1,STRIDE) for i,j in zip(np.r_[0,ends[:-1]+1],ends)])
        self.num_pairs = len(src)
        # Only the overall scale is calibrated from displacement, never its local direction.
        factor = np.mean(np.square(xy[src+LAG]-xy[src]).sum(axis=1))/4.
        visits = xy[np.r_[src, src+LAG]]
        keys, _ = _hats(visits)
        self._knots, inverse = np.unique(keys,return_inverse=True)
        offset = visits / SPACING - np.floor(visits/SPACING)
        gram = None
        for axis in (0,1):
            z = offset[:,1-axis,None]
            grad = (2*CORNERS[:,axis]-1)*np.where(CORNERS[:,1-axis], z, 1-z)/SPACING
            deriv = coo_matrix((grad.ravel(), (np.repeat(np.arange(len(visits)),4), inverse.ravel())),
                               shape=(len(visits),len(self._knots))).tocsr()
            m = deriv.T@deriv
            gram = m if gram is None else gram+m
        gram = (gram*factor).tocsc()
        gram.setdiag(gram.diagonal()+RIDGE)
        gram.eliminate_zeros()
        self._factor = splu(gram,permc_spec="COLAMD")
        self.factor_bytes = (_array_bytes(self._factor.L)+_array_bytes(self._factor.U)
                             + self._factor.perm_r.nbytes+self._factor.perm_c.nbytes)
        self.num_knots=len(self._knots)
        self.fit_s=perf_counter()-start


class Control:
    def __init__(self, observations, terminals):
        start=perf_counter()
        self.xy=np.ascontiguousarray(observations[:,:2],dtype=np.float64)
        terminals=np.asarray(terminals).reshape(-1)
        assert terminals[-1] and len(self.xy)==len(terminals)
        ends=np.flatnonzero(terminals)
        rows=np.arange(len(self.xy))
        self.episode=np.searchsorted(ends,rows)
        self.sources=rows[ends[self.episode]-rows>=50]
        self.menu_tree=cKDTree(self.xy[self.sources])
        self.menu_s=perf_counter()-start
        self.menu_bytes=sum(a.nbytes for a in (self.xy,self.episode,self.sources,self.menu_tree.data,self.menu_tree.indices))
        self.fields={'field':Potential(self.xy,terminals),'isotropic':Isotropic(self.xy,terminals)}

    def propose(self,state,native_goal,*,episode,variant,t,history):
        start=perf_counter()
        origin=state[:2]
        goal=native_goal[:2]
        rows=self.sources[self.menu_tree.query_ball_point(origin,.75)]
        distances=np.square(self.xy[rows]-origin).sum(axis=1)
        order=rows[np.lexsort((rows,distances))]
        first=np.unique(self.episode[order],return_index=True)[1]
        src=order[np.sort(first)[:16]]
        energy=self.fields.get(variant)
        if energy is None and variant!='radial':
            raise ValueError(variant)
        stats=dict(menu_size=len(src),actor_calls=0,actor_rows_padded=0,
                   index_s=self.menu_s+(energy.fit_s if energy else 0.),
                   array_factor_bytes=int(self.menu_bytes+(energy.factor_bytes if energy else 0)))
        if not len(src):
            return None,dict(**stats,proposal_s=perf_counter()-start)
        endpoints=self.xy[src+50]
        score=(energy.query(origin,goal,endpoints) if energy else -np.linalg.norm(endpoints-goal,axis=1))
        i=int(np.argmax(score))
        return endpoints[i].copy(),dict(**stats,proposal_s=perf_counter()-start,
                                        row=int(src[i]),score=float(score[i]),chosen=i)
