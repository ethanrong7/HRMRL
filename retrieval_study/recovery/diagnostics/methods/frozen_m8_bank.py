"""Phase-free same-episode carry/movement hindsight bank and support calibration."""
import numpy as np
from scipy.spatial import cKDTree

OFFSETS=(10,20,30,40)
K=16
CALIBRATION_SEED=2026122480
CALIBRATION_N=2048


def feature(obs,delta):
    return np.concatenate([obs[...,21:22], delta, obs[...,17:18]/6,
                           obs[...,12:15]-obs[...,19:22],obs[...,18:19]],axis=-1).astype(np.float32)


class MovementBank:
    def __init__(self, observations, actions, terminals):
        self.obs = np.asarray(observations, dtype=np.float32)
        self.actions = np.asarray(actions, dtype=np.float32)
        terminals = np.asarray(terminals).reshape(-1)
        if (self.obs.ndim != 2 or self.obs.shape[0] != len(terminals)
                or self.obs.shape[1] not in (28, 40) or self.actions.shape != (len(terminals), 5)):
            raise ValueError('Expected archived Cube or Scene training rows and five action dimensions')
        assert terminals[-1]==1 and np.isin(terminals,[0,1]).all()
        assert np.isfinite(self.obs).all() and np.isfinite(self.actions).all() and np.max(np.abs(self.actions))<=1+1e-5
        ends=np.flatnonzero(terminals);starts=np.r_[0,ends[:-1]+1];cube=self.obs[:,19:22]
        rows=[];targets=[];episodes=[]
        for offset in OFFSETS:
            idx=np.flatnonzero(np.linalg.norm(cube[offset:]-cube[:-offset],axis=-1)>=.2)
            tgt=idx+offset;episode=np.searchsorted(ends,idx,side='left')
            valid=tgt<=ends[episode];idx,tgt,episode=idx[valid],tgt[valid],episode[valid]
            assert (idx>=starts[episode]).all() and (tgt<=ends[episode]).all() and not terminals[idx].any()
            rows.append(idx.astype(np.int32));targets.append(tgt.astype(np.int32));episodes.append(episode.astype(np.int32))
        self.rows=np.concatenate(rows);self.targets=np.concatenate(targets);self.episodes=np.concatenate(episodes)
        self.features=feature(self.obs[self.rows],cube[self.targets]-cube[self.rows]);self.tree=cKDTree(self.features)
        gen=np.random.default_rng(CALIBRATION_SEED)
        calib=gen.choice(len(self.rows),size=CALIBRATION_N,replace=False)
        distances=[]
        for i in range(0,len(calib),64):
            ix=calib[i:i+64]
            neighbors,d=self.neighbors(self.features[ix],self.episodes[ix]);distances.extend(d[:,-1].tolist())
            assert not np.any(self.episodes[neighbors]==self.episodes[ix,None])
        self.calib=calib;self.calibration_distances=np.asarray(distances)
        self.threshold=float(np.quantile(self.calibration_distances,.95))
        self.receipt=dict(raw_rows=len(self.obs),raw_episodes=len(ends),segments=len(self.rows),eligible_episodes=int(len(np.unique(self.episodes))),
                          offsets=OFFSETS,segment_counts={str(k):len(v) for k,v in zip(OFFSETS,rows,strict=True)},
                          calibration_seed=CALIBRATION_SEED,calibration_queries=CALIBRATION_N,support_threshold=self.threshold,
                          calibration_d16_quantiles=np.quantile(self.calibration_distances,[0,.5,.95,1]).tolist())

    def rank_unique(self,point,ids,excluded):
        if excluded>=0:ids=ids[self.episodes[ids]!=excluded]
        if not len(ids):return ids
        d=np.linalg.norm(self.features[ids]-point,axis=-1)
        ranked=ids[np.lexsort((self.targets[ids],self.rows[ids],d))]
        _,first=np.unique(self.episodes[ranked],return_index=True)
        return ranked[np.sort(first)][:K]

    def neighbors(self,points,exclude=None):
        if exclude is None:exclude=np.full(len(points),-1,dtype=np.int32)
        _,ids=self.tree.query(points,k=min(256,len(self.rows)),workers=1)
        out=[]
        for point,near,excluded in zip(points,ids,exclude,strict=True):
            chosen=self.rank_unique(point,near,int(excluded))
            if len(chosen)<K:
                _,near=self.tree.query(point,k=min(4096,len(self.rows)),workers=1)
                chosen=self.rank_unique(point,near,int(excluded))
            if len(chosen)<K:
                chosen=self.rank_unique(point,np.arange(len(self.rows)),int(excluded))
            assert len(chosen)==K and len(np.unique(self.episodes[chosen]))==K
            out.append(chosen)
        out=np.stack(out)
        return out,np.linalg.norm(self.features[out]-points[:,None],axis=-1)

    def query(self,obs,goal):
        p=feature(obs,goal[...,19:22]-obs[...,19:22]);ids,dist=self.neighbors(p)
        a=np.clip(self.actions[self.rows[ids]],-1,1)
        s=np.sort(a,axis=1)
        lo=s[:,7:8];hi=s[:,8:9]
        loo=np.where(a<=lo,hi,lo)
        loo_error=np.sum((loo-a)**2,axis=-1).mean(axis=-1)
        return dict(ids=ids,rows=self.rows[ids],targets=self.targets[ids],dist=dist,actions=a,
                    proposal=np.median(a,axis=1).astype(np.float32),loo_error=loo_error,supported=dist[:,-1]<=self.threshold)
