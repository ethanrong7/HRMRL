"""Test transfer from a single real attempt to disjoint demonstrated histories."""
import hashlib
from time import perf_counter

import numpy as np

from .legacy import Controller as Base, WINDOW
from .effectbank import (_inputs, _moving_segments, _fit_sample, NEIGHBORS, QUERY_LIMIT)
from .representation import represent
from .p26_rank import features, scores

MODES = ('direct','near','random','raw','shift','passive','paired')
K = 11
SEED = 241224026


def digest(x):
    x = np.ascontiguousarray(x)
    h = hashlib.sha256(repr((x.shape,x.dtype.str)).encode())
    h.update(x.tobytes())
    return h.hexdigest()


def scale(x):
    # Chunking bounds temporary memory for the Humanoid archive.
    s = np.zeros(x.shape[1])
    q = np.zeros_like(s)
    for i in range(0,len(x),16384):
        y = x[i:i+16384].astype(float)
        s += y.sum(0)
        q += (y*y).sum(0)
    std = np.sqrt(np.maximum(0.,q/len(x) - (s/len(x))**2))
    return np.where(std>1.e-7, std, 1.)


def candidates(index, query):
    """Mirror the original nearest-distinct retrieval, including exact fallback."""
    cap = min(QUERY_LIMIT, len(index.actions))
    k = min(2*NEIGHBORS,cap)
    while True:
        distances, idx = index.tree.query(query,k=k)
        _, first = np.unique(index.episode[idx], return_index=True)
        if len(first) >= NEIGHBORS:
            pick = np.sort(first)[:NEIGHBORS]
            return idx[pick], distances[pick[-1]]
        if k == cap:
            break
        k = min(2*k,cap)
    # This branch is called only after legacy has queried the identical point.
    if index._episode_trees is None:
        raise ValueError("Legacy fallback unavailable")
    parts = [tree.query(query) for tree,_ in index._episode_trees]
    d = np.asarray([v[0] for v in parts])
    pick = np.argsort(d,kind='stable')[:NEIGHBORS]
    return np.asarray([index._episode_trees[j][1][parts[j][1]] for j in pick]), d[pick[-1]]


def choose(first, passive, donors, commands, t, slot):
    values = scores(first, passive, donors)
    n = len(commands)
    assert n >= 4 and all(np.isfinite(s).all() for s in values.values())
    order = {k:np.argsort(-s,kind='stable') for k,s in values.items()}
    order['near'] = np.arange(n)
    order['random'] = np.random.default_rng([SEED,slot,t]).permutation(n)
    pool = {k:v[:n//2] for k,v in order.items()}
    med = {k:np.median(commands[v].astype(float),axis=0).astype(np.float32) for k,v in pool.items()}
    return values, pool, med


class Controller:
    def __init__(self,obs_train,act_train,terminals,seed):
        self.base = Base(obs_train,act_train,terminals,seed)
        b = self.base.bank
        # Recover row IDs from the exact archived sample. Never infer provenance
        # by nearest feature match, which is ambiguous for tied rows.
        z,c,a,ends,eps = _inputs(self.base.z,self.base.c,act_train,terminals)
        rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(3)[0])
        roster = _moving_segments(z,ends,eps,0,b._fit_end)
        rows,lags,_ = _fit_sample(roster,b.stats['fit_segments'],rng)
        del roster
        self.index = b._aware
        assert np.array_equal(eps[rows],self.index.episode)
        assert np.array_equal(a[rows],self.index.actions)
        assert np.array_equal(np.c_[c[rows],z[rows+lags]-z[rows]],self.index.tree.data)
        self.row = rows
        self.ep = eps[rows]
        self.sufficient = (rows >= np.r_[0,ends[:-1]+1][self.ep]+K)
        self.x,self.a = obs_train,act_train
        stop = int(ends[b._fit_end-1])+1
        self.xs,self.as_ = scale(obs_train[:stop]),scale(act_train[:stop])
        self.stats = dict(self.base.stats,history=K, eligible_donor_rows=int(self.sufficient.sum()),
                          additional_index_bytes=int(sum(u.nbytes for u in (self.row,self.ep,
                               self.sufficient,self.xs,self.as_))))
        self.extras = {}

    def reset(self,initial_obs,goals):
        self.base.reset(initial_obs,goals)
        self.mode = None
        n = len(goals)
        self.n = n
        self.first = np.full(n,-1)
        self.second = np.full(n,-1)
        self.changed = np.zeros(n,bool)
        self.eligible = np.zeros(n,bool)
        self.used = [set() for i in range(n)]
        self.live = [None]*n
        self.passive = [None]*n
        self.r_x = np.zeros((n,K,self.x.shape[-1]))
        self.r_a = np.zeros((n,K,self.a.shape[-1]))
        self.fx = np.zeros((n,WINDOW+1,self.x.shape[-1]))
        self.fa = np.zeros((n,WINDOW,self.a.shape[-1]))
        self.energy = np.zeros((n,WINDOW))
        self.next = 0

    def observe(self,t,obs,native,current,active):
        if t != self.next:
            raise ValueError('Missing actual command')
        self.next += 1
        self.r_x[:,t%K] = obs
        self.r_a[:,t%K] = current
        for i in np.flatnonzero(active & (self.first>=0) & (t<self.first+WINDOW)):
            j = t-self.first[i]
            self.fx[i,j] = obs[i]
            self.fa[i,j] = current[i]
            self.energy[i,j] = np.sum((current[i].astype(float)-native[i])**2)
            self.changed[i] |= bool(np.any(current[i]!=native[i]))

    def evidence(self,t,i,x):
        assert t>=self.first[i]+2*WINDOW
        energy = np.convolve(self.energy[i],np.ones(K),mode='valid')
        j = int(energy.argmax())
        assert energy[j]>0
        self.live[i] = features(self.fa[i,j:j+K]/self.as_,self.fx[i,j:j+K+1]/self.xs)
        ix = np.arange(t-K,t)%K
        self.passive[i] = features(self.r_a[i,ix]/self.as_,np.vstack((self.r_x[i,ix],x))/self.xs)
        self.cost['peak_offsets'][i] = j
        self.cost['excluded_episodes'][i] = len(self.used[i])

    def verify_donors(self,z,c,i,command,gap):
        query = np.r_[c[i],self.base.subgoal[i]-z[i]]
        ids,d = candidates(self.index,query)
        # Legacy predicts in double storage but median dtype follows stored action.
        check = np.median(self.index.actions[ids],axis=0).astype(np.float32)
        if not np.isclose(d,gap,rtol=1.e-6,atol=1.e-7) or not np.array_equal(check,command):
            raise ValueError(f'Legacy pool mismatch {d} vs {gap}, command {check} vs {command}')
        return ids

    def rerank(self,ids,i,t,obs,old):
        keep = [k for k in ids if self.sufficient[k] and self.ep[k] not in self.used[i]]
        self.cost['supported_second'][i] += 1
        if len(keep)<4:
            return old
        src = self.row[keep]
        ep = self.ep[keep]
        assert len(set(ep))==len(src) and not set(ep).intersection(self.used[i])
        past = src[:,None] + np.arange(-K,1)
        donors = features(self.a[past[:,:-1]]/self.as_,self.x[past]/self.xs)
        values,pool,options = choose(self.live[i],self.passive[i],donors,self.a[src],t,i)
        out = old if self.mode=='direct' else options[self.mode]
        command = np.clip(out,-1,1)
        default = np.clip(old,-1,1)
        diff = float(np.linalg.norm(command.astype(float)-default))
        r = self.cost
        r['decisions'][i] += 1
        r['differences'][i] += int(diff>0)
        r['l2_change'][i] += diff
        r['paired_vs_shift'][i] += int(np.any(options['paired']!=options['shift']))
        r['pool_total'][i] += len(src)
        if r['prefix_rows'][i] is None:
            r['prefix_rows'][i] = dict(t=int(t),state_sha=digest(obs[i]),
                pool_sha=digest(np.c_[src,ep]),scores_sha=digest(np.stack([values[v] for v in sorted(values)])),
                source=src.tolist(),episodes=ep.tolist(),excluded=sorted(map(int,self.used[i])),
                values={k:v.tolist() for k,v in values.items()},subset={k:v.tolist() for k,v in pool.items()},
                commands={k:v.tolist() for k,v in options.items()},direct=old.tolist(),output=out.tolist())
        return out

    def propose(self,t,obs,goals,active,native_actions,mode):
        if self.mode is None:
            assert mode in MODES and mode not in self.extras
            self.mode = mode
            self.cost = {k:[0]*self.n for k in ('decisions','differences','l2_change','peak_offsets',
                'excluded_episodes','paired_vs_shift','supported_second','pool_total')}
            self.cost.update(eligible_rows=[False]*self.n,prefix_rows=[None]*self.n,ranking_seconds=0.)
            self.extras[mode] = self.cost
        assert mode==self.mode and self.next==t
        targets,cmd,meta,_ = self.base.propose(t,obs,goals,active,native_actions,'direct')
        tic = perf_counter()
        event = meta['offered']
        first = event & (self.first==-1)
        second = event & ~first & (self.second==-1)
        self.first[first] = t
        self.second[second] = t
        self.eligible[second] = self.changed[second] & (t+WINDOW<=self.horizon)
        meta['second'] = second
        meta['eligible'] = self.eligible.copy()
        finish = active & (self.first>=0) & (t==self.first+WINDOW)
        self.fx[finish,WINDOW] = obs[finish]
        for i in np.flatnonzero(second & self.eligible):
            self.cost['eligible_rows'][i] = True
            self.evidence(t,i,obs[i])
        one = active & (self.first>=0) & (t<self.first+WINDOW)
        two = active & self.eligible & (t<self.second+WINDOW)
        rows = np.flatnonzero((one|two) & np.isfinite(cmd).all(1))
        if len(rows) or np.any(first & meta['spatial']):
            z,c = represent(obs)
            for i in np.flatnonzero(first & meta['spatial']):
                d,at = self.base.tree.query(c[i],k=min(len(self.base.src),512),distance_upper_bound=.75)
                at = np.atleast_1d(at)[np.isfinite(np.atleast_1d(d))]
                _,pos = np.unique(self.base.ep[at],return_index=True)
                self.used[i].update(self.base.ep[at[np.sort(pos)[:NEIGHBORS]]])
            for i in rows:
                ids = self.verify_donors(z,c,i,cmd[i],meta['distance'][i])
                if one[i]:
                    self.used[i].update(self.ep[ids])
                else:
                    cmd[i] = self.rerank(ids,i,t,obs,cmd[i])
        self.cost['ranking_seconds'] += perf_counter()-tic
        return targets,cmd,meta
