"""One controlled retrieval experiment. The target z[t+25]-z[t] is the only held future input."""
import base64
import numpy as np
from scipy.spatial.distance import cdist
import hashlib

H=25
N=16
GRID=(.01,.1,1.,10.)
SEED=241224017
def coords(w):
    if w in (2,29,67,69):return [0,1]
    if w in (28,40):return [19,20,21]+([28,29,32,33,36,38] if w==40 else [])
    raise ValueError(w)
def normalized(fit):
    m=fit.mean(0)
    s=fit.std(0).clip(.01)
    return lambda x:(x-m)/s

def nearest(fit,episodes,query):
    selections=[];radii=[]
    for k in range(0,len(query),24):
        d=cdist(query[k:k+24],fit,metric='sqeuclidean')
        candidates=np.argpartition(d,127,axis=1)[:,:128]
        for row,sub in zip(d,candidates,strict=True):
            ordered=sub[np.argsort(row[sub],kind='stable')]
            chosen=np.sort(np.unique(episodes[ordered],return_index=True)[1])
            if len(chosen)<N:
                ordered=np.argsort(row,kind='stable')
                chosen=np.sort(np.unique(episodes[ordered],return_index=True)[1])
            match=ordered[chosen[:N]]
            assert len(match)==N
            selections.append(match)
            radii.append(row[match[-1]]**.5)
    return np.asarray(selections),np.asarray(radii)

def state_weights(x):
    prior=x[:,:N].mean(1,keepdims=True)
    c=(x-prior).astype('f8')
    X=c[:,:N]
    K=X@X.swapaxes(1,2)
    rhs=X@c[:,N:, :].swapaxes(1,2)
    E=np.trace(K,axis1=1,axis2=2).clip(min=1e-8)
    eye=np.eye(N)
    return np.stack([np.linalg.solve(K+s*E[:,None,None]*eye,rhs)[:,:,0] for s in GRID],1)

def make(raw_npz,fold):
    assert 0<=fold<5
    rng=np.random.default_rng(SEED+fold)
    with np.load(raw_npz,allow_pickle=False) as f:
        o,a=f['observations'],f['actions']
        end=np.flatnonzero(f['terminals'].reshape(-1))
    assert end[-1]+1==len(a)==len(o)
    start=np.r_[0,end[:-1]+1]
    ep=np.flatnonzero(end-start>=H+2)
    held,tune=[rng.permutation(ep[(ep-fold)%5==r])[:200] for r in (0,1)]
    donors=ep[(ep-fold)%5>=2]
    assert min(len(tune),len(held),len(donors))>=20
    sizes=(end-start-H-1)[donors]
    cum=sizes.cumsum()
    def draw(n):
        pick=rng.integers(cum[-1],size=n)
        pool=cum.searchsorted(pick,side='right')
        return start[donors[pool]]+2+pick-(cum-sizes)[pool]
    bank=draw(65536)
    z=o[:,coords(o.shape[1])].copy()
    delta=z[bank+H].astype(float)-z[bank]
    norm_z=normalized(z[bank].astype(float))
    norm_d=normalized(delta)
    sd=delta.std(0).clip(.01)
    median=np.median(np.linalg.norm(delta/sd,axis=1))
    episodes=np.r_[tune,held]
    trials=rng.integers(start[episodes,None]+2,end[episodes,None]-H+1,size=(len(episodes),64))
    values=np.linalg.norm((z[trials+H].astype(float)-z[trials])/sd,axis=2)
    ok=values>median
    ix=np.where(ok.any(1),ok.argmax(1),values.argmax(1))
    query=trials[np.arange(len(ix)),ix]
    assert np.array_equal(end.searchsorted(query+H),episodes)
    assert np.array_equal(end.searchsorted(query-2),episodes)
    def desc(at):
        return np.column_stack((norm_z(z[at]),norm_d(z[at+H].astype(float)-z[at])))/np.sqrt(len(sd))
    ids,rad=nearest(desc(bank),end.searchsorted(bank),desc(query))
    d=bank[ids]
    decoy=draw(len(episodes))
    goal=d[:,0]+H
    assert np.all(np.diff(np.sort(end.searchsorted(d),axis=1),axis=1)>0)
    for off in (-2,0,H):
        assert np.isin(end.searchsorted(d+off),donors).all()
        assert np.isin(end.searchsorted(decoy+off),donors).all()
    def hist(t):
        return np.concatenate([o[t],o[t]-o[t-1],o[t-1]-o[t-2],a[t-1],a[t-2]],axis=-1).astype('f8')
    allrows=np.column_stack([d,query])
    normal=normalized(hist(bank))
    weights=state_weights(normal(hist(allrows)))
    state=np.asarray(o[allrows],dtype='f4')
    objectives=np.asarray(o[np.stack((goal,decoy),axis=1)],dtype='f4')
    return dict(fold=fold,tune=len(tune),n=len(episodes),state=state,goals=objectives,
       goal_index=goal,decoy=decoy,weights=weights.astype('f4'),episode=episodes,time=query,
       command=a[allrows].astype('f4'),rows=d,train_ep=end.searchsorted(d),decoy_ep=end.searchsorted(decoy),
       radius=rad,above=ok.any(1),bank_sha=hashlib.sha256(bank.tobytes()).hexdigest(),
       input_sha=hashlib.sha256(state.tobytes()+objectives.tobytes()).hexdigest())

def encode(arr):
    return base64.b64encode(np.asarray(arr,dtype='<f4').tobytes()).decode('ascii')

def evaluate(panel,algo,actor):
    state=panel['state']
    n=panel['n']
    assert state.shape[:2]==(n,N+1)
    features=[]
    for side in (0,1):
        given=np.broadcast_to(panel['goals'][:,side,None],state.shape)
        xs,gs=[q.reshape(-1,q.shape[-1]) for q in (state,given)]
        calls=[]
        for i in range(0,len(xs),170):
            ids=np.minimum(i+np.arange(170),len(xs)-1)
            v=np.asarray(actor(xs[ids],gs[ids]),dtype='f4')
            assert v.shape==(170,panel['command'].shape[-1]) and np.abs(v).max()<=1.0001
            calls.append(v)
        features.append(np.vstack(calls)[:len(xs)].reshape(n,N+1,-1))
    x=np.stack(features,axis=1)
    blocks=[]
    for m in range(10):
        idx=np.arange(m,n,10)
        b=dict(algo=algo,fold=int(panel['fold']),n=n,tune=panel['tune'],batch=170,dim=x.shape[-1],
               bank_sha=panel['bank_sha'],input_sha=panel['input_sha'],calls=2*len(calls),
               features=encode(x[idx]),index=idx.tolist())
        if algo=='hiql':
            for key in ('episode','time','radius','above','rows','train_ep','goal_index','decoy','decoy_ep'):
                b[key]=panel[key][idx].tolist()
            for key in ('command','weights'):
                b[key]=encode(panel[key][idx])
        blocks.append(b)
    return blocks
