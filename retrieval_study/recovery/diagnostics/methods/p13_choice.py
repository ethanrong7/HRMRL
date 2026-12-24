"""Episode cross-fitting on training archives. No simulator, goals or labels from evaluation."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from .effectbank import EffectBank
from .representation import represent

SEED=241224013
H=25
K=16
def coords(width):
    if width in (2,29,69,67):return [0,1]
    if width in (28,40):return [19,20,21]+([28,29,32,33,36,38] if width==40 else [])
    raise ValueError(width)

def scale(z):
    z=np.asarray(z,dtype='f8')
    return z.mean(axis=0),z.std(axis=0).clip(.01)*np.sqrt(z.shape[1])

def ridge(x,y,test):
    a=x.mean(0)
    b=y.mean(0)
    u=x-a
    w=np.linalg.solve(u.T@u+np.eye(x.shape[1]),u.T@(y-b))
    return (test-a)@w+b

def neighbors(x,ep,q):
    """Exact nearest 16 distinct episodes, no arbitrary within-episode weighting."""
    result=[]
    radii=[]
    for left in range(0,len(q),32):
        d=cdist(q[left:left+32],x,'sqeuclidean')
        order=np.argpartition(d,127,axis=1)[:,:128]
        for r,sub in zip(d,order,strict=True):
            inner=sub[np.argsort(r[sub],kind='stable')]
            j=np.sort(np.unique(ep[inner],return_index=True)[1])
            if len(j)<K:
                inner=np.argsort(r,kind='stable')
                j=np.sort(np.unique(ep[inner],return_index=True)[1])
            ids=inner[j[:K]]
            assert len(ids)==K
            result.append(ids)
            radii.append(r[ids[-1]]**.5)
    return np.array(result),np.array(radii)

def previous(obs,act,ends,starts,fit,states,goals,seed):
    lengths=np.cumsum((ends-starts+1)[fit])
    chosen=fit[:200][lengths[:200]<=250000]
    assert len(chosen)>20
    idx=np.concatenate([np.arange(starts[e],ends[e]+1) for e in chosen])
    terminal=np.isin(idx,ends[chosen])
    bank=EffectBank(*represent(obs[idx]),act[idx],terminal,seed,max_rows=40000)
    p,c=represent(states)
    desired=represent(goals)[0]-p
    estimate,_,supported=bank.query(c,desired)
    blind,_=bank._blind.predict(c)
    y=bank.mix*(estimate-blind)
    y[~supported]=0
    return y,supported,bank.mix

def make(raw_npz,fold):
    assert 0<=fold<5
    rng=np.random.default_rng([SEED,fold])
    with np.load(raw_npz,allow_pickle=False) as f:
        obs=f['observations']; act=f['actions']; ends=np.flatnonzero(f['terminals'].reshape(-1))
    c=coords(obs.shape[1])
    assert ends[-1]+1==len(obs)==len(act)
    p=obs[:,c].copy()
    starts=np.r_[0,ends[:-1]+1]
    ep=np.flatnonzero(ends-starts>=H+6)
    rel=(ep-fold)%5
    banks=[ep[np.isin(rel,j)] for j in [[1,2],[3,4]]]
    held=rng.permutation(ep[rel==0])[:200]
    count=len(held)//2
    assert count>=10 and min(map(len,banks))>K
    mapping=np.repeat(np.arange(len(ends)),ends-starts+1).astype(np.int32)
    def sample(e):
        lens=(ends-starts-H-5)[e]
        cum=lens.cumsum()
        take=rng.integers(0,cum[-1],32768)
        slot=cum.searchsorted(take,'right')
        return starts[e[slot]]+6+take-(cum-lens)[slot]
    a,b=map(sample,banks)
    assert not np.intersect1d(mapping[a],mapping[b]).size
    assert not np.intersect1d(mapping[np.r_[a,b]],held).size
    def blocks(t):return obs[t],p[t]-p[t-5],act[t-1]
    scales=list(map(scale,blocks(a)))
    def history(t):
        return np.concatenate([(z-m)/s for z,(m,s) in zip(blocks(t),scales,strict=True)],axis=-1)
    ha,hb=history(a),history(b)
    pair_list=[]
    for active in (1,0):
        perm=held[:2*count]
        draw=rng.integers(starts[perm,None]+6,ends[perm,None]-H+1,size=(2*count,64))
        left,right=np.split(draw,2)
        if active:
            speed=np.linalg.norm((p[left]-p[left-5])/scales[1][1],axis=2)
            li=left[np.arange(count),speed.argmax(1)]
        else:li=left[:,0]
        cost=cdist(history(li),history(right.ravel()),'sqeuclidean').reshape(count,count,64)
        ii,jj=linear_sum_assignment(cost.min(axis=2))
        ri=right[jj,cost[ii,jj].argmin(1)]
        pair=np.stack([li[ii],ri],axis=1)
        assert len(np.unique(mapping[pair]))==pair.size
        pair_list.append(pair)
    pairs=np.concatenate(pair_list)
    n=len(pairs)
    slots=np.repeat(pairs[:,:,None],2,axis=2).reshape(-1)
    target=np.repeat(pairs[:,None,:],2,axis=1).reshape(-1)+H
    assert np.all(mapping[slots]==mapping[slots+H])
    assert np.all(mapping[slots-6]==mapping[slots])
    assert np.all(np.isin(mapping[target],held))
    states=obs[slots]; goals=obs[target]
    hx=history(slots)
    pair_h=history(pairs)
    dif=lambda x:x[:,0]-x[:,1]
    out=dict(fold=fold,eligible=len(ep),total=len(ends),held=len(held),c=c,
             pairs=pairs,episodes=mapping[pairs],states=states,goals=goals,
             history_distance=np.linalg.norm(dif(pair_h),axis=1))
    for key,lag in [('truth',0),('lag',1)]:
        train=a-lag
        rows=pairs.ravel()-lag
        innov=act[rows]-ridge(history(train),act[train],history(rows))
        out[key]=dif(innov.reshape(n,2,-1))
    out['raw']=dif(act[pairs])
    x=np.r_[a,b]
    residual=act[x]-ridge(ha,act[a],np.concatenate((ha,hb)))
    old,old_support,mix=previous(obs,act,ends,starts,rng.permutation(np.concatenate(banks)),
                                 states,goals,SEED+fold)
    out.update(old=old,old_support=old_support,mix=mix)
    for lag,name in [(0,'now'),(2,'delay')]:
        def move(t):return p[t+H]-p[t+lag]
        da,db=move(a),move(b)
        dmean,sd=scale(da)
        want=(p[target]-p[slots+lag]-dmean)/sd
        query=np.column_stack((hx,want))
        separate=[]
        for idx,h,delta,other,check in [(a,ha,da,hb,db),(b,hb,db,ha,da)]:
            change=(delta-dmean)/sd
            learn=np.column_stack((h,change))
            verify=np.column_stack((other[:384],(check[:384]-dmean)/sd))
            ids,dst=neighbors(learn,mapping[idx],np.concatenate((query,verify)))
            radius=np.quantile(dst[len(query):],.95)
            nb=ids[:len(query)]
            scores=np.median(change[nb],axis=1)
            swapped=want.reshape(n,2,2,-1)[:,:,::-1].reshape(want.shape)
            right=np.linalg.norm(scores-want,axis=1)<np.linalg.norm(scores-swapped,axis=1)
            within=dst[:len(query)]<=radius
            separate.append(dict(med=np.median(act[idx[nb]],axis=1),
                    mean=np.mean(act[idx[nb]],axis=1),right=right,within=within,radius=radius))
        out[name]=separate
        if not lag:
            out['linear']=ridge((move(x)-dmean)/sd,residual,want)
            out['distance']=np.linalg.norm(np.diff(want.reshape(n,2,2,-1),axis=2)[:,0,0],axis=1)
    return out

def dot(x,y):return np.sum(x*y,axis=-1,keepdims=True)
def norm(x):return np.sqrt(dot(x,x))
def project(a,b,u):
    """Common component perpendicular to the actor's own goal response."""
    energy=dot(u,u)
    def residual(v):
        return v-u*np.divide(dot(v,u),energy,out=np.zeros_like(energy),where=energy>1e-12)
    x,y=residual(a),residual(b)
    conf=np.clip(2*dot(x,y)/np.maximum(dot(x,x)+dot(y,y),1e-12),0,1)
    mid=(x+y)/2
    new=mid*conf
    assert np.max(np.abs(dot(u,new)))<1e-5
    return new,mid,conf

def evaluate(panel,algo,actor):
    o,g=panel['states'],panel['goals']
    n=len(panel['pairs'])
    def ask(G):
        res=[]
        for i in range(0,len(G),10):
            j=np.minimum(i+np.arange(10),len(G)-1)
            v=np.asarray(actor(o[j],G[j]),dtype=float)
            assert v.shape==(10,panel['truth'].shape[1]) and np.abs(v).max()<=1.0001
            res.append(v)
        return np.concatenate(res)[:len(G)]
    def diff(y):
        z=y.reshape(n,2,2,-1)
        return z[:,:,0]-z[:,:,1]
    normal=ask(g)
    u=diff(normal)
    swapped=g.reshape(n,2,2,-1)[:,:,::-1].reshape(g.shape).copy()
    swapped[:,panel['c']]=g[:,panel['c']]
    cross=diff(ask(swapped))
    balanced=(u+cross)/2
    nuisance=(u-cross)/2
    def contrast(when):
        A,B=panel[when]
        a,b=map(lambda z:diff(z['med']),[A,B])
        inc,full,conf=project(a,b,u)
        flags={k:(A[k]&B[k]).reshape(n,4).all(axis=1) for k in ['right','within']}
        flags.update(support=flags['right']&flags['within'])
        return a,b,inc,full,conf,flags
    a,b,inc,plain,conf,flags=contrast('now')
    _,_,delayed,_,_,flags2=contrast('delay')
    extra=project(a,b,balanced)[0]
    amp=u*(norm(inc)/np.maximum(norm(u),1e-12))
    raw=(a+b)/2
    means=sum(diff(z['mean']) for z in panel['now'])/2
    old=diff(panel['old'])
    responses=dict(native=u,borrow=inc,unshrunk=plain,reverse=-inc,amp=amp,
                 amplified=u+amp,corrected=u+inc,bank=raw,mean=means,linear=diff(panel['linear']),
                 old=old,nuisance=nuisance,balanced=balanced,clean=extra,delay=delayed,
                 native_old=u*(1-panel['mix'])+old)
    prediction={k:v.mean(1) for k,v in responses.items()}
    # Store vectors for independent sign, magnitude, sham pair, support and error checks.
    rows=[]
    for i in range(n):
        row=dict(episode=panel['episodes'][i].tolist(),time=panel['pairs'][i].tolist(),
                active=bool(i<n//2),history=float(panel['history_distance'][i]),
                separation=float(panel['distance'][i]),conf=conf[i].ravel().tolist(),
                within=bool(flags['within'][i]),right=bool(flags['right'][i]),
                support=bool(flags['support'][i]),delay_support=bool(flags2['support'][i]),
                old_support=bool(panel['old_support'].reshape(n,4)[i].all()),
                command=panel['truth'][i].tolist(),lag=panel['lag'][i].tolist(),raw=panel['raw'][i].tolist(),
                pred={k:v[i].tolist() for k,v in prediction.items()},
                audit={k:v[i].tolist() for k,v in dict(a=a,b=b,u=u,inc=inc).items()})
        rows.append(row)
    return [dict(algo=algo,fold=panel['fold'],eligible=panel['eligible'],total=panel['total'],
                 held=panel['held'],calls=2*((len(g)+9)//10),cases=rows[i::10]) for i in range(10)]
