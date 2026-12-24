"""First-hit diagnostics using only training archives, disjoint at the episode level."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import csv
from hashlib import file_digest,sha256
import json
from pathlib import Path
import resource
import sys
from time import process_time

import numpy as np
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import selector
from selector import Model

SRC=Path(os.environ.get('HRMRL_SOURCE',os.environ.get('SRC',HERE.parents[6]/'RL-Project/HRMRL')))
PG='pointmaze-giant-navigate-v0'
PGS='pointmaze-giant-stitch-v0'
PLS='pointmaze-large-stitch-v0'
AG='antmaze-giant-navigate-v0'
ALS='antmaze-large-stitch-v0'
FILES={
PG:('retrieval_study/everyday_directions/recovery_study/private_inputs/hiql-directions-20261220-','1f9ccbee4632cf6c8e346c669de65d8b1e93e7cafdc24056a0d5bee5b0e24895'),
PGS:('../retrieval_study/discovery/loop/57_forks/data/','73cb5b24aad0328d1895f6ff1cc87d44cf4691917cacfec4c574a605538a79da'),
PLS:('../retrieval_study/data/','9add335e598e48ebc483447d61415a9755ffb738ddfc406cb9708b2a238992e8'),
AG:('../HRP/impls/exp/runs/cpu_repair/ogbench/','387791c414cfba2d77eda64a47f3b6db7950bdf146ae901e4f08c2c2f9e0f3aa'),
ALS:('../HRP/impls/exp/runs/cpu_repair/ogbench/','f688759187a2d193760eab70a66ec4f16aa5b20f953ebb63b1f1f4e8a5743cbf')}
VARIANTS=('main','reverse','symmetric','static','endpoint','visit','radial')
SEED=1963122414


def digest(path):
    with path.open('rb') as f:
        return file_digest(f,'sha256').hexdigest()


def read(ds):
    prefix,expected=FILES[ds]
    path=SRC/(prefix+ds+'.npz')
    if 'OGBENCH_DATASET_DIR' in os.environ:
        path=Path(os.environ['OGBENCH_DATASET_DIR'])/(ds+'.npz')
    assert digest(path)==expected
    with np.load(path,allow_pickle=False) as z:
        xy=z['observations'][:,:2].copy()
        t=z['terminals'].reshape(-1)
    assert xy.shape==(len(t),2) and np.isfinite(xy).all() and t[-1] and np.isin(t,[0,1]).all()
    return xy,t


def split(xy,t,seed):
    ends=np.flatnonzero(t)
    starts=np.r_[0,ends[:-1]+1]
    rng=np.random.default_rng(seed)
    partition=rng.permutation(len(ends))
    fit,queries,donors=map(np.sort,np.split(partition,[7*len(ends)//10,8*len(ends)//10]))
    memberships=np.repeat(np.arange(len(ends)),ends-starts+1)
    ix=np.isin(memberships,fit)
    assert t[ix].sum()==len(fit)
    candidates=np.concatenate([np.arange(starts[k],ends[k]+1-150,5) for k in donors])
    assert (memberships[candidates]==memberships[candidates+150]).all()
    rows=[]
    for k in queries:
        possible=np.arange(starts[k],ends[k]+1-150)
        far=possible[np.linalg.norm(xy[possible+150]-xy[possible],axis=1)>=3]
        n=min(len(far),500//len(queries))
        rows.extend(rng.choice(far,size=n,replace=False).tolist())
    rows=np.asarray(rows,dtype=int)
    assert (memberships[rows]==memberships[rows+150]).all()
    assert not np.isin(memberships[candidates],memberships[rows]).any()
    assert not ix[candidates].any() and not ix[rows].any()
    details=dict(fit_episodes=len(fit),query_episodes=len(queries),donor_episodes=len(donors),
                 fit_observations=ix.sum().item(),queries=len(rows),candidate_starts=len(candidates),
                 permutation_sha256=sha256(partition.tobytes()).hexdigest())
    return xy[ix],t[ix],candidates,rows,memberships,details


def menu(xy,bank,episode,tree,origin):
    cap=min(2048,len(bank))
    k=min(64,cap)
    while True:
        gaps,idx=tree.query(origin,k=k,distance_upper_bound=.75,workers=1)
        gaps,idx=map(np.atleast_1d,(gaps,idx))
        valid=np.isfinite(gaps)
        selected=bank[idx[valid]]
        ordered=selected[np.lexsort((selected,gaps[valid]))]
        moving=ordered[np.linalg.norm(xy[ordered+50]-origin,axis=1)>.03]
        first=np.unique(episode[moving],return_index=True)[1]
        matches=moving[np.sort(first)[:16]]
        if len(matches)==16 or k==cap or not valid.all():
            return matches
        k=min(cap,k*2)


def outcomes(paths,origin,goal,radius):
    def first(target,r):
        hit=np.linalg.norm(paths-target,axis=2)<=r
        return np.where(hit.any(axis=1),hit.argmax(axis=1),paths.shape[1])
    goal_t,back_t=first(goal,radius),first(origin,.75)
    assert np.linalg.norm(origin-goal)>radius+.75
    return goal_t,back_t


def concordance(scores,y):
    if not y.any() or y.all():
        return None
    dif=scores[y,None]-scores[~y][None,:]
    return float(((dif>0)+.5*(dif==0)).mean())


def run(ds):
    start=process_time()
    xy,t=read(ds)
    seed=[SEED,list(FILES).index(ds)]
    train,term,bank,queries,ep,meta=split(xy,t,seed)
    models={k:Model(train,term,k) for k in VARIANTS}
    tree=cKDTree(xy[bank])
    opts=(*VARIANTS,'uniform')
    choices={k:[] for k in opts}
    results={k:[] for k in opts}
    aucs={k:[] for k in opts}
    records=[]
    total=hits=backs=at_origin=at_goal=0
    links=set()
    donors=set()
    for i in queries:
        origin,goal=xy[i],xy[i+150]
        ids=menu(xy,bank,ep,tree,origin)
        row=dict(case=ds,start=int(i),episode=int(ep[i]),n=len(ids))
        if not len(ids):
            records.append(row)
            continue
        assert len(np.unique(ep[ids]))==len(ids)<=16
        pts=xy[ids+50]
        scores={k:m.score(origin,goal,pts) for k,m in models.items()}
        picked={k:int(np.argmax(v)) for k,v in scores.items()}
        for s in scores.values():
            assert len(s)==len(ids) and np.isfinite(s).all()
        paths=xy[ids[:,None]+50+np.arange(101)]
        g,r=outcomes(paths,origin,goal,1. if ds.startswith('point') else .5)
        y=g<r
        total+=len(ids)
        hits+=int(y.sum())
        backs+=int((r<g).sum())
        at_origin+=int((r==0).sum())
        at_goal+=int((g==0).sum())
        links.update(ids.tolist())
        donors.update(ep[ids].tolist())
        row.update(candidates=' '.join(map(str,ids)),first_goal=' '.join(map(str,g)),first_return=' '.join(map(str,r)))
        for k in opts:
            if k=='uniform':
                results[k].append(float(y.mean()))
                if y.any() and not y.all():
                    aucs[k].append(.5)
                continue
            j=picked[k]
            results[k].append(float(y[j]))
            choices[k].append(j)
            row[k]=j
            c=concordance(scores[k],y)
            if c is not None:
                aucs[k].append(c)
        records.append(row)
    ref=np.array(results['main'])
    summary=[]
    for k in opts:
        picked=np.array(results[k])
        chance=k=='uniform'
        after=np.array(aucs[k])
        assert len(picked)==len(ref) and len(aucs['main'])==len(aucs[k])
        summary.append(dict(case=ds,variant=k,query_count=len(queries),nonempty=len(ref),mixed=len(after),
            successes=round(float(picked.sum()),6),success_pct=round(float(picked.mean()*100),5),
            auc=round(float(after.mean()),6) if len(after) else None,
            main_delta_pp=round(float(100*(ref-picked).mean()),5),
            changed=None if chance else int(np.sum(np.array(choices['main'])!=choices[k])),
            main_wins=round(float(np.maximum(ref-picked,0).sum()),6),
            main_losses=round(float(np.maximum(picked-ref,0).sum()),6)))
    meta.update(dataset=ds,seed=seed,archive=FILES[ds][1],eligible=len(ref),total_candidates=total,
                unique_rows=len(links),unique_donors=len(donors),goal_first=hits,origin_first=backs,
                neither=total-hits-backs,immediate_origin=at_origin,immediate_goal=at_goal,
                fitted_pairs=models['main'].npairs,feature_count=models['main'].ncoef,
                cpu_s=round(process_time()-start,4))
    print(ds,'mixed',len(aucs['main']),'of',len(ref),{x['variant']:x['successes'] for x in summary},flush=True)
    return summary,records,meta


def export(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def toy():
    # A one-direction loop of four sites, one edge every ten samples.
    ring=np.array([[0.,0.],[.75,0.],[.75,.75],[0.,.75]])
    path=np.tile(np.repeat(ring,10,axis=0),(40,1))
    xy=np.vstack([path,path[:10]])
    term=np.zeros(len(xy),int)
    term[-1]=1
    out={}
    for k in ('main','reverse','symmetric'):
        model=Model(xy,term,k)
        out[k]=model.score(ring[0],ring[2],ring[[1,3]]).tolist()
    assert out['main'][0]>out['main'][1]
    assert np.allclose(out['main'],out['reverse'][::-1])
    assert np.isclose(*out['symmetric'])
    return out


def main():
    assert __debug__
    start=process_time()
    hashes={p.name:digest(p) for p in (Path(__file__),Path(selector.__file__),HERE/'PROTOCOL.md')}
    info=dict(code=hashes,synthetic=toy())
    summary=[]
    raw=[]
    cases=[]
    for ds in FILES:
        s,r,m=run(ds)
        summary.extend(s)
        raw.extend(r)
        cases.append(m)
    assert hashes=={p.name:digest(p) for p in (Path(__file__),Path(selector.__file__),HERE/'PROTOCOL.md')}
    export('scores.csv',summary)
    export('menus.csv',raw)
    info.update(cases=cases,cpu_s=round(process_time()-start,4),peak_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024),2),
                files={f:digest(HERE/f) for f in ('scores.csv','menus.csv')})
    (HERE/'audit.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
