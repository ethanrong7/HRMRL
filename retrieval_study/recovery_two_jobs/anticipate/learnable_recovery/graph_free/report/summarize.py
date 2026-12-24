"""Audit and summarize one matched graph-free evaluation. See README.md for estimands."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from records import HISTORY, I, local, staged


def groups(rows,key):
    g=defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    return sorted(g.items())


def weights(panel):
    # Explicit hierarchy also applies to incomplete panels. Never impute absent tasks.
    cells=groups(panel,lambda x:x.cell)
    for _,cell in cells:
        fits=groups(cell,lambda x:x.seed)
        for _,fit in fits:
            steps=groups(fit,lambda x:x.step)
            for _,tasks in steps:
                for shard in tasks:
                    yield shard,Fraction(1,len(cells)*len(fits)*len(steps)*len(tasks))


def rates(panel):
    return [sum(w*int(s.values[:,j,I['success']].sum())/s.n for s,w in weights(panel))
            for j in range(len(panel[0].arms))]


@lru_cache(maxsize=64)
def draws(root,task,start,n,seed,reps):
    rng=np.random.default_rng([seed,root,task,start,n])
    return rng.multinomial(n,np.full(n,1/n),reps).astype(np.float64)


def bootstrap(panel,seed,reps):
    """Share resampled reset multiplicities across cases and arms within a task stream."""
    res=np.zeros((reps,len(panel[0].arms)))
    blocks=defaultdict(list)
    for s,w in weights(panel):
        blocks[s.root,s.task].append((s,w))
    for (root,task),items in blocks.items():
        # Mixed-size panels must share the draws for the common prefix of resets.
        ends=sorted({s.n for s,w in items})
        mat=np.zeros((ends[-1],res.shape[1]))
        for s,w in items:
            mat[:s.n]+=s.values[:,:,I['success']]*float(w/s.n)
        for a,b in zip([0,*ends[:-1]],ends,strict=True):
            res+=draws(root,task,a,b-a,seed,reps) @ mat[a:b]
    return res*100


def ratio(x,n):
    return float(x)/n if n else None


def max_present(v):
    return float(np.nanmax(v)) if np.isfinite(v).any() else None


def measure(x):
    def total(key):
        return int(x[:,I[key]].sum())
    def mean(key):
        return float(x[:,I[key]].mean())
    def timed(key,d):
        v=x[:,I[key]]
        return ratio(v[np.isfinite(v)].sum()*1e6,d) if np.isfinite(v).any() else None
    n=len(x)
    wins=total('success')
    rescued=total('rescued')
    harmed=total('harmed')
    active=total('touched')
    failures=n-wins+rescued-harmed
    d=x[x[:,I['touched']]==1,I['first_menu']]
    return dict(pairs=n,successes=wins,raw_pct=100*wins/n,rescues=rescued,harms=harmed,
                touched=active,touched_fail=total('touched_fail'),touched_success=total('touched_success'),
                precision=ratio(rescued,active),recall=ratio(rescued,failures),
                mean_steps=mean('steps'),mean_authority=mean('authority'),mean_goal_steps=mean('goal_steps'),
                offers=total('offers'),mean_authority_per_offer=ratio(total('authority'),total('offers')),
                first_mean_menu=float(np.nanmean(d)) if np.isfinite(d).any() else None,
                first_chosen=total('first_selected'),direct=total('direct'),rescued_direct=total('rescued_direct'),
                rescued_suffix_ge50=total('rescued_long'),proposal_us_per_call=timed('proposal_s',total('offers')),
                actor_us_per_step=timed('actor_s',total('steps')),controller_us_per_step=timed('controller_s',total('steps')),
                max_factor_bytes=max_present(x[:,I['factor_bytes']]),max_ncoef=max_present(x[:,I['ncoef']]))


def contrast(values,a,b,arms):
    x,y=values[:,a],values[:,b]
    delta=x[:,I['success']]-y[:,I['success']]
    changes=np.any(~np.isclose(x[:,I['first_x']:I['first_y']+1],y[:,I['first_x']:I['first_y']+1],
                               rtol=0,atol=0,equal_nan=True),axis=1)
    common=(x[:,I['touched']]==1)&(y[:,I['touched']]==1)&(x[:,I['first_time']]==y[:,I['first_time']])
    changed=common & changes
    if {arms[a],arms[b]} & {'ttgs_repeat','ttgs_reset'}:
        return dict(wins=int(sum(delta>0)),losses=int(sum(delta<0)),common_first=int(sum(common)),
                    different_first_targets=None,wins_if_different=None,losses_if_different=None)
    return dict(wins=int(sum(delta>0)),losses=int(sum(delta<0)),common_first=int(sum(common)),
                different_first_targets=int(sum(changed)),wins_if_different=int(sum(changed & (delta>0))),
                losses_if_different=int(sum(changed & (delta<0))))


def row_id(s):
    return dict(dataset=s.dataset,algorithm=s.algorithm,seed=s.seed,step=s.step,key=s.key)


def intervals(panel,scope,primary,seed,reps):
    arms=panel[0].arms
    raw=np.concatenate([s.values for s in panel])
    estimate=rates(panel)
    sims=bootstrap(panel,seed,reps)
    metadata=dict(scope=scope,cells=len({s.cell for s in panel}),shards=len(panel))
    scores=[]
    for j,arm in enumerate(arms):
        lo,hi=np.percentile(sims[:,j],[2.5,97.5])
        scores.append(dict(**metadata,arm=arm,macro_pct=float(100*estimate[j]),lo95_pct=lo,hi95_pct=hi,
                           exact_pct=str(100*estimate[j]),**measure(raw[:,j])))
    comparisons=[]
    for j,arm in enumerate(arms):
        for k,other in enumerate(arms):
            if arm==other or arm=='vanilla':
                continue
            if other not in ('margin','vanilla') and arm!=primary:
                continue
            lo,hi=np.percentile(sims[:,j]-sims[:,k],[2.5,97.5])
            delta=(estimate[j]-estimate[k])*100
            comparisons.append(dict(**metadata,arm=arm,comparator=other,pairs=len(raw),delta_pp=float(delta),
                               lo95_pp=lo,hi95_pp=hi,exact_delta_pp=str(delta),**contrast(raw,j,k,arms)))
    return scores,comparisons


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k:(round(float(v),8) if isinstance(v,(np.floating,float)) else v) for k,v in row.items()})


def render(panel,info,out,primary=None,draws_n=10000,seed=1963122605):
    assert __debug__
    if not primary:
        primary=info['variants'][0]
    assert primary in info['variants']
    arms=panel[0].arms
    assert all(s.arms==arms for s in panel)
    assert len({(s.key,s.task) for s in panel})==len(panel)
    panel=sorted(panel,key=lambda s:(s.cell,s.seed,s.step,s.task))
    cells=groups(panel,lambda s:s.cell)
    scopes=[('all',panel)]
    for level,key in [('algorithm',lambda s:s.algorithm),('family',lambda s:s.dataset.split('-')[0]),
                    ('type',lambda s:s.dataset.split('-')[-2]),('step',lambda s:str(s.step))]:
        for name,subset in groups(panel,key):
            if len(subset)<len(panel):
                scopes.append((level+'/'+name,subset))
    scopes.extend((d+'/'+a,x) for (d,a),x in cells)
    scores=[]
    contrasts=[]
    for name,sub in scopes:
        s,c=intervals(sub,name,primary,seed,draws_n)
        scores.extend(s)
        contrasts.extend(c)
    rates_all=rates(panel)
    ref=rates_all[arms.index('margin')]
    value=rates_all[arms.index(primary)]
    n=sum(s.n for s in panel)
    if info['full_matrix']:
        assert (len(cells),len(panel),n)==(45,1020,27150)
        assert ref*100==Fraction(391159,8100), 'Archived reference mismatch'
    versions=[]
    for level,key in [('checkpoint',lambda s:s.key),('goal',lambda s:(s.key,s.task))]:
        for _,group in groups(panel,key):
            raw=np.concatenate([s.values for s in group])
            estimate=rates(group)
            for j,name in enumerate(arms):
                metadata=dict(level=level,**row_id(group[0]),goal=group[0].task if level=='goal' else '',
                              n_goals=len(group),arm=name,macro_pct=float(estimate[j]*100))
                delta=(estimate[j]-estimate[arms.index('margin')])*100
                versions.append(dict(**metadata,delta_vs_new_pp=float(delta),**measure(raw[:,j])))
    profile=[dict(**row_id(s),goal=s.task,root=s.root,n=s.n,**s.profile) for s in panel]
    diff=[next(c for c in contrasts if c['scope']==d+'/'+a and c['arm']==primary and c['comparator']=='margin')
          for (d,a),g in cells]
    summary=dict(**info,primary=primary,pairs=n,arms=arms,shards=len(panel),cells=len(cells),
                 checkpoints=len({s.key for s in panel}),draws=draws_n,bootstrap_seed=seed,
                 primary_pct=float(value*100),new_pct=float(ref*100),delta_pp=float((value-ref)*100),
                 exact_delta_pp=str((value-ref)*100),cells_won=sum(r['delta_pp']>0 for r in diff),
                 cells_tied=sum(r['delta_pp']==0 for r in diff),cells_lost=sum(r['delta_pp']<0 for r in diff),
                 meets_numeric_threshold=bool(value>=ref) if info['full_matrix'] else None,
                 worker_seconds_sum=sum(s.profile['wall_s'] for s in panel),
                 peak_process_mib=max(s.profile['peak_mib'] for s in panel))
    out.mkdir(exist_ok=True,parents=True)
    for name,data in [('scores',scores),('contrasts',contrasts),('breakdown',versions),('profile',profile)]:
        write_csv(out/(name+'.csv'),data)
    (out/'summary.json').write_text(json.dumps(summary,sort_keys=True,indent=2,allow_nan=False)+'\n')
    write_report(out,summary,scores,contrasts,diff)
    return summary


def write_report(out,summary,scores,contrasts,diff):
    p=summary['primary']
    def describe(r):
        return f"{r['delta_pp']:+.2f} [{r['lo95_pp']:+.2f}, {r['hi95_pp']:+.2f}]"
    comparison=next(c for c in contrasts if c['scope']=='all' and c['arm']==p and c['comparator']=='margin')
    lines=[f"# {summary['status'].capitalize()} · {summary['mode']}",'',
           f"**{p}** {summary['primary_pct']:.4f}% vs New Recovery {summary['new_pct']:.4f}%. "
           f"Paired difference in percentage points {describe(comparison)}. "
           f"{summary['cells_won']} cells improved, {summary['cells_tied']} tied and {summary['cells_lost']} regressed.",
           '', f"{summary['pairs']:,} paired starts across {summary['cells']} cells, "
           f"{summary['checkpoints']} checkpoints and {summary['shards']} goal batches."]
    if summary['full_matrix']:
        status='met' if summary['meets_numeric_threshold'] else 'missed'
        lines+=['',f"The observed aggregate {status} the exact numerical threshold for the historical 45-cell matrix. "
               "A scientific distinction from TTGS requires separate evidence."]
    elif summary['status'] in ('fresh reset confirmation','exploratory tie controls'):
        lines+=['','One frozen training seed per cell at 1M with ten resets per goal. '
                'These scores are separate from the [historical matrix](../matrix_a/RESULTS.md). '
                'The tie controls reuse the same reset stream as the confirmation panel.']
    else:
        lines+=['','**Partial or development evidence only.** This subset cannot decide the historical comparison. '
                'Only observed goals, checkpoints, seeds and cells contribute to these means.']
    lines+=['','| Arm | Macro % | Raw successes | Rescues / harms | Mean authority | Rescues with ≥50 native steps after release |',
            '|---|---:|---:|---:|---:|---:|']
    for r in scores:
        if r['scope']=='all':
            lines.append(f"| {r['arm']} | {r['macro_pct']:.2f} | {r['successes']} | "
                         f"{r['rescues']} / {r['harms']} | {r['mean_authority']:.1f} | {r['rescued_suffix_ge50']} |")
    lines+=['','| Cell | '+p+' % | New % | Paired change in pp [95%] | Wins / losses |','|---|---:|---:|---:|---:|']
    score={(r['scope'],r['arm']):r['macro_pct'] for r in scores}
    for c in diff:
        name=c['scope']
        lines.append(f"| {name} | {score[name,p]:.2f} | {score[name,'margin']:.2f} | {describe(c)} | "
                     f"{c['wins']} / {c['losses']} |")
    lines+=['',f"Paired 95% bootstrap intervals use {summary['draws']:,} draws of reset index within goal and stream, "
            "shared across affected cases and checkpoints, conditional on these training weights. "
            "Raw counts and resource means pool episodes. Success and differences weight goals, checkpoints, training seeds "
            "and cells equally in that order. The margin arm is complete New Recovery including its extension policy. "
            "First-only variants control their own opportunities. Repeated programs can diverge after the first target.",
            '', '[Scores](scores.csv) · [Paired contrasts](contrasts.csv) · [By checkpoint and goal](breakdown.csv) · '
            '[Profiles and receipt hashes](profile.csv) · [Coverage](summary.json)']
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--stage',type=Path,action='append')
    source.add_argument('--local',type=Path)
    parser.add_argument('--results',type=Path,action='append')
    parser.add_argument('--archive',type=Path,default=HISTORY)
    parser.add_argument('--require-raw',action='store_true')
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--candidate')
    parser.add_argument('--draws',type=int,default=10000)
    parser.add_argument('--seed',type=int,default=1963122605)
    a=parser.parse_args()
    assert a.draws>=10000 and a.seed>=0
    if a.local:
        assert not a.results and not a.require_raw
        panel,info=local(a.local)
    else:
        panel,info=staged(a.stage,a.results,a.partial,a.archive,a.require_raw)
    summary=render(panel,info,a.output,a.candidate,a.draws,a.seed)
    print(summary['status'],summary['shards'],'shards',summary['cells'],'cells',summary['pairs'],'starts')
    print(f"{summary['primary']} {summary['primary_pct']:.5f}% vs New {summary['new_pct']:.5f}%, "
          f"delta {summary['delta_pp']:+.5f} pp, full matrix numeric test {summary['meets_numeric_threshold']}")


if __name__=='__main__':
    main()
