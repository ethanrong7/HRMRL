"""Audit and summarize paired recovery ablations from frozen CPU runs."""
import argparse
import csv
import json
import os
from pathlib import Path

for key in ('VECLIB_MAXIMUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from receipts import HERE, ROOT, I, load
import divergence
from summarize import bootstrap, contrast, groups, measure, rates, row_id, weights, write_csv

PRIMARY = [('symmetric','no_origin'), ('cap_stall','periodic'), ('cap_stall','random_time'),
           ('symmetric','nearest'), ('symmetric','ttgs')]
SECONDARY = [('cap_stall','symmetric'), ('skip50','symmetric'), ('recheck','symmetric')]
NAMES = {'vanilla':'Vanilla', 'margin':'Full New', 'symmetric':'Graph-free', 'no_origin':'Goal only',
         'nearest':'Nearest start', 'cap_stall':'Capped stall', 'periodic':'Periodic',
         'random_time':'Random time', 'ttgs':'TTGS-L2', 'skip50':'Skip 50', 'recheck':'Recheck',
         'static':'Static'}
DISPLAY = ('vanilla','margin','symmetric','no_origin','nearest','ttgs','cap_stall','periodic',
           'random_time','skip50','recheck','static')
DRAWS, SEED = 10_000, 1963122605


def scopes(panel):
    yield 'all', panel
    for name, key in (('algorithm',lambda s:s.algorithm), ('family',lambda s:s.dataset.split('-')[0]),
                      ('type',lambda s:s.dataset.split('-')[-2]), ('step',lambda s:str(s.step)),
                      ('family_algorithm', lambda s:s.dataset.split('-')[0]+'/'+s.algorithm)):
        for label, sub in groups(panel,key):
            yield name+'/'+label, sub
    outside = [s for s in panel if not s.dataset.startswith('pointmaze')]
    if outside:
        yield 'outside_point', outside
    for (dataset, alg), sub in groups(panel,lambda s:s.cell):
        yield dataset+'/'+alg, sub


def pct(n,d):
    return None if d == 0 else n*100/d


def describe(values, macro):
    raw = measure(values)
    native = raw['successes'] - raw['rescues'] + raw['harms']
    first = values[:, I['first_time']]
    timing = first[np.isfinite(first)]
    assert len(timing) == raw['touched']
    return dict(**raw, native_successes=native,
                retained_pct=pct(native-raw['harms'],native),
                native_success_trigger_pct=pct(raw['touched_success'],native),
                native_failure_trigger_pct=pct(raw['touched_fail'],len(values)-native),
                native_rescue_pct=pct(raw['rescues'],len(values)-native),
                touched_at_50=int((timing==50).sum()),
                median_first_step=float(np.median(timing)) if len(timing) else None,
                macro_rescues_pp=macro[I['rescued']]*100, macro_harms_pp=macro[I['harmed']]*100,
                macro_long_rescues_pp=macro[I['rescued_long']]*100,
                macro_mean_authority=macro[I['authority']])


def summarize_scope(scope, panel, draws=DRAWS):
    arms = panel[0].arms
    raw = np.concatenate([s.values for s in panel])
    exact = rates(panel)
    sims = bootstrap(panel,SEED,draws)
    avg = sum(s.values.mean(axis=0)*float(w) for s,w in weights(panel))
    meta = dict(scope=scope,cells=len({s.cell for s in panel}),shards=len(panel))
    scores, contrasts = [], []
    for j,arm in enumerate(arms):
        lo,hi = np.percentile(sims[:,j],[2.5,97.5])
        detail = describe(raw[:,j,:],avg[j])
        if arm=='ttgs':
            detail['first_chosen']=None
        assert abs(float((exact[j]-exact[0])*100) -
                   (detail['macro_rescues_pp']-detail['macro_harms_pp'])) < 1e-8
        scores.append(dict(**meta,arm=arm,macro_pct=float(exact[j]*100),lo95_pct=lo,
                           hi95_pct=hi,exact_pct=str(exact[j]*100),**detail))
    extra = [(a,b) for b in ('vanilla','margin') for a in arms if a != 'vanilla' and a != b]
    if 'static' in arms:
        extra.append(('symmetric','static'))
    pairs = [(a,b) for a,b in PRIMARY + SECONDARY + extra if a in arms and b in arms]
    for a,b in pairs:
        j,k = arms.index(a),arms.index(b)
        delta = (exact[j]-exact[k])*100
        adj_lo, lo, hi, adj_hi = np.percentile(sims[:,j]-sims[:,k],[0.5,2.5,97.5,99.5])
        pair = contrast(raw,j,k,arms)
        if 'ttgs' in (a,b):
            for field in ('different_first_targets','wins_if_different','losses_if_different'):
                pair[field] = None
        assert pair['wins']-pair['losses'] == scores[j]['successes']-scores[k]['successes']
        native = raw[:,0,I['success']].astype(bool)
        dif = raw[:,j,I['success']]-raw[:,k,I['success']]
        diff = avg[j]-avg[k]
        contrasts.append(dict(**meta,arm=a,comparator=b,pairs=len(raw),delta_pp=float(delta),
                              lo95_pp=lo,hi95_pp=hi,lo99_pp=adj_lo,hi99_pp=adj_hi,
                              exact_delta_pp=str(delta),**pair,
                              new_rescues=int(np.sum((dif>0) & ~native)),
                              foregone_rescues=int(np.sum((dif<0) & ~native)),
                              prevented_harms=int(np.sum((dif>0) & native)),
                              extra_harms=int(np.sum((dif<0) & native)),
                              rescue_diff_pp=diff[I['rescued']]*100,
                              harm_diff_pp=diff[I['harmed']]*100,
                              long_rescue_diff_pp=diff[I['rescued_long']]*100,
                              macro_authority_diff=diff[I['authority']],
                              pooled_authority_diff=scores[j]['mean_authority']-scores[k]['mean_authority']))
    return scores, contrasts


def first_decision(scope, panel):
    """Stratify by the original trigger, never by a post-change event or outcome."""
    arms = panel[0].arms
    values = np.concatenate([s.values for s in panel])
    j = arms.index('symmetric')
    t = values[:,j,I['first_time']]
    masks = [('none',np.isnan(t)),('50',t==50),('100-200',(t>50)&(t<=200)),
             ('250-400',(t>200)&(t<=400)),('450+',t>400)]
    assert sum(int(m.sum()) for _,m in masks)==len(values)
    for label,mask in masks:
        if not mask.any():
            continue
        block = values[mask]
        for k,a in enumerate(arms):
            if a in ('periodic','random_time'):
                continue
            x = block[:,k,:]
            native = block[:,0,I['success']].astype(bool)
            dif = x[:,I['success']]-block[:,j,I['success']]
            yield dict(scope=scope,graph_free_first=label,arm=a,pairs=len(block),native_wins=int(native.sum()),
                       successes=int(x[:,I['success']].sum()),rescues=int(x[:,I['rescued']].sum()),
                       harms=int(x[:,I['harmed']].sum()),authority=x[:,I['authority']].mean(),
                       rescued_suffix_ge50=int(x[:,I['rescued_long']].sum()),
                       new_rescues_vs_symmetric=int(np.sum((dif>0) & ~native)),
                       foregone_rescues_vs_symmetric=int(np.sum((dif<0) & ~native)),
                       prevented_harms_vs_symmetric=int(np.sum((dif>0) & native)),
                       extra_harms_vs_symmetric=int(np.sum((dif<0) & native)))


def costs(panel, scores):
    for a in panel[0].arms:
        relevant = [s for s in panel if 'seconds_'+a in s.profile]
        secs = sum(s.profile['seconds_'+a] for s in relevant)
        assert len(relevant) == len(panel)
        record = scores['all',a]
        nsteps = sum(s.values[:,s.arms.index(a),I['steps']].sum() for s in relevant)
        yield dict(arm=a,seconds=secs,worker_hours=secs/3600,
                   ms_per_episode=secs*1e3/record['pairs'],us_per_sim_step=secs*1e6/nsteps,
                   proposal_us_per_call=record['proposal_us_per_call'],
                   mean_authority=record['mean_authority'],mean_goal_steps=record['mean_goal_steps'],
                   mean_episode_length=record['mean_steps'],offers=record['offers'])


def check_previous(scores, contrasts, historical):
    """Reproduce the old table and intervals on overlapping scopes from measured data."""
    for name, rows, keys, metrics in [
        ('scores',scores,['scope','arm'], ['exact_pct','lo95_pct','hi95_pct','successes','rescues',
         'harms','touched','rescued_suffix_ge50','mean_authority']),
        ('contrasts',contrasts,['scope','arm','comparator'], ['exact_delta_pp','lo95_pp','hi95_pp','wins','losses'])
    ]:
        index = {tuple(r[k] for k in keys):r for r in rows}
        with (ROOT/'matrix_a'/(name+'.csv')).open() as src:
            for old in csv.DictReader(src):
                key = tuple(old[k] for k in keys)
                if not historical and 'static' in key:
                    continue
                new = index[key]
                for k in metrics:
                    if k.startswith('exact'):
                        assert old[k] == new[k], (key,k,old[k],new[k])
                    else:
                        assert abs(float(old[k])-new[k])<1e-7, (key,k,old[k],new[k])


def render(panel, provenance, missing, out=None, historical=False):
    arms=panel[0].arms
    assert all(s.arms==arms for s in panel)
    scores, contrasts, timing, changes = [], [], [], []
    for scope, sub in scopes(panel):
        s,c = summarize_scope(scope,sub)
        scores.extend(s)
        contrasts.extend(c)
        if scope=='all' or scope.startswith(('algorithm/','family/','family_algorithm/')):
            timing.extend(first_decision(scope,sub))
            if not historical:
                changes.extend(divergence.summarize(scope,sub))
    full = not missing
    by_cell = groups(panel,lambda s:s.cell)
    n = sum(s.n for s in panel)
    fits = groups(panel,lambda s:(s.cell,s.seed))
    checkpoints = {s.key for s in panel}
    if full:
        assert (len(by_cell),len(fits),len(checkpoints),len(panel),n)==(45,68,204,1020,27150)
        check_previous(scores,contrasts,historical)
        print('Reproduced all archived scores and paired intervals for the shared arms.', flush=True)
    if historical:
        return
    by_score = {(r['scope'],r['arm']):r for r in scores}
    by_delta = {(r['scope'],r['arm'],r['comparator']):r for r in contrasts}
    totals = []
    matrix = []
    cells = ['/'.join(c) for c,_ in by_cell]
    for a,b in PRIMARY+SECONDARY:
        rows=[by_delta[c,a,b] for c in cells]
        totals.append(dict(arm=a,comparator=b,
                   wins=sum(r['delta_pp']>0 for r in rows),ties=sum(r['delta_pp']==0 for r in rows),
                   losses=sum(r['delta_pp']<0 for r in rows)))
    labels = ['all']+[s for s,a in by_score if a=='vanilla' and s.startswith(('algorithm/','family/','type/'))]
    for scope in labels+cells:
        row = by_score[scope,'vanilla']
        matrix.append(dict(scope=scope, cells=row['cells'], pairs=row['pairs'],
                **{a:by_score[scope,a]['macro_pct'] for a in DISPLAY if a in arms},
                **{f'{a}_minus_{b}_pp':by_delta[scope,a,b]['delta_pp'] for a,b in PRIMARY+SECONDARY}))
    by_seed = [dict(dataset=d,algorithm=a,training_seed=seed,shards=len(fit),pairs=sum(s.n for s in fit),
                  **{arm:float(p*100) for arm,p in zip(arms,rates(fit),strict=True)})
                  for ((d,a),seed),fit in fits]
    profile = [dict(**row_id(s),goal=s.task,root=s.root,n=s.n,**s.profile) for s in panel]
    raw = [dict(**row_id(s),goal=s.task,n=s.n,arm=a,**measure(s.values[:,j,:]))
           for s in panel for j,a in enumerate(arms)]
    for record in raw:
        if record['arm']=='ttgs':
            record['first_chosen']=None
    sum_wall = sum(s.profile['wall_s'] for s in panel)
    summary = dict(full_matrix=full,arms=arms,n_cells=len(cells),fits=len(fits),
                   checkpoints=len(checkpoints),shards=len(panel),starts_per_arm=n,
                   missing=missing,manifests=provenance,worker_hours=sum_wall/3600,
                   peak_process_mib=max(s.profile['peak_mib'] for s in panel),
                   bootstrap_draws=DRAWS,bootstrap_seed=SEED,cell_comparisons=totals,
                   exact_pct={arm:by_score['all',arm]['exact_pct'] for arm in arms})
    out.mkdir(exist_ok=True,parents=True)
    for name,rows in [('scores',scores),('contrasts',contrasts),('matrix',matrix),('timing',timing),
                      ('divergence',changes),('costs',list(costs(panel,by_score))),('profile',profile),('by_seed',by_seed),
                      ('by_goal',raw)]:
        write_csv(out/(name+'.csv'),rows)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    from display import report
    report(out,summary,labels,cells,by_score,by_delta,PRIMARY,SECONDARY,NAMES,DISPLAY)
    print('Results',out,len(cells),'cells',n,'paired starts per arm')
    print({a:round(by_score['all',a]['macro_pct'],4) for a in arms})


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage',type=Path,action='append',help='Once per site, defaults to both ab5 stages')
    ap.add_argument('--partial',action='store_true',help='Require an explicit output and mark all incomplete tables')
    ap.add_argument('--output',type=Path)
    ap.add_argument('--historical-self-test',action='store_true',help='Audit original stages, write no output')
    args=ap.parse_args()
    if args.partial and (not args.output or args.output.resolve()==(HERE/'results').resolve()):
        ap.error('Use a dedicated --output directory for a partial report')
    if args.historical_self_test:
        assert not (args.stage or args.output or args.partial)
    stage_name = 'a' if args.historical_self_test else 'ab5'
    stages=args.stage or [ROOT/'work'/f'gf241224-{stage_name}-{site}' for site in ('uestc','cccl')]
    panel,provenance,missing=load(stages,args.partial,args.historical_self_test)
    render(panel,provenance,missing,args.output or HERE/'results',args.historical_self_test)


if __name__=='__main__':
    main()
