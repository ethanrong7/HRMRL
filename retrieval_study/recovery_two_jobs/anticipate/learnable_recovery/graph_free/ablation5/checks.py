"""Reconstruct scores from goal counts and verify timing and exposure on the full panel."""
import argparse
from pathlib import Path
import csv, json
from collections import defaultdict
from fractions import Fraction as F

here=Path(__file__).resolve().parent
src=here/'analysis/results'

def read(file, root=src):
    with (root/file).open() as f:
        return list(csv.DictReader(f))

def average(values):
    seq=list(values)
    return sum(seq,F(0))/len(seq)

def reconcile(published=False):
    if not __debug__:
        raise RuntimeError("Run without -O so the audit assertions execute.")
    meta=json.loads((src/'summary.json').read_text())
    assert meta['full_matrix'] and not meta['missing']
    arms=meta['arms']
    profiles=read('profile.csv')
    inventory=set()
    for site,n in [('uestc',1005),('cccl',15)]:
        stage=here.parent/'work'/('gf241224-ab5-'+site)
        snapshot=here/'records'/(site+'.snapshot.sha256')
        if not published:
            assert snapshot.read_bytes()==(stage/'snapshot.sha256').read_bytes()
        lines=snapshot.read_text().splitlines()
        assert len(lines)==n
        for ln in lines:
            digest,fn=ln.split()
            p=Path(fn)
            assert p.parts[0]=='results' and p.stem[4:] in ('1','2','3','4','5')
            inventory.add((site,p.parent.name,p.stem[4:],digest))
    assert len(inventory)==len(profiles)==1020
    assert inventory=={(x['site'],x['key'],x['goal'],x['receipt']) for x in profiles}
    scores={(r['scope'],r['arm']):r for r in read('scores.csv')}
    changes=read('contrasts.csv')
    for r in changes:
        a,b=[scores[r['scope'],k] for k in (r['arm'],r['comparator'])]
        assert F(a['exact_pct'])-F(b['exact_pct'])==F(r['exact_delta_pp'])
        assert int(r['wins'])-int(r['losses'])==int(a['successes'])-int(b['successes'])
        assert abs(float(r['delta_pp'])-(float(r['rescue_diff_pp'])-float(r['harm_diff_pp'])))<1e-6
    anchors=[r for r in read('anchors.csv',here/'diagnosis') if r['cohort']=='whole_panel']
    assert len(anchors)==6
    for r in anchors:
        a,b=[scores['family/humanoidmaze',k] for k in ('symmetric',r['comparator'])]
        for suffix,field in [('wins','successes'),('rescues','rescues'),('losses','harms')]:
            assert int(r['symmetric_'+suffix])==int(a[field])
            assert int(r['comparator_'+suffix])==int(b[field])
        assert int(r['starts'])==6900==int(b['pairs'])
    print('Cross-checked',len(changes),'paired comparisons and six Humanoid diagnosis totals.')
    counts=defaultdict(dict)
    amounts=defaultdict(dict)
    ns=defaultdict(set)
    for r in read('by_goal.csv'):
        cell=r['dataset']+'/'+r['algorithm']
        seed=int(r['seed'])
        key=(cell,seed,r['arm'])
        slot=int(r['step']),int(r['goal'])
        assert slot not in counts[key] and r['pairs']==r['n']
        n=int(r['pairs'])
        counts[key][slot]=F(int(r['successes']),n)
        amounts[key][slot]=F(round(float(r['mean_authority'])*n),n)
        ns[cell].add(seed)
    roster={(s,t) for s in (800000,900000,1000000) for t in range(1,6)}
    assert len(ns)==45 and sum(map(len,ns.values()))==68
    assert len(counts)==68*len(arms) and all(set(g)==roster for g in counts.values())
    runs={k:average(g.values())*100 for k,g in counts.items()}
    usage={k:average(g.values()) for k,g in amounts.items()}
    for cell,seeds in ns.items():
        for a in arms:
            assert average(runs[cell,s,a] for s in seeds)==F(scores[cell,a]['exact_pct'])
    multi={c:seeds for c,seeds in ns.items() if len(seeds)>1}
    assert len(multi)==10
    subsets={'all':ns,'single':{c:s for c,s in ns.items() if c not in multi},
             'multiple':multi,'multiple_first':{c:[min(s)] for c,s in multi.items()},
             'multiple_rest':{c:sorted(s)[1:] for c,s in multi.items()},
             'outside_point':{c:s for c,s in ns.items() if not c.startswith('pointmaze')}}
    for family in ['pointmaze','antmaze','humanoidmaze']:
        subsets['family/'+family]={c:s for c,s in ns.items() if c.startswith(family)}
    table=[]
    for group,subset in subsets.items():
        def value(record,a):
            return average(average(record[c,s,a] for s in seeds) for c,seeds in subset.items())
        for a in arms:
            pct=value(runs,a)
            cost=value(usage,a)
            gain=pct-value(runs,'vanilla')
            if (group,a) in scores:
                assert pct==F(scores[group,a]['exact_pct'])
                assert abs(float(cost)-float(scores[group,a]['macro_mean_authority']))<1e-7
            table.append(dict(subset=group,cells=len(subset),runs=sum(map(len,subset.values())),arm=a,
                       success_pct=round(float(pct),5),gain_pp=round(float(gain),5),
                       assisted_steps_per_start=round(float(cost),5),
                       net_wins_per_1000_assisted_steps=round(float(gain*10/cost),5) if cost else ''))
    timing=read('timing_groups.csv',here)
    for family in ['pointmaze','antmaze','humanoidmaze']:
        group='family/'+family
        for clock in ['periodic','random_time']:
            select=[r for r in timing if r['family']==family and r['clock']==clock]
            assert sum(int(r['n']) for r in select)==int(scores[group,clock]['pairs'])
            for prefix,a in [('clock',clock),('stall','cap_stall')]:
                for suffix,field in [('wins','successes'),('rescues','rescues'),('harms','harms')]:
                    assert sum(int(r[prefix+'_'+suffix]) for r in select)==int(scores[group,a][field])
        rows=[r for r in read('first_window.csv',here) if r['family']==family]
        for a in ['symmetric','no_origin','nearest','ttgs']:
            panel={r['stratum']:r for r in rows if r['arm']==a}
            for metric in ['n','success','immediate','unknown','unblocked','shared_observation_n']:
                assert int(panel['all'][metric])==sum(int(panel[g][metric]) for g in ['native_win','native_failure'])
            assert int(panel['all']['n'])<=int(scores[group,a]['touched'])
    with (here/'sensitivity.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=table[0].keys())
        w.writeheader()
        w.writerows(table)
    print('Matched 1,020 published digests. Reconstructed all 495 cell scores, 11 overall scores and costs.')
    print('Verified timing and first-window breakdowns. All 68 training runs have 3 checkpoints × 5 tasks.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--published',action='store_true',
                        help='Use the two published digest lists without the private worker directories.')
    reconcile(parser.parse_args().published)
