"""Does a successful recovery method simply move more? Matched first-window audit."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from math import dist
from pathlib import Path
from statistics import mean
from timing_groups import Timeline

HERE = Path(__file__).resolve().parent
ARMS = ('symmetric','no_origin','nearest','ttgs')

def readback(arm, event, horizon):
    first = arm['events'][0]
    for k in ('t','origin_xy','previous_xy','stage'):
        assert first[k] == event[k], k
    end = first['t']+50
    assert end < horizon and first['stage']==1
    # End of first window, only if there is a second decision.
    if arm['steps']<=end:
        assert arm['success']
        return dict(success=1, immediate=1, clear=1, escape=1)
    if len(arm['events'])<2 or arm['events'][1]['t']!=end:
        # Margin termination can suppress second requests. Only count a known clear conservatively.
        return dict(success=int(arm['success']),immediate=0,clear=None,escape=None)
    followup=arm['events'][1]
    assert followup['stage']==2
    m,g=followup['previous_motion'],followup['goal_progress']
    assert abs(dist(first['origin_xy'],followup['origin_xy'])-m)<1e-4
    return dict(success=int(arm['success']),immediate=0,clear=int(g>=.5 or m>=1),
                escape=int(m>=1),motion=m,gain=g)

def record(groups,doc):
    family=doc['dataset'].split('-')[0]
    for row in doc['rows']:
        arms=row['arms']
        if not arms['symmetric']['events']:
            continue
        first=arms['symmetric']['events'][0]
        if first['t']+50>=doc['horizon']:
            continue
        rec={a:readback(arms[a],first,doc['horizon']) for a in ARMS}
        for a in ARMS[:3]:
            e=arms[a]['events'][0]
            rec[a]['target']=dist(e['origin_xy'],e['target_xy'])
            rec[a]['rank']=e['diagnostics']['chosen']+1
        for suffix in ('all','native_win' if arms['vanilla']['success'] else 'native_failure'):
            groups[family,suffix].append(rec)

def summarize(groups):
    for (family,stratum), rows in sorted(groups.items()):
        for arm in ARMS:
            x=[r[arm] for r in rows]
            both=[r[arm] for r in rows if all('gain' in r[a] for a in ARMS)]
            assert len(x)>0
            m=lambda k: round(mean(r[k] for r in both),4) if both and k in both[0] else ''
            clear=sum(1 for r in x if r['clear']==1)
            missed=sum(1 for r in x if r['clear']==None)
            yield dict(family=family,stratum=stratum,arm=arm,n=len(x),
                success=sum(r['success'] for r in x),immediate=sum(r['immediate'] for r in x),
                unknown=missed,unblocked=clear,lower_unblocked_pct=round(clear*100/len(x),3),
                upper_unblocked_pct=round((clear+missed)*100/len(x),3),
                shared_observation_n=len(both),mean_displacement=m('motion'),mean_goal_progress=m('gain'),
                mean_target_displacement=m('target'),mean_start_rank=m('rank'))

def run(src,output,partial):
    groups=defaultdict(list)
    timing=Timeline()
    with (src/'profile.csv').open() as f:
        files=list(csv.DictReader(f))
    assert partial or len(files)==1020
    for row in files:
        stage=HERE.parent/'work'/('gf241224-ab5-'+row['site'])
        p=stage/'results'/row['key']/('task'+row['goal']+'.json')
        blob=p.read_bytes()
        assert hashlib.sha256(blob).hexdigest()==row['receipt']
        doc=json.loads(blob)
        timing.add(doc)
        record(groups,doc)
    timing.save(output.with_name('timing_groups.csv'))
    lines=list(summarize(groups))
    with output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=lines[0].keys())
        writer.writeheader()
        writer.writerows(lines)
    print('First-window audit',len(files),len(lines))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--preview',type=Path)
    args=p.parse_args()
    run(args.preview or HERE/'analysis/results',(args.preview or HERE)/'first_window.csv',bool(args.preview))
