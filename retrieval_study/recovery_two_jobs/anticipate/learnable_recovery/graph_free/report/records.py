"""Validate and normalize CPU and local development receipts. No policy code is executed."""
from dataclasses import dataclass
import csv
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import numpy as np

if not __debug__:
    raise RuntimeError("The receipt checks use assertions. Run Python without -O or -OO.")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT / 'cluster'))
import validate
REFERENCE = ROOT / 'reference'
PREV = ROOT.parent / 'minimum_intervention'
HISTORY = Path(os.environ.get('HRMRL_SOURCE', ROOT.parents[5] / 'RL-Project/HRMRL')).resolve() / 'retrieval_study/recovery_two_jobs/work'
BASE = ('vanilla','margin')
LOCAL_EDGES = {'margin':('main','new1000'), 'original_field':('main','field1000'),
               'ttgs_repeat':('ttgs','ttgs1000'), 'ttgs_reset':('reset_ttgs','reset1000')}
OUTCOME = ('success','steps','terminated','truncated','final_observation_sha256')
IDENTITY = ('dataset','task','episode','seed_offset','reset_seed','horizon',
            'initial_observation_sha256','goal_sha256','native_goal_sha256')
FIELDS = ('success','steps','authority','goal_steps','touched','offers','suffix','direct',
          'rescued','harmed','rescued_direct','rescued_long','touched_fail','touched_success',
          'proposal_s','actor_s','controller_s','first_time','first_x','first_y',
          'first_menu','first_selected','factor_bytes','ncoef')
I = {name:i for i,name in enumerate(FIELDS)}


@dataclass
class Shard:
    key: str
    dataset: str
    algorithm: str
    seed: int
    step: int
    task: int
    root: int
    arms: tuple
    values: np.ndarray
    profile: dict

    @property
    def n(self):
        return self.values.shape[0]

    @property
    def cell(self):
        return self.dataset, self.algorithm


def get_reference():
    pins={name:digest for digest,name in (line.split('  ',1) for line in
        (REFERENCE/'reference.sha256').read_text().splitlines())}
    path=REFERENCE/'maze_goals.csv'
    assert validate.digest(path)==pins[path.name]
    with path.open() as f:
        refs={(r['key'],int(r['goal'])):r for r in csv.DictReader(f)}
    assert len(refs)==1020 and sum(int(r['pairs']) for r in refs.values())==27150
    return refs


@lru_cache(None)
def derive(*args):
    return int(np.random.SeedSequence(args).generate_state(1,dtype=np.uint32)[0])


def pin(path):
    buffer=path.read_bytes()
    return json.loads(buffer),sha256(buffer).hexdigest()


def native_check(doc,ref,archive,require):
    """Optional stronger historical cross-check. Compare raw V0 and margin, never read during deployment."""
    p=archive/ref['stage']/'results'/ref['key']/('task'+ref['goal']+'.json')
    if not p.is_file() and not require:
        return False
    old,receipt=pin(p)
    assert receipt==ref['file_sha256'],p
    for a,b in zip(doc['rows'],old['rows'],strict=True):
        assert all(a[k]==b[k] for k in b if k!='arms')
        for name in BASE:
            assert all(a['arms'][name][key]==b['arms'][name][key] for key in OUTCOME), (p,name,a['episode'])
    return True


def entry(x,base,local):
    success,steps=x['success'],x['steps']
    used=x['intervention_steps'] if local else x['recovery_steps']
    changed=x.get('goals',x.get('goal_steps',x.get('goal_changed_steps',0)))
    offers=x.get('events',x.get('offers',x.get('requests',[])))
    assert 0<=changed<=used<=steps
    if local:
        assert used==sum(x['intervention_durations'])
    last=-1
    for e in offers:
        assert last<e['t']<steps
        last=min(e['t']+e.get('duration',50),steps)-1
    if offers:
        assert x['first_intervention']==offers[0]['t']
        assert used==sum(min(e.get('duration',50),steps-e['t']) for e in offers)
    suffix=steps-1-last if offers else steps-used
    assert suffix>=0
    # pilot_local may skip updating its last active index on an unsupported request.
    # Use actual charged windows to define the suffix.
    if local and 'offers' not in x:
        assert x.get('suffix',suffix)==suffix
    rescue,harm=bool(success and not base),bool(base and not success)
    if 'rescued' in x:
        assert x['rescued']==rescue and x['harmed']==harm
    if 'rescue' in x:
        assert x['rescue']==rescue and x['harm']==harm
    first=offers[0] if offers else {}
    metadata=[e.get('diagnostics',e) for e in offers]
    d=metadata[0] if metadata else {}
    xy=first.get('xy',first.get('target_xy',first.get('target')))
    # Triggered TTGS stores the shadow New proposal, not its applied subgoals.
    if 'route' in first:
        xy=None
    xy=(np.nan,np.nan) if xy is None else xy[:2]
    count=d.get('menu_size',d.get('support_count',d.get('native_candidate_count',np.nan)))
    return [int(success),steps,used,changed,int(used>0),len(offers),suffix,int(success and suffix==0),
            int(rescue),int(harm),int(rescue and suffix==0),int(rescue and suffix>=50),
            int(used>0 and not base),int(used>0 and base),
            sum(e.get('proposal_s',0.) for e in metadata) if any('proposal_s' in e for e in metadata) else np.nan,
            x.get('actor_seconds',np.nan),x.get('controller_seconds',np.nan),
            x['first_intervention'] if x['first_intervention'] is not None else np.nan,
            *xy,count,int(bool(offers) and np.isfinite(xy).all()),
            d.get('array_factor_bytes',np.nan),d.get('ncoef',np.nan)]


def make(ref,task,root,arms,data,profile):
    values=np.asarray(data,dtype=float)
    assert values.shape==(len(data),len(arms),len(FIELDS))
    return Shard(ref['key'],ref['dataset'],ref['algorithm'],int(ref['seed']),int(ref['step']),
                 task,root,tuple(arms),values,profile)


def staged(stages,results,partial,archive=HISTORY,require=False):
    refs=get_reference()
    assert stages and (not results or len(stages)==len(results))
    expected=set()
    actual=set()
    panel=[]
    sites=[]
    common=None
    for idx,stage in enumerate(stages):
        directory=results[idx] if results else stage/'results'
        assert directory.is_dir(),directory
        cfg=validate.read(stage/'config.json')
        sig={name:cfg[name] for name in ('variants','mode','starts','eval_seed','reference_mode')}
        sig.update(selector_sha256=validate.digest(stage/'selector.py'),timing_sha256=validate.digest(stage/'timing.py'),
                   worker_sha256=validate.digest(stage/'worker.py'))
        assert sig['reference_mode']==(cfg['starts'] is None and cfg['eval_seed'] is None)
        assert cfg['reference_mode'] or not require, 'Exact historical comparison requires a reference-mode stage'
        assert cfg['mode'] in ('first','repeat') and cfg['variants'] and len(set(cfg['variants']))==len(cfg['variants'])
        assert not (set(BASE)&set(cfg['variants']))
        # A merged matrix must run identical selector dependencies on both sites.
        sig['python_pins']={str(p.relative_to(stage)):validate.digest(p) for p in stage.rglob('*.py')
                            if p.relative_to(stage).parts[0] in ('point',p.name)}
        assert common is None or common==sig, 'Stage configurations or candidate code differ'
        common=sig
        jobs={(key,t) for key,t in cfg['jobs']}
        assert not (jobs-refs.keys()) and len(jobs)==len(cfg['jobs'])
        assert expected.isdisjoint(jobs), 'Merged launch plans overlap'
        expected.update(jobs)
        for key,t in jobs:
            assert validate.read(stage/'refs'/f'{key}.json')[str(t)]==refs[key,t],(key,t)
        validate.audit(stage,directory,partial)
        manifest=validate.digest(stage/'manifest.sha256')
        sites.append(dict(site=cfg['site'],sha256=manifest,planned=len(jobs)))
        for path in sorted(directory.glob('*/task*.json')):
            doc,checksum=pin(path)
            ident=(doc['key'],doc['task'])
            assert ident in jobs and ident not in actual, ('duplicate or outside plan',ident)
            actual.add(ident)
            ref=refs[ident]
            validate.reference_check(doc,ref,cfg)
            gf=doc['graph_free']
            assert all(gf[k]==sig[k] for k in ('mode','variants','selector_sha256','worker_sha256','timing_sha256'))
            assert gf['manifest_sha256']==manifest and gf['raw_dataset_sha256']==ref['dataset_sha256']
            assert gf['reference_file_sha256']==ref['file_sha256']
            assert bool(gf['historical_match'])==bool(cfg['reference_mode'])
            checked=cfg['reference_mode'] and native_check(doc,ref,archive,require)
            root=doc['eval_seed']
            data=[]
            for r in doc['rows']:
                time_seed=derive(root,doc['task'])
                assert tuple(r[k] for k in ('reset_seed','actor_seed','controller_seed'))==tuple(
                    derive(time_seed,r['episode'],j) for j in range(3))
                data.append([entry(r['arms'][a],r['arms']['vanilla']['success'],False) for a in doc['arms']])
            profile=dict(receipt=checksum,site=cfg['site'],manifest=manifest,original_check=bool(checked),
                         wall_s=doc['elapsed_seconds'],peak_mib=gf['process_peak_mib'],
                         support_s=gf['support_seconds'],fit_s=gf['fit_seconds'],
                         calls=gf['calls'],proposal_s=gf['proposal_seconds'],
                         **{'seconds_'+k:t for k,t in doc['arm_elapsed_seconds'].items()})
            panel.append(make(ref,doc['task'],root,doc['arms'],data,profile))
    assert panel
    full=(common['reference_mode'] and common['mode']=='repeat' and actual==refs.keys())
    status='historical full matrix' if full else ('historical subset or first-only schedule' if
        common['reference_mode'] else 'development panel')
    if (not common['reference_mode'] and common['eval_seed']==1963122427
            and common['starts']==10 and len(actual)==225 and len({s.cell for s in panel})==45
            and all(s.step==1000000 for s in panel) and expected==actual):
        if common['variants']==['symmetric','visit','radial','shortest']:
            status='fresh reset confirmation'
        elif set(common['variants'])=={'symmetric','short_radial','short_response'}:
            status='exploratory tie controls'
    return panel,dict(common,status=status,full_matrix=full,planned=len(expected),missing=sorted(expected-actual),
                      sites=sites,original_checks=sum(s.profile['original_check'] for s in panel))


def local(folder):
    """Join native development runs to their original frozen controls by start identity."""
    refs=get_reference()
    identities={(v['dataset'],int(v['seed']),int(v['step']),int(v['goal']),v['algorithm']):v for v in refs.values()}
    panel=[]
    common=None
    for path in sorted(folder.glob('*-v0.[12345].json')):
        doc,checksum=pin(path)
        source=doc['source']
        first=doc['rows'][0]
        task=first['task']
        ds=first['dataset']
        assert path.name==f'{ds}.{task}.json'
        ref=identities[ds,source['training_seed'],source['step'],task,source['algorithm']]
        assert ref['checkpoint']==source['checkpoint_sha256'] and ref['dataset_sha256']==source['raw_dataset_sha256']
        archive={group:pin(PREV/group/path.name) for group in sorted({k for k,v in LOCAL_EDGES.values()})}
        assert archive['main'][1]==doc['ref']
        assert all(other['source']==source and len(other['rows'])==len(doc['rows']) for other,_ in archive.values())
        variants=[k for k in first if k not in IDENTITY and k!='vanilla']
        assert not set(variants).intersection(LOCAL_EDGES)
        arms=['vanilla',*LOCAL_EDGES,*variants]
        sig=dict(variants=variants,mode=doc['mode'],code=doc['code'],eval_seed=first['seed_offset'],starts=len(doc['rows']))
        assert common is None or common==sig, 'Mixed methods or settings in the local pilot folder'
        common=sig
        data=[]
        for i,r in enumerate(doc['rows']):
            assert r['task']==task and r['episode']==i
            for other,_ in archive.values():
                paired=other['rows'][i]
                assert all(paired[k]==r[k] for k in IDENTITY)
                assert all(paired['vanilla'][k]==r['vanilla'][k] for k in OUTCOME)
            x={**r,**{a:archive[group][0]['rows'][i][key] for a,(group,key) in LOCAL_EDGES.items()}}
            assert all(x[k]['first_intervention']==x['margin']['first_intervention'] for k in variants)
            data.append([entry(x[k],x['vanilla']['success'],True) for k in arms])
        profile=dict(receipt=checksum,site='local',original_check=True,wall_s=doc['seconds'],peak_mib=doc['peak_mib'],
                     shared_build_s=doc['build_s'],**{'ref_'+g:v[1] for g,v in archive.items()})
        panel.append(make(ref,task,first['seed_offset'],arms,data,profile))
    assert panel,folder
    return panel,dict(common,status='local development panel',full_matrix=False,reference_mode=False,
                      original_checks=len(panel),planned=None,missing=[])
