"""Read-only join of local ablation transcripts to the original paired evaluation."""
import csv
from functools import lru_cache
import numpy as np
from pathlib import Path
import sys

if sys.version_info < (3,10):
    raise RuntimeError('Use Python 3.10 or later for the archived strict bootstrap.')
if not __debug__:
    raise RuntimeError('Run Python without -O to enable the receipt checks.')

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'report'))
from records import I, OUTCOME, derive, entry, get_reference, make, pin, validate

ARMS = ('vanilla', 'margin', 'symmetric', 'no_origin', 'nearest', 'cap_stall',
        'periodic', 'random_time', 'skip50', 'recheck', 'ttgs')
CAPPED = ('cap_stall', 'periodic', 'random_time')
PREFIX = ('first_intervention', 'prefix_steps', 'prefix_observations_sha256', 'prefix_actions_sha256')


def matrix_pins():
    with (ROOT / 'matrix_a/profile.csv').open() as stream:
        index = {(r['key'], int(r['goal'])): r for r in csv.DictReader(stream)}
    assert len(index) == 1020
    return index


def check_reference(x, ref, config):
    """Independent equal-start, pretrained weight, goal stream, horizon and result checks."""
    for field in ('key', 'dataset', 'backend', 'dataset_sha256', 'roster_sha256'):
        assert x[field] == ref[field], field
    assert x['algo'] == ref['algorithm']
    assert x['checkpoint_sha256'] == ref['checkpoint']
    assert x.get('inference_sha256', x['checkpoint_sha256']) == ref['inference_sha256']
    for k in ('step', 'seed', 'horizon', 'eval_seed', 'batch'):
        assert x[k] == int(ref[k])
    assert x['task'] == int(ref['goal'])
    assert x['n'] == len(x['rows']) == int(ref['pairs'])
    assert x['platform'] == 'cpu' and x['temperature'] == 0 and x['complete']
    assert x['arms'] == ['vanilla', 'margin', *config['variants']]
    assert validate.logical_digest(x['rows']) == x['rows_sha256']
    roster_fields = ('task','episode','reset_seed','actor_seed','initial_observation_sha256','goal_sha256')
    assert validate.logical_digest([{k:r[k] for k in roster_fields} for r in x['rows']]) == ref['roster_sha256']
    for arm, ref_key in [('vanilla', 'baseline_sha256'), ('margin', 'new_sha256')]:
        assert validate.arm_digest(x['rows'], arm) == ref[ref_key], (x['key'], arm, 'outcome digest')
    for arm in x['arms']:
        for a, b in [('success', 'success_count'), ('steps', 'total_steps'), ('event_count', 'events'),
                     ('recovery_steps', 'recovery_steps'), ('goal_changed_steps', 'goal_changed_steps'),
                     ('rescue', 'rescues'), ('harm', 'harms')]:
            assert sum(r['arms'][arm][a] for r in x['rows']) == x['summary'][arm][b]


def compare_archived(doc, archive):
    assert doc['roster_sha256'] == archive['roster_sha256']
    fields = OUTCOME + PREFIX + ('recovery_steps', 'goal_changed_steps', 'event_count')
    for row, old in zip(doc['rows'], archive['rows'], strict=True):
        for k in old:
            if k != 'arms':
                assert row[k] == old[k], (doc['key'], doc['task'], old['episode'], k)
        for arm in ['vanilla', 'margin', 'symmetric']:
            x, y = row['arms'][arm], old['arms'][arm]
            for k in fields:
                assert x[k] == y[k], (doc['key'], doc['task'], old['episode'], arm, k)
            if arm == 'symmetric':
                for e, h in zip(x['events'], y['events'], strict=True):
                    for key in ('t', 'target_xy', 'stage', 'exposed_steps'):
                        assert e[key] == h[key], (doc['key'], doc['task'], old['episode'], key)


@lru_cache(maxsize=8192)
def random_clock(controller_seed, horizon):
    rng = np.random.default_rng([int(controller_seed),24122453])
    return frozenset(i*250 + int(k)*50 for i,k in enumerate(rng.integers(1,4,horizon//250)))


def check_schedule(arms, row, horizon):
    """Clock grants respect the registered stream. Replays match until a rule changes."""
    symmetric = arms['symmetric']
    budget = 2*(horizon//250)
    assert horizon % 250 == 0
    for arm in ('nearest', 'no_origin', 'cap_stall', 'ttgs', 'recheck'):
        if symmetric['events']:
            first = arms[arm]['events'][0]
            for k in ('t','stage','origin_xy','previous_xy','previous_motion','goal_progress'):
                assert first[k] == symmetric['events'][0][k], (arm,k)
            if arm != 'ttgs':
                assert first['diagnostics']['support_count'] == symmetric['events'][0]['diagnostics']['support_count']
    clock = random_clock(row['controller_seed'],horizon)
    for arm in ARMS[2:]:
        x=arms[arm]
        for j,e in enumerate(x['events']):
            assert e['duration'] == 50 and e['t']%50 == 0 and e['t']>=50
            assert e['exposed_steps'] == min(50,x['steps']-e['t'])
            if e['stage']==2:
                prev = x['events'][j-1]
                assert j and prev['stage']==1 and prev['t']+50==e['t']
                if arm=='recheck':
                    assert e['previous_motion'] < 1 and e['goal_progress'] < .5
            else:
                assert e['stage']==1
                if arm=='periodic':
                    assert e['t']%250 == 100
                elif arm=='random_time':
                    assert e['t'] in clock
                else:
                    assert e['previous_motion'] < 1 and e['goal_progress'] < .5
            if arm=='nearest' and e['diagnostics']['support_count']:
                assert e['diagnostics']['chosen']==0
            if arm=='ttgs':
                d=e['diagnostics']
                assert d['graph_steps']+d['native_steps']==e['exposed_steps']
                assert 0<=d['changed_steps']<=d['graph_steps']
    assert sum(e['diagnostics']['changed_steps'] for e in arms['ttgs']['events'])==arms['ttgs']['goal_changed_steps']
    cap = arms['cap_stall']
    for e,h in zip(cap['events'],symmetric['events'][:budget],strict=True):
        assert all(e[k]==h[k] for k in ('t','stage','target_xy','origin_xy'))
    if len(symmetric['events'])<=budget:
        assert all(cap[k]==symmetric[k] for k in OUTCOME)


def check_row(row, doc, n):
    assert (row['task'], row['episode']) == (doc['task'], n)
    root = derive(doc['eval_seed'], doc['task'])
    assert tuple(row[k] for k in ('reset_seed', 'actor_seed', 'controller_seed')) == tuple(
        derive(root, n, j) for j in range(3))
    arms = row['arms']
    assert set(arms) == set(doc['arms'])
    base = arms['vanilla']
    assert base['recovery_steps'] == 0
    for arm, x in arms.items():
        assert x['complete'] and x['prefix_verified'] and 0 < x['steps'] <= doc['horizon']
        assert x['first_intervention'] == (x['events'][0]['t'] if x['events'] else None)
        assert x['event_count'] == len(x['events'])
        assert x['recovery_steps'] == sum(min(e['duration'], x['steps'] - e['t']) for e in x['events'])
        if not x['events']:
            assert all(x[k] == base[k] for k in OUTCOME), (doc['key'], arm, n, 'unassisted')
        if arm in CAPPED:
            assert x['recovery_steps'] <= (doc['horizon'] * 2 // 5 // 100) * 100
        if arm in ('no_origin', 'nearest', 'cap_stall', 'ttgs', 'margin', 'recheck'):
            assert all(x[k] == arms['symmetric'][k] for k in PREFIX), (doc['key'], arm, n, 'prefix')
        if arm == 'skip50':
            assert x['first_intervention'] != 50
            if arms['symmetric']['first_intervention'] != 50:
                assert all(x[k] == arms['symmetric'][k] for k in OUTCOME + PREFIX), (doc['key'], n, arm)
    if 'ttgs' in arms:
        check_schedule(arms, row, doc['horizon'])
    vals = []
    for arm in doc['arms']:
        values = entry(arms[arm], base['success'], False)
        if arm=='nearest':
            values[I['proposal_s']] = float('nan')
        # A route can change target each step. A fixed-endpoint comparison would be misleading.
        if arm == 'ttgs':
            values[I['first_selected']]=0
            for k in ('first_x', 'first_y', 'first_menu', 'proposal_s'):
                values[I[k]] = float('nan')
        vals.append(values)
    return vals


def load(stages, partial=False, historical=False):
    import divergence
    refs, pins = get_reference(), matrix_pins()
    assert refs.keys() == pins.keys()
    expected = set()
    seen = set()
    panel = []
    signature = None
    graphs = {}
    provenance = {}
    for stage in stages:
        cfg = validate.read(stage/'config.json')
        assert cfg['reference_mode'] and cfg['mode'] == 'repeat'
        assert cfg['eval_seed'] is None and cfg['starts'] is None
        if not historical:
            assert set(cfg['variants']) == set(ARMS[2:]) and len(cfg['variants']) == len(ARMS)-2
        assigned = {(k, t) for k, t in cfg['jobs']}
        assert assigned <= refs.keys() and len(assigned) == len(cfg['jobs']) and expected.isdisjoint(assigned)
        expected.update(assigned)
        checksum = validate.digest(stage/'manifest.sha256')
        code = {}
        for line in (stage/'manifest.sha256').read_text().splitlines():
            digest, rel = line.split('  ',1)
            assert validate.digest(stage/rel) == digest, rel
            if rel.endswith('.py'):
                code[rel] = digest
        sig = (cfg['variants'], code)
        assert signature is None or signature == sig, 'Different controller code or arm ordering'
        signature = sig
        provenance[stage.name] = dict(manifest_sha256=checksum, assigned=len(assigned), site=cfg['site'])
        jobs = sorted((stage/'results').glob('*/task*.json'))
        for i,path in enumerate(jobs):
            if i and i % 200 == 0:
                print('Checked', i, 'of', len(jobs), stage.name, flush=True)
            doc, receipt = pin(path)
            ident = (doc['key'],doc['task'])
            assert ident in assigned and ident not in seen
            assert path == stage/'results'/doc['key']/f"task{doc['task']}.json"
            seen.add(ident)
            ref = refs[ident]
            assert validate.read(stage/'refs'/f"{doc['key']}.json")[str(doc['task'])] == ref
            assert doc['case_sha256'] == validate.digest(stage/'cases'/f"{doc['key']}.json")
            gf = doc['graph_free']
            assert gf['historical_match'] and gf['manifest_sha256'] == checksum
            assert gf['variants'] == cfg['variants'] and gf['mode'] == cfg['mode']
            for py in ('selector', 'timing', 'worker'):
                assert gf[py+'_sha256'] == code[py+'.py']
            assert gf['raw_dataset_sha256'] == ref['dataset_sha256']
            assert gf['reference_file_sha256'] == ref['file_sha256']
            check_reference(doc, ref, cfg)
            old = pins[ident]
            if historical:
                assert old['receipt'] == receipt
            else:
                old_path = ROOT/'work'/('gf241224-a-'+old['site'])/'results'/path.parent.name/path.name
                original, archived_hash = pin(old_path)
                assert archived_hash == old['receipt']
                compare_archived(doc, original)
                del original
            data = [check_row(row, doc, i) for i,row in enumerate(doc['rows'])]
            profile = dict(receipt=receipt, archived_receipt=old['receipt'], site=cfg['site'], manifest=checksum,
                           wall_s=doc['elapsed_seconds'], peak_mib=gf['process_peak_mib'],
                           fit_s=gf['fit_seconds'], support_s=gf['support_seconds'],
                           **{'seconds_'+k:t for k,t in doc['arm_elapsed_seconds'].items()})
            if not historical:
                graph = doc['ttgs_l2']
                assert graph['method']=='triggered_ttgs_l2' and graph['n']==4000
                graph_id = {k:v for k,v in graph.items() if k!='build_s'}
                earlier=graphs.setdefault(doc['dataset'],graph_id)
                for k,v in graph_id.items():
                    if k in ('step_length','radius'):
                        assert np.isclose(earlier[k],v,rtol=1e-12,atol=0)
                    else:
                        assert earlier[k]==v
                profile.update(ttgs_build_s=graph['build_s'],ttgs_weight_bytes=graph['weight_bytes'],
                               ttgs_node_sha256=graph['node_sha256'],ttgs_radius=graph['radius'])
                ttgs=[e['diagnostics'] for r in doc['rows'] for e in r['arms']['ttgs']['events']]
                for k in ('graph_steps','native_steps','changed_steps'):
                    profile['ttgs_'+k]=sum(d[k] for d in ttgs)
            shard=make(ref,doc['task'],doc['eval_seed'],doc['arms'],data,profile)
            if not historical:
                divergence.record(shard,doc)
            panel.append(shard)
    assert panel, 'No data'
    missing = sorted(refs.keys()-seen)
    if not partial and missing:
        raise RuntimeError(f'Missing {len(missing)} batches, first three {missing[:3]}')
    return sorted(panel,key=lambda s:(s.cell,s.seed,s.step,s.task)), provenance, missing
