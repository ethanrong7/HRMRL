"""Verify smoke receipts, data identities, and model placement before allocation."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

from report import ARMS, DATASETS, EVAL_SEED, TRAIN_SEED, read_json, require

ARCHIVES = {
    "antmaze-giant-navigate-v0": "387791c414cfba2d77eda64a47f3b6db7950bdf146ae901e4f08c2c2f9e0f3aa",
    "antmaze-large-navigate-v0": "2dbe946ac107ca5ac524f82f7a72efa951ceab0be915201d6b32e612d823f2e7",
    "humanoidmaze-large-navigate-v0": "a27771bc533d66b451d2117d5954c6c0ec7e319d34afea2cc9c5066e3d07478b",
    "pointmaze-giant-navigate-v0": "1f9ccbee4632cf6c8e346c669de65d8b1e93e7cafdc24056a0d5bee5b0e24895",
}

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def source_signature(code):
    files = [code / 'train.py',
             *sorted(p for p in (code / 'RLC').rglob('*') if p.suffix in ('.py', '.yaml', '.xml'))]
    result = hashlib.sha256()
    for path in files:
        result.update(str(path.relative_to(code)).encode())
        result.update(b'\0')
        result.update(digest(path).encode())
        result.update(b'\n')
    return result.hexdigest()


def verify(stage, group, index=None, training_seed=TRAIN_SEED):
    code = Path(__file__).resolve().parent
    require((code / 'RLC/impls/agents/hiql.py').is_file(), 'Fetch the pinned RLC source first')
    arms = ARMS if training_seed == 3 else ('vanilla', 'high')
    schedule = 'sweep.tsv' if training_seed == 3 else 'seed4/sweep.tsv'
    rows = [(d, a, str(training_seed)) for d in DATASETS for a in arms]
    require([tuple(s.split()) for s in (code/schedule).read_text().splitlines()] == rows, 'Unexpected schedule')
    if index is not None:
        rows = [rows[index]]
    rosters, configs, items, signatures = {}, {}, [], set()
    for dataset, arm, seed in rows:
        out = stage / 'smoke' / group / dataset / arm
        run = read_json(out/'run.json')
        completion = read_json(out/'completion.json')
        summary = read_json(out/'eval-2'/'summary.json')
        events = [json.loads(l) for l in (out/'train.jsonl').read_text().splitlines()]
        settings = (16, 32) if group == 'prefetch' else (0, 1)
        starts = [e for e in events if e['event'] == 'start']
        require(starts and all((e.get('prefetch_batches'), e.get('metric_check_interval')) == settings for e in starts),
                f'{out} pipeline settings')
        require(any(e['event'] == 'resume_test' and e['status'] == 'passed' for e in events),
                f'{out} resume test missing')
        require(completion['step'] == 2 and completion['status'] == 'completed' and
                summary['checkpoint_sha256'] == completion['sha256'], f'{out} checkpoint')
        for info in [run, summary]:
            require(info['smoke'] and info['dataset'] == dataset and info['arm'] == arm and
                    info['seed'] == int(seed) and info['dataset_sha256'] == ARCHIVES[dataset], f'{out} identity')
        require(summary['backend'] == 'cpu' and summary['n'] == 5 and summary['evaluation_seed'] == EVAL_SEED
                and summary['evaluation_implementation_sha256'] == digest(code/'evaluate.py'), f'{out} test setup')
        require(rosters.setdefault(dataset, summary['roster_sha256']) == summary['roster_sha256'],
                f'{out} mismatched starts')
        signatures.add(run['source_sha256'])
        cfg = run['config']
        require(cfg['batch_size'] == 1024 and cfg['low_alpha'] == cfg['high_alpha'] == 3 and
                cfg['discount'] == (0.99 if dataset.startswith('antmaze-large-') else 0.995) and
                cfg['subgoal_steps'] == (100 if dataset.startswith('humanoid') else 25), f'{out} task recipe')
        slots = cfg.pop('compute')
        require(configs.setdefault(dataset, cfg) == cfg, f'{out} unequal non-actor settings')
        chosen = {s for s, spec in slots.items() if spec['enabled']}
        require(chosen == (set() if arm == 'vanilla' else {arm + '_actor'}), f'{out} placement')
        for s in chosen:
            spec = slots[s]
            args = spec['topology_kwargs']
            require(spec['topology'] == 'two_state' and spec['credit'] == 'one_step' and
                    args['h_cycles'] == 2 and args['l_cycles'] == 1 and args['state_dim'] == 512,
                    f'{out} wrong computation')
        items.append(dict(dataset=dataset, arm=arm, seed=int(seed), source_config=run['source_config'],
                          parameters=run['parameter_counts'], checkpoint=completion['sha256']))
    require(signatures == {source_signature(code)}, 'Smoke source is different from current trainer source')
    return dict(smoke=group, rosters=rosters, source=signatures.pop(),
                datasets=ARCHIVES, tested=items, planned_updates=1_000_000,
                episodes_per_goal=50, eval_seed=EVAL_SEED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    parser.add_argument('--group', choices=('prefetch', 'serial'), default='prefetch')
    parser.add_argument('--seed', type=int, choices=(3, 4), default=TRAIN_SEED)
    parser.add_argument('--index', type=int, choices=range(12), help='Verify one indexed run.')
    args = parser.parse_args()
    if args.seed == 4 and args.index is not None and args.index >= 8:
        parser.error("Seed 4 only has indices 0–7.")
    result = verify(args.stage.resolve(), args.group, args.index, args.seed)
    print(json.dumps(result, indent=2))
    print(f'{len(result["tested"])} smoke tests, architecture checks and exact restart checks passed.', file=sys.stderr)


if __name__ == '__main__':
    main()
