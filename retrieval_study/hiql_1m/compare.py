"""Publish verified HIQL results from two local run directories, or audit the export offline."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import report as s3
from report import require, read_json
from seed4 import report as s4
from verify import ARCHIVES

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parents[1] / 'results/hiql'
NAMES = dict(zip(s3.DATASETS, ('AntMaze Large', 'AntMaze Giant', 'HumanoidMaze Large', 'PointMaze Giant')))
SCHEDULE = [(str(r.TRAIN_SEED), d, a) for r in (s3, s4) for d in r.DATASETS for a in r.ARMS]
KEY = ['seed', 'dataset', 'arm']
CURVE = [*KEY, 'updates', 'success_count', 'success_pct', *[f'goal{i}_pct' for i in s3.TASKS],
         'checkpoint_sha256', 'episodes_sha256', 'arrays_sha256', 'roster_sha256']
EPISODE = [*KEY, 'updates', 'task', 'episode', 'success', 'steps', 'terminated', 'truncated',
           'final_reward', 'final_observation_sha256']
SOURCE = read_json(HERE / 'seed4/vast/reference.json')['source']
EVALUATOR = hashlib.sha256((HERE / 'evaluate.py').read_bytes()).hexdigest()


def dump(folder, name, header, rows):
    with (folder / name).open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(header)
        writer.writerows(rows)


def load(folder, name):
    with (folder / name).open(newline='') as stream:
        yield from csv.DictReader(stream)


def export(stages, folder):
    models, starts, curves, episodes, training = {}, {}, [], [], []
    metrics = None
    for seed, dataset, arm in SCHEDULE:
        key = (seed, dataset, arm)
        stage, reader = stages[seed]
        root = stage / 'runs' / dataset / arm
        run = reader.read_run(root, dataset, arm)
        require(not run.errors, run.errors)
        if run.metadata is None:
            require(seed == '4' and not run.evaluations, f'Missing model {key}')
            continue
        cfg = run.metadata
        model = {k: cfg[k] for k in ('seed', 'dataset', 'arm', 'smoke', 'steps', 'source_sha256',
                 'dataset_sha256', 'source_config', 'config', 'parameter_counts', 'observation_shape',
                 'action_shape', 'buffer_elements', 'rlc_revision', 'recipe_revision')}
        model.update(device=cfg['runtime']['device_kind'], completed=run.completed,
                     evaluated=sorted(run.evaluations))
        require(cfg['runtime']['platform'] == 'gpu', key)
        models['/'.join(key)] = model
        log = root / 'train.jsonl'
        # Only consume newline-terminated records. A backup can end mid-write.
        for line in log.read_bytes().split(b'\n')[:-1] if log.exists() else []:
            event = json.loads(line)
            if event['event'] != 'train':
                continue
            values = event['metrics']
            if metrics is None:
                metrics = sorted(values)
            require(sorted(values) == metrics, f'Metric schema changed for {key}')
            training.append([*key, event['step'], *[values[k] for k in metrics]])
        for u, summary in sorted(run.evaluations.items()):
            s3.require_fields(summary, dict(evaluation_implementation_sha256=EVALUATOR,
                                           temperature=0.0, action_noise=None, smoke_steps=None))
            curves.append([*key, u, summary['success_count'], round(summary['success_percent'], 6),
                           *[round(summary['tasks'][str(i)]['success_percent'], 6) for i in s3.TASKS],
                           *[summary[k] for k in CURVE[-4:]]])
            records = read_json(root / f'eval-{u}' / 'episodes.json')
            for row in records:
                start = [row[k] for k in s3.ROSTER_KEYS]
                pair = (dataset, row['task'], row['episode'])
                require(starts.setdefault(pair, start) == start, f'Unpaired start {pair}')
                episodes.append([*key, u, row['task'], row['episode'], int(row['success']), row['steps'],
                                 int(row['terminated']), int(row['truncated']), row['final_reward'],
                                 row['final_observation_sha256']])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'models.json').write_text(json.dumps(models, sort_keys=True, indent=2) + '\n')
    dump(folder, 'starts.csv', ['dataset', *s3.ROSTER_KEYS], ([d, *v] for (d, _, _), v in starts.items()))
    dump(folder, 'curves.csv', CURVE, curves)
    dump(folder, 'episodes.csv', EPISODE, episodes)
    dump(folder, 'training.csv', [*KEY, 'updates', *metrics], training)


def key_of(row):
    return tuple(row[k] for k in KEY)


def verify(folder):
    models = read_json(folder / 'models.json')
    require(set(models) <= {'/'.join(k) for k in SCHEDULE}, 'Unexpected model')
    starts = {}
    for row in load(folder, 'starts.csv'):
        start = {k: int(row[k]) if k in s3.ROSTER_KEYS[:4] else row[k] for k in s3.ROSTER_KEYS}
        pair = row['dataset'], start['task'], start['episode']
        require(pair not in starts, pair)
        starts[pair] = start
    require(len(starts) == 1000, 'Expected 250 unique starts on each map')
    training = defaultdict(list)
    for row in load(folder, 'training.csv'):
        key = key_of(row)
        require('/'.join(key) in models, key)
        training[key].append(int(row['updates']))
        require(all(math.isfinite(float(v)) for k, v in row.items() if k not in KEY), key)
    outcomes = defaultdict(list)
    for row in load(folder, 'episodes.csv'):
        seed, d, arm = key_of(row)
        key = seed, d, arm, int(row['updates'])
        start = starts[d, int(row['task']), int(row['episode'])]
        require(all(row[k] in ('0', '1') for k in ('success','terminated','truncated')), key)
        outcomes[key].append(dict(**start, success=bool(int(row['success'])), steps=int(row['steps']),
                                  terminated=bool(int(row['terminated'])), truncated=bool(int(row['truncated'])),
                                  final_reward=float(row['final_reward']), smoke_limit_reached=False,
                                  final_observation_sha256=row['final_observation_sha256']))

    results = defaultdict(dict)
    for row in load(folder, 'curves.csv'):
        key, u = key_of(row), int(row['updates'])
        require('/'.join(key) in models and u in s3.UPDATES and u not in results[key], (key, u))
        records = outcomes.pop((*key, u))
        require(all(s3.valid_sha256(row[k]) for k in CURVE[-4:]), key)
        require(s3.validate_episodes(records, key[1]) == row['roster_sha256'], key)
        raw = (json.dumps(records, indent=2, allow_nan=False) + '\n').encode()
        require(hashlib.sha256(raw).hexdigest() == row['episodes_sha256'], f'Outcome mismatch {key} {u}')
        count = sum(e['success'] for e in records)
        require(count == int(row['success_count']) and count / 2.5 == float(row['success_pct']), key)
        for task in s3.TASKS:
            hits = sum(e['success'] for e in records if e['task'] == task)
            require(hits * 2 == float(row[f'goal{task}_pct']), (key, u, task))
        results[key][u] = count / 2.5
    require(not outcomes, 'Unexpected episode groups')
    for key in SCHEDULE:
        seed, d, arm = key
        model = models.get('/'.join(key))
        if seed == '3':
            require(model and model['completed'] and len(results[key]) == 10, key)
        if model is None:
            continue
        s3.require_fields(model, dict(seed=int(seed), dataset=d, arm=arm, smoke=False, steps=1_000_000,
                                     source_sha256=SOURCE, dataset_sha256=ARCHIVES[d],
                                     evaluated=sorted(results[key])))
        old = models[f'3/{d}/{arm}']
        require(model['config'] == old['config'] and model['parameter_counts'] == old['parameter_counts'], key)
        seq = training[key]
        expected = [1, *range(5000, 1_000_001, 5000)]
        require(seq == expected[:len(seq)] and (not model['completed'] or seq == expected), key)
    print(f"{sum(m['completed'] for m in models.values())}/20 HIQL trainings complete, "
          f"{sum(map(len, results.values()))}/200 evaluations, "
          f"{250 * sum(map(len, results.values())):,} episode records verified")
    return models, results


def render(models, results):
    complete = sum(model['completed'] for model in models.values())
    evaluated = sum(map(len, results.values()))
    lines = [
        '# HIQL actor placement on OGBench Navigate',
        '',
        f'**{complete}/20 fits reached 1M updates.** The local snapshot contains '
        f'{evaluated}/200 validated checkpoints and {250 * evaluated:,} episode outcomes. '
        'Each checkpoint uses the same 50 starts for each of five goals per dataset. '
        'The same starts repeat across training seeds.',
        '',
        'The primary score is the mean success percentage at 800k, 900k and 1M. '
        'The final column reports 1M separately. Differences against vanilla HIQL use '
        'percentage points within a map and training seed, calculated before rounding. '
        'A dash means that the required scores were unavailable in the backup.',
        '',
    ]

    def score(key):
        values = results.get(key, {})
        late = mean(values[u] for u in s3.LATE) if all(u in values for u in s3.LATE) else None
        return late, values.get(1_000_000)

    for seed in ('3', '4'):
        lines += [f'## Training seed {seed}', '',
                  '| Dataset | Actor | GPU | Evaluations | Late mean | Δ late | 1M | Δ 1M |',
                  '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |']
        for key in SCHEDULE:
            if key[0] != seed:
                continue
            _, d, arm = key
            model = models.get('/'.join(key), {})
            device = model.get('device', '—').removeprefix('NVIDIA GeForce ')
            cells = [NAMES[d], arm, device, f'{len(results.get(key, {}))}/10']
            for val, base in zip(score(key), score((seed, d, 'vanilla'))):
                cells.append('—' if val is None else f'{val:.2f}')
                cells.append('—' if arm == 'vanilla' or val is None or base is None else f'{val-base:+.2f}')
            lines.append('| ' + ' | '.join(cells) + ' |')
        lines.append('')
    lines += ['## High actor replication', '',
              '| Dataset | Δ late seed 3 | Δ late seed 4 | Two-seed mean Δ late |',
              '| --- | ---: | ---: | ---: |']
    paired = []
    for d, label in NAMES.items():
        deltas = []
        for seed in ('3', '4'):
            vanilla, high = (score((seed, d, arm))[0] for arm in s4.ARMS)
            deltas.append(None if None in (high, vanilla) else high - vanilla)
        both = None if None in deltas else mean(deltas)
        if both is not None:
            paired.append(both)
        cells = [label, *('—' if v is None else f'{v:+.2f}' for v in [*deltas, both])]
        lines.append('| ' + ' | '.join(cells) + ' |')
    if len(paired) == len(NAMES):
        lines += ['', f'The equal-map mean difference over both seeds is {mean(paired):+.2f} points.']
    lines += [
        '',
        'Seed 3 tests both HRM placements. Seed 4 repeats only vanilla and HRM high. '
        'The lab ran all seed 3 fits and the seed 4 AntMaze Large pair. The other seed 4 '
        'pairs were assigned to one rented RTX 5090. The recurrent actors use H2/L1, '
        '512-dimensional states and one-step gradients. Actor capacity and computation '
        'also change. These comparisons cannot isolate the effect of recurrence.',
        '',
        '## Reproduce the tables',
        '',
        'Run `python3.12 verify_results.py` from the repository root. The HIQL audit '
        'rebuilds the original episode JSON from the [paired starts](starts.csv) and '
        '[outcomes](episodes.csv), checks its SHA-256 digest, and recomputes the '
        '[per-goal and overall success curves](curves.csv). The curves also preserve '
        'digests of the model files and observation arrays, which remain outside Git.',
        '',
        '[Training metrics](training.csv) · [Model settings](models.json) · '
        '[Protocol](../../retrieval_study/hiql_1m/README.md) · '
        '[Earlier HIQL results](../hiql.md)',
    ]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', nargs=2, metavar=('SEED3_STAGE', 'SEED4_STAGE'), type=Path,
                        help='Export reads local receipts only. Omit to audit published files.')
    parser.add_argument('--folder', type=Path, default=PUBLIC)
    args = parser.parse_args()
    folder = args.folder.resolve()
    if args.export:
        for stage in args.export:
            require((stage / 'runs').is_dir() and not folder.is_relative_to(stage.resolve()),
                    'Choose a separate destination and two valid stages')
        export({'3': (args.export[0], s3), '4': (args.export[1], s4)}, folder)
    models, results = verify(folder)
    table = render(models, results)
    if args.export:
        (folder / 'README.md').write_text(table)
    require((folder / 'README.md').read_text() == table, 'HIQL summary differs from measured outcomes')


if __name__ == '__main__':
    main()
