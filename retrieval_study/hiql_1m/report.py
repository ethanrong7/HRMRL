"""Read progress and paired success results for the formal 12-run HIQL sweep.

Usage: python report.py work [--require-complete]
This reader checks the JSON receipts and episode records. It never loads models,
training archives or observation arrays, so it also works on a metadata snapshot.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys


DATASETS = {
    'antmaze-large-navigate-v0': 1000,
    'antmaze-giant-navigate-v0': 1000,
    'humanoidmaze-large-navigate-v0': 2000,
    'pointmaze-giant-navigate-v0': 1000,
}
ARMS = ('vanilla', 'high', 'low')
UPDATES = tuple(range(100_000, 1_000_001, 100_000))
LATE = UPDATES[-3:]
TASKS = tuple(range(1, 6))
EPISODES_PER_TASK = 50
EVAL_SEED = 193007
TRAIN_SEED = 3
ROSTER_KEYS = ('task', 'episode', 'reset_seed', 'actor_seed',
               'initial_observation_sha256', 'goal_sha256')
SHA256_PATTERN = re.compile(r'[0-9a-f]{64}')


class InvalidReceipt(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise InvalidReceipt(message)


def valid_sha256(value):
    return isinstance(value, str) and SHA256_PATTERN.fullmatch(value) is not None


def read_json(path):
    return json.loads(path.read_bytes())


def require_fields(record, expected):
    require(isinstance(record, dict), 'expected a JSON object')
    for key, value in expected.items():
        require(key in record and type(record[key]) is type(value) and record[key] == value,
                f'{key}: expected {value!r}, got {record.get(key)!r}')


def identity(dataset, arm):
    return dict(dataset=dataset, arm=arm, seed=TRAIN_SEED, smoke=False)


def real_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_score(score, records):
    n = len(records)
    count = sum(row['success'] for row in records)
    require_fields(score, dict(n=n, success_count=count))
    for key, expected in (('success', count / n), ('success_percent', 100 * count / n)):
        value = score.get(key)
        require(real_number(value) and math.isclose(value, expected, rel_tol=0, abs_tol=1e-8),
                f'{key}: expected {expected}, got {value!r}')


def validate_episodes(records, dataset):
    expected_keys = [(task, episode) for task in TASKS for episode in range(EPISODES_PER_TASK)]
    require(isinstance(records, list) and len(records) == len(expected_keys),
            f'expected {len(expected_keys)} ordered episode records')
    roster = []
    for row, (task, episode) in zip(records, expected_keys):
        require_fields(row, dict(task=task, episode=episode))
        for key in ('reset_seed', 'actor_seed'):
            value = row.get(key)
            require(type(value) is int and 0 <= value < 2**32, f'invalid {key}')
        for key in ('initial_observation_sha256', 'goal_sha256'):
            require(valid_sha256(row.get(key)), f'invalid {key}')
        for key in ('success', 'terminated', 'truncated'):
            require(type(row.get(key)) is bool, f'invalid {key}')
        require(row['terminated'] or row['truncated'], 'episode did not terminate or truncate')
        steps = row.get('steps')
        require(type(steps) is int and 1 <= steps <= DATASETS[dataset], 'invalid episode length')
        require(real_number(row.get('final_reward')), 'invalid final reward')
        roster.append({key: row[key] for key in ROSTER_KEYS})
    encoded = json.dumps(roster, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def validate_evaluation(path, dataset, arm, update, metadata, sidecar, completion, receipt):
    summary = read_json(path / 'summary.json')
    require_fields(summary, dict(**identity(dataset, arm), update=update,
                                 episodes_per_task=EPISODES_PER_TASK, evaluation_seed=EVAL_SEED,
                                 native_horizon=DATASETS[dataset], backend='cpu'))
    for key in ('roster_sha256', 'checkpoint_sha256', 'episodes_sha256', 'arrays_sha256',
                'dataset_sha256', 'evaluation_implementation_sha256'):
        require(valid_sha256(summary.get(key)), f'invalid {key}')
    require(metadata is not None, 'evaluation has no valid run.json')
    require(summary['dataset_sha256'] == metadata['dataset_sha256'], 'training archive digest mismatch')
    if sidecar is not None:
        require(summary['checkpoint_sha256'] == sidecar, 'checkpoint sidecar digest mismatch')
    if update == UPDATES[-1] and completion is not None:
        require(summary['checkpoint_sha256'] == completion['sha256'], 'completion digest mismatch')
    elapsed = summary.get('eval_seconds')
    require(real_number(elapsed) and elapsed >= 0, 'invalid eval_seconds')

    # The evaluator publishes summary.json after the rest of the evaluation.
    # Read episodes once for the byte-level receipt and metric reconstruction.
    raw = (path / 'episodes.json').read_bytes()
    require(hashlib.sha256(raw).hexdigest() == summary['episodes_sha256'], 'episode file digest mismatch')
    records = json.loads(raw)
    roster = validate_episodes(records, dataset)
    require(roster == summary['roster_sha256'], 'episode roster digest mismatch')
    if receipt is not None:
        require_fields(receipt, dict(evaluation_seed=EVAL_SEED, smoke=False, n=len(records),
                                     roster_sha256=roster))
    validate_score(summary, records)
    tasks = summary.get('tasks')
    require(isinstance(tasks, dict) and set(tasks) == {str(task) for task in TASKS},
            'summary does not contain all five official goals')
    for task in TASKS:
        validate_score(tasks[str(task)], [row for row in records if row['task'] == task])
    return summary


def last_event(path):
    """Fetch the last complete log line, tolerating a concurrent partial write."""
    with path.open('rb') as stream:
        size = stream.seek(0, 2)
        start = max(0, size - 64 * 1024)
        stream.seek(start)
        tail = stream.read(size - start)
    if start:
        tail = tail.partition(b'\n')[2]
    lines = tail.split(b'\n')[:-1]
    for line in reversed(lines):
        if line.strip():
            return json.loads(line)
    return None


@dataclass
class Run:
    metadata: dict | None = None
    completed: bool = False
    train_step: int | None = None
    evaluations: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)

    @property
    def final(self):
        return self.evaluations.get(UPDATES[-1])

    @property
    def late(self):
        if all(update in self.evaluations for update in LATE):
            entries = [self.evaluations[update] for update in LATE]
            identities = {(entry['roster_sha256'], entry['evaluation_implementation_sha256'])
                          for entry in entries}
            if len(identities) == 1:
                return statistics.mean(entry['success_percent'] for entry in entries)
        return None


def guarded(run, path, loader):
    try:
        return loader()
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        run.errors.append(f'{path}: {exc}')
        return None


def read_run(path, dataset, arm):
    run = Run()

    def metadata():
        record = read_json(path / 'run.json')
        require_fields(record, dict(**identity(dataset, arm), steps=UPDATES[-1],
                                    checkpoint_interval=UPDATES[0]))
        require(valid_sha256(record.get('dataset_sha256')), 'invalid dataset_sha256')
        return record

    if (path / 'run.json').exists():
        run.metadata = guarded(run, path / 'run.json', metadata)
        if run.metadata is not None:
            run.train_step = 0

    def progress():
        record = last_event(path / 'train.jsonl')
        if record is None:
            return 0
        require(isinstance(record, dict), 'training log event must be a JSON object')
        step = record.get('resume_from') if record.get('event') == 'start' else record.get('step')
        require(type(step) is int and 0 <= step <= UPDATES[-1], 'invalid training step')
        return step

    if (path / 'train.jsonl').exists():
        step = guarded(run, path / 'train.jsonl', progress)
        if step is not None:
            run.train_step = step

    def completion():
        record = read_json(path / 'completion.json')
        require(run.metadata is not None, 'completion has no valid run.json')
        require_fields(record, dict(step=UPDATES[-1], status='completed',
                                    checkpoint=f'checkpoints/params_{UPDATES[-1]}.pkl'))
        require(valid_sha256(record.get('sha256')), 'invalid completion digest')
        return record

    completion_record = None
    if (path / 'completion.json').exists():
        completion_record = guarded(run, path / 'completion.json', completion)
        if completion_record is not None:
            run.completed = True
            run.train_step = UPDATES[-1]

    receipt_path = path / 'evaluation_roster.json'

    def roster_receipt():
        record = read_json(receipt_path)
        require_fields(record, dict(evaluation_seed=EVAL_SEED, smoke=False,
                                    n=len(TASKS) * EPISODES_PER_TASK))
        require(valid_sha256(record.get('roster_sha256')), 'invalid roster_sha256')
        return record

    receipt_exists = receipt_path.exists()
    receipt = guarded(run, receipt_path, roster_receipt) if receipt_exists else None
    for update in UPDATES:
        checkpoint_name = f'params_{update}.pkl'
        sidecar_path = path / 'checkpoints' / (checkpoint_name + '.sha256')

        def sidecar_digest():
            digest, name = sidecar_path.read_text().split()
            require(valid_sha256(digest) and name == checkpoint_name, 'invalid checkpoint sidecar')
            if update == UPDATES[-1] and completion_record is not None:
                require(digest == completion_record['sha256'], 'completion digest mismatch')
            return digest

        sidecar_exists = sidecar_path.exists()
        sidecar = guarded(run, sidecar_path, sidecar_digest) if sidecar_exists else None
        if sidecar is not None:
            run.train_step = max(run.train_step or 0, update)
        eval_path = path / f'eval-{update}'
        if (eval_path / 'summary.json').exists():
            if (sidecar_exists and sidecar is None) or (receipt_exists and receipt is None):
                continue
            summary = guarded(run, eval_path, lambda: validate_evaluation(
                eval_path, dataset, arm, update, run.metadata, sidecar, completion_record, receipt))
            if summary is not None:
                run.evaluations[update] = summary
                run.train_step = max(run.train_step or 0, update)
    return run


def percent(value):
    return '—' if value is None else f'{value:.1f}'


def delta(value, baseline):
    return '—' if value is None or baseline is None else f'{value - baseline:+.1f}'


def short_step(step):
    if step is None:
        return '—'
    if step == UPDATES[-1]:
        return '1M'
    return f'{step / 1000:g}k'


def final_score(run):
    return None if run.final is None else run.final['success_percent']


def report(stage, require_complete):
    runs = {(dataset, arm): read_run(stage / 'runs' / dataset / arm, dataset, arm)
            for dataset in DATASETS for arm in ARMS}
    errors = [error for run in runs.values() for error in run.errors]
    paired = {}
    for dataset in DATASETS:
        scope = [runs[dataset, arm] for arm in ARMS]
        summaries = [summary for run in scope for summary in run.evaluations.values()]
        rosters = {summary['roster_sha256'] for summary in summaries}
        dataset_digests = {run.metadata['dataset_sha256'] for run in scope if run.metadata is not None}
        implementations = {summary['evaluation_implementation_sha256'] for summary in summaries}
        paired[dataset] = (len(rosters) <= 1 and len(dataset_digests) <= 1 and len(implementations) <= 1
                           and not any(run.errors for run in scope))
        if len(rosters) > 1:
            errors.append(f'{dataset}: evaluation rosters differ across arms or updates')
        if len(dataset_digests) > 1:
            errors.append(f'{dataset}: training archive digests differ across arms')
        if len(implementations) > 1:
            errors.append(f'{dataset}: evaluator implementation digests differ across arms or updates')

    normalized = sum(run.completed for run in runs.values())
    eval_count = sum(len(run.evaluations) for run in runs.values())
    expected = len(runs) * len(UPDATES)
    print(f'HIQL 1M, training seed {TRAIN_SEED}: {normalized}/{len(runs)} trainings completed; '
          f'{eval_count}/{expected} evaluations validated.')
    print('Scores are percentages, deltas are percentage points vs vanilla. '
          'Late mean requires all three checkpoints (800k, 900k, 1M).')
    print()
    print(f'{"Dataset":24} {"Arm":8} {"Train":>7} {"Eval":>6} {"Latest":>13} '
          f'{"Final":>7} {"Δ final":>8} {"Late":>7} {"Δ late":>7}')
    for dataset in DATASETS:
        base = runs[dataset, 'vanilla']
        for arm in ARMS:
            run = runs[dataset, arm]
            latest = '—'
            if run.evaluations:
                update = max(run.evaluations)
                latest = f'{short_step(update)}:{percent(run.evaluations[update]["success_percent"])}'
            progress = short_step(run.train_step) + ('✓' if run.completed else '')
            comparable = arm != 'vanilla' and paired[dataset]
            diff_final = delta(final_score(run), final_score(base)) if comparable else '—'
            diff_late = delta(run.late, base.late) if comparable else '—'
            print(f'{dataset.removesuffix("-navigate-v0"):24} {arm:8} {progress:>7} '
                  f'{len(run.evaluations):>3}/10 {latest:>13} {percent(final_score(run)):>7} '
                  f'{diff_final:>8} {percent(run.late):>7} {diff_late:>7}')

    print('\nFinal success by official goal (1M only, %):')
    for dataset in DATASETS:
        finals = {arm: runs[dataset, arm].final for arm in ARMS}
        if not any(finals.values()):
            continue
        print(f'  {dataset}')
        print(f'  {"Goal":<5} {"vanilla":>9} {"high":>9} {"Δ high":>8} {"low":>9} {"Δ low":>8}')
        for task in TASKS:
            scores = {arm: summary['tasks'][str(task)]['success_percent'] if summary else None
                      for arm, summary in finals.items()}
            diff_high = delta(scores['high'], scores['vanilla']) if paired[dataset] else '—'
            diff_low = delta(scores['low'], scores['vanilla']) if paired[dataset] else '—'
            print(f'  {task:<5} {percent(scores["vanilla"]):>9} {percent(scores["high"]):>9} '
                  f'{diff_high:>8} {percent(scores["low"]):>9} {diff_low:>8}')
    if not any(run.final for run in runs.values()):
        print('  No validated 1M evaluation yet.')
    if errors:
        print('\nValidation errors:', file=sys.stderr)
        for error in errors:
            print(f'  {error}', file=sys.stderr)
        return 1
    if require_complete and (normalized != len(runs) or eval_count != expected):
        print('\nSweep incomplete.', file=sys.stderr)
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    parser.add_argument('--require-complete', action='store_true',
                        help='Return nonzero until all 12 trainings and 120 evaluations validate.')
    args = parser.parse_args()
    if not (args.stage / 'runs').is_dir():
        parser.error(f'Expected stage with a runs directory: {args.stage}')
    return report(args.stage, args.require_complete)


if __name__ == '__main__':
    sys.exit(main())
