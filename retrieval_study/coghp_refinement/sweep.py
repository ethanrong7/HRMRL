"""Run and summarize the 13-dataset CoGHP refinement comparison."""

from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from package import configure_imports

configure_imports()

from prepare_data import ARCHIVES, URL
from sweep_profiles import SWEEP

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def inventory(data, selected):
    path = data / 'archives.json'
    previous = read(path) if path.is_file() else {}
    result = dict(previous)
    for dataset in selected:
        name = f'{dataset}.npz'
        archive = data / name
        if not archive.is_file():
            raise FileNotFoundError(f'Missing official OGBench archive {archive}')
        with archive.open('rb') as stream:
            sha = file_digest(stream, 'sha256').hexdigest()
        if name in ARCHIVES and sha != ARCHIVES[name]:
            raise RuntimeError(f'{name} disagrees with the verified OGBench archive.')
        with zipfile.ZipFile(archive) as entries:
            if not {'observations.npy', 'actions.npy', 'terminals.npy'}.issubset(entries.namelist()):
                raise RuntimeError(f'{archive} does not have the expected OGBench fields.')
        receipt = dict(url=f'{URL}/{name}', sha256=sha, bytes=archive.stat().st_size)
        if dataset in previous and previous[dataset] != receipt:
            raise RuntimeError(f'The previously inventoried archive changed: {dataset}')
        result[dataset] = receipt
        print(f'{dataset}: {receipt["bytes"]:,} bytes, sha256 {sha}', flush=True)
    write(path, result)


def dispatch(action, data, out, seed, selected):
    receipt = read(data / 'archives.json')
    failures = {}
    for dataset in selected:
        if dataset not in receipt:
            raise RuntimeError(f'{dataset} has no archive receipt.')
        target = out / dataset
        complete = target / ('training.json' if action == 'train' else 'eval-100000/paired.json')
        if complete.is_file() and (target / 'protocol.json').is_file():
            protocol = read(target / 'protocol.json')
            if (protocol['dataset'], protocol['seed'], protocol['archive_sha256']) != (dataset, seed, receipt[dataset]['sha256']):
                raise RuntimeError(f'Existing output uses different inputs: {target}')
            if action != 'smoke':
                print(f'Reusing completed {action}: {dataset}', flush=True)
                continue
        if action == 'evaluate' and not (target / 'training.json').is_file():
            failures[dataset] = 'missing_complete_training'
            continue
        evaluator = 'play_eval.py' if dataset.startswith(('cube-', 'scene-')) else 'pilot.py'
        args = ['--sweep', '--dataset', dataset, '--seed', str(seed), '--out', str(target), '--data', str(data)]
        env = os.environ | {
            'JAX_ENABLE_X64': '0', 'JAX_THREEFRY_PARTITIONABLE': 'false',
            'JAX_DEFAULT_MATMUL_PRECISION': 'highest', 'XLA_PYTHON_CLIENT_PREALLOCATE': 'false',
            'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
            'MUJOCO_GL': 'disable',
        }
        if action == 'smoke':
            commands = [
                ('pilot.py', 'train', ['--smoke', '--cpu-smoke'], 'cpu'),
                (evaluator, 'evaluate', ['--smoke'], 'cpu'),
            ]
        elif action == 'train':
            commands = [('pilot.py', 'train', [], 'cuda')]
        else:
            commands = [(evaluator, 'evaluate', [], 'cpu')]
        for script, phase, options, backend in commands:
            print(f'{phase} started: {dataset}', flush=True)
            command = [sys.executable, str(HERE / script), phase, *args, *options]
            completed = subprocess.run(command, env=env | {'JAX_PLATFORMS': backend})
            print(f'{phase} ended: {dataset} exit={completed.returncode}', flush=True)
            if completed.returncode:
                failures[dataset] = completed.returncode
                break
    write(out / f'{action}-dispatch.json', dict(datasets=selected, failures=failures))
    if failures:
        raise SystemExit(f'{action} has incomplete rows: {failures}')


def summary(out):
    results = {}
    training = {}
    for dataset in SWEEP:
        path = out / dataset
        train = path / 'training.json'
        if train.is_file():
            training[dataset] = read(train)
        report = path / 'eval-100000/paired.json'
        if report.is_file():
            result = read(report)
            paired = result['comparisons']['overall']
            if result['dataset'] != dataset or result['update'] != 100_000 or paired['n'] != 250:
                raise RuntimeError(f'Unexpected evaluation protocol: {report}')
            results[dataset] = paired
    signs = Counter('win' if row['difference_pp'] > 0 else 'loss' if row['difference_pp'] < 0 else 'tie'
                    for row in results.values())
    report = dict(results=results, training=training, pending=[name for name in SWEEP if name not in results],
                  refinement=signs, macro_difference_pp=(sum(row['difference_pp'] for row in results.values())
                                                        / len(results) if results else None))
    write(out / 'sweep.json', report)
    with (out / 'sweep.tsv').open('w', newline='') as handle:
        writer = csv.writer(handle, delimiter='\t')
        writer.writerow(('dataset', 'CoGHP successes', 'Refinement successes', 'trials', 'difference pp'))
        for dataset in SWEEP:
            row = results.get(dataset)
            writer.writerow((dataset, row['coghp'], row['coghp_refine3'], row['n'], row['difference_pp'])
                            if row is not None else (dataset, '', '', '', ''))
    print(json.dumps({key: report[key] for key in ('pending', 'refinement', 'macro_difference_pp')}, indent=2))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('inventory', 'smoke', 'train', 'evaluate', 'summarize'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--only', action='append', choices=tuple(SWEEP))
    args = parser.parse_args()
    selected = tuple(dict.fromkeys(args.only or SWEEP))
    out = args.out.resolve()
    if args.action == 'inventory':
        inventory(args.data.resolve(), selected)
    else:
        out.mkdir(parents=True, exist_ok=True)
        if args.action == 'summarize':
            summary(out)
        else:
            try:
                dispatch(args.action, args.data.resolve(), out, args.seed, selected)
            finally:
                if args.action == 'evaluate':
                    summary(out)


if __name__ == '__main__':
    main()
