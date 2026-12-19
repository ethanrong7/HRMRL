"""Verify the six rented seed-4 fits and audit all eight seed-4 receipts.

Run locally as ``python3.12 verify_backup.py backup``. Only the standard
library is needed. Model checkpoints are read as bytes and never deserialized.
On success, write a SHA-256 manifest covering the files in the local backup.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile


HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))
import report


MANIFEST = 'verified-manifest.json'
RENTAL_DATASETS = (
    'antmaze-giant-navigate-v0',
    'humanoidmaze-large-navigate-v0',
    'pointmaze-giant-navigate-v0',
)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_reference():
    reference = report.read_json(HERE / 'reference.json')
    evaluator = digest(HERE.parents[1] / 'evaluate.py')
    hashes = dict(line.split('  ', 1)[::-1] for line in (HERE / 'code.sha256').read_text().splitlines())
    report.require(digest(HERE / 'reference.json') == hashes['reference.json'], 'bad reference')
    report.require(evaluator == hashes['evaluate.py'], 'bad evaluator')
    expected = [(dataset, arm, report.TRAIN_SEED) for dataset in RENTAL_DATASETS for arm in report.ARMS]
    actual = [(row['dataset'], row['arm'], row['seed']) for row in reference['tested']]
    report.require(actual == expected, 'unexpected rental reference roster')
    report.require_fields(reference, dict(planned_updates=report.UPDATES[-1],
                                          episodes_per_goal=report.EPISODES_PER_TASK,
                                          eval_seed=report.EVAL_SEED))
    return reference, evaluator


def prior_model(dataset, arm, reference):
    """Read the matching frozen seed-3 model recipe used for the formal roster."""
    models = report.read_json(HERE.parents[3] / 'results/hiql/models.json')
    record = models[f'3/{dataset}/{arm}']
    report.require_fields(record, dict(dataset=dataset, arm=arm, seed=3,
                                      smoke=False, source_sha256=reference['source'],
                                      dataset_sha256=reference['datasets'][dataset]))
    return record


def audit_backup(stage):
    reference, evaluator = read_reference()
    verified = {}

    def record_file(path, expected=None):
        report.require(path.is_file() and not path.is_symlink(), f'missing regular file: {path}')
        relative = path.relative_to(stage).as_posix()
        if relative not in verified:
            before = path.stat()
            checksum = digest(path)
            after = path.stat()
            report.require((before.st_size, before.st_mtime_ns, before.st_ino) ==
                           (after.st_size, after.st_mtime_ns, after.st_ino),
                           f'file changed during verification: {path}')
            verified[relative] = {'sha256': checksum, 'bytes': after.st_size}
        entry = verified[relative]
        if expected is not None:
            report.require(entry['sha256'] == expected, f'SHA-256 mismatch: {path}')
        return entry

    for marker in ('training.ok', 'evaluation.ok'):
        record_file(stage / marker)
    report.require((stage / 'runs').is_dir(), f'missing runs directory: {stage}')
    report.require(report.report(stage, require_complete=True) == 0, '8-run receipt audit failed')

    for test in reference['tested']:
        dataset, arm, seed = (test['dataset'], test['arm'], test['seed'])
        root = stage / 'runs' / dataset / arm
        metadata = report.read_json(root / 'run.json')
        print(f'Checking rental payload: {dataset}/{arm}', flush=True)
        report.require_fields(metadata, dict(dataset=dataset, arm=arm, seed=seed, smoke=False,
                                             schema_version=1, steps=report.UPDATES[-1],
                                             checkpoint_interval=report.UPDATES[0],
                                             dataset_filename=f'{dataset}.npz',
                                             dataset_sha256=reference['datasets'][dataset],
                                             source_sha256=reference['source'],
                                             source_config=test['source_config'],
                                             parameter_counts=test['parameters']))
        model = prior_model(dataset, arm, reference)
        report.require_fields(metadata, {key: model[key] for key in (
            'config', 'observation_shape', 'action_shape', 'buffer_elements',
            'rlc_revision', 'recipe_revision',
        )})
        runtime = metadata['runtime']
        report.require(runtime['platform'] == 'gpu' and '5090' in runtime['device_kind'],
                       f'unexpected rental training device: {root}')
        completion = report.read_json(root / 'completion.json')
        roster = report.read_json(root / 'evaluation_roster.json')
        roster_digest = reference['formal_rosters'][dataset]
        report.require_fields(roster, dict(evaluation_seed=report.EVAL_SEED, smoke=False,
                                           n=len(report.TASKS) * report.EPISODES_PER_TASK,
                                           roster_sha256=roster_digest))
        for name in ('run.json', 'completion.json', 'evaluation_roster.json', 'train.jsonl'):
            record_file(root / name)

        checkpoints = root / 'checkpoints'
        expected_names = {f'params_{update}.pkl' for update in report.UPDATES}
        report.require({p.name for p in checkpoints.glob('*.pkl')} == expected_names,
                       f'missing or unexpected weight files: {checkpoints}')
        report.require({p.name for p in checkpoints.glob('*.pkl.sha256')} ==
                       {name + '.sha256' for name in expected_names},
                       f'missing or unexpected checkpoint sidecars: {checkpoints}')
        for update in report.UPDATES:
            checkpoint = checkpoints / f'params_{update}.pkl'
            sidecar = checkpoint.with_name(checkpoint.name + '.sha256')
            record_file(sidecar)
            expected, name = sidecar.read_text().split()
            report.require(report.valid_sha256(expected) and name == checkpoint.name,
                           f'invalid checkpoint sidecar: {sidecar}')
            report.require(record_file(checkpoint, expected)['bytes'] > 0,
                           f'empty checkpoint: {checkpoint}')
            evaluation = root / f'eval-{update}'
            summary = report.read_json(evaluation / 'summary.json')
            report.require_fields(summary, dict(checkpoint_sha256=expected,
                                                 roster_sha256=roster_digest,
                                                 dataset_sha256=reference['datasets'][dataset],
                                                 evaluation_implementation_sha256=evaluator,
                                                 smoke_steps=None, temperature=0.0, action_noise=None))
            if update == report.UPDATES[-1]:
                report.require_fields(completion, dict(status='completed', step=update,
                                                       checkpoint=f'checkpoints/{name}', sha256=expected))
            record_file(evaluation / 'summary.json')
            record_file(evaluation / 'episodes.json', summary['episodes_sha256'])
            report.require(record_file(evaluation / 'arrays.npz', summary['arrays_sha256'])['bytes'] > 0,
                           f'empty evaluation arrays: {evaluation}')

    # Include the two Slurm metadata receipts and any accompanying backup files.
    for path in sorted(stage.rglob('*')):
        if path.is_file() and path != stage / MANIFEST:
            record_file(path)
    return dict(training_seed=report.TRAIN_SEED, training_count=8, evaluation_count=80,
                rental_checkpoint_count=60, rental_array_count=60,
                scientific_manifest_sha256=digest(HERE / 'code.sha256'),
                report_sha256=digest(HERE.parent / 'report.py'),
                files=verified)


def write_manifest(stage, manifest):
    with tempfile.NamedTemporaryFile(mode='w', dir=stage, prefix='.verification-',
                                     suffix='.tmp', delete=False) as stream:
        pending = Path(stream.name)
        try:
            json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
            stream.close()
            pending.replace(stage / MANIFEST)
        finally:
            pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backup', type=Path)
    args = parser.parse_args()
    stage = args.backup.resolve()
    try:
        manifest = audit_backup(stage)
        write_manifest(stage, manifest)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(f'Backup verification failed: {exc}', file=sys.stderr)
        return 1
    print(f'Verified 60 rental checkpoints and 60 rental evaluation arrays; '
          f'8/8 trainings and 80/80 evaluations passed the receipt audit.\n'
          f'Manifest: {stage / MANIFEST}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
