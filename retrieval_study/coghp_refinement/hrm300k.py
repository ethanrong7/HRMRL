"""Train and evaluate the original HRM high actor and two CoGHP controls."""

from argparse import ArgumentParser
from contextlib import nullcontext
import csv
from fcntl import LOCK_EX, flock
from pathlib import Path

from package import ROOT, configure_imports

configure_imports()

import numpy as np

from agents.coghp import CoGHPAgent, get_config as coghp_config
from agents.navigation import NavigationAgent, get_config as navigation_config
import pilot
from sweep import inventory
from utils.datasets import Dataset, MultiHGCDataset, NavigationDataset
from utils.flax_utils import build_checkpoint_metadata


# Episode cap, waypoint stride, feature size, and discount.
DATASETS = {
    'antmaze-giant-navigate-v0': (1000, 50, 128, .99),
    'antmaze-large-navigate-v0': (1000, 50, 128, .99),
    'antmaze-medium-navigate-v0': (1000, 25, 128, .99),
    'humanoidmaze-medium-navigate-v0': (2000, 100, 128, .995),
    'humanoidmaze-large-navigate-v0': (2000, 100, 128, .995),
    'humanoidmaze-giant-navigate-v0': (4000, 100, 128, .995),
    'scene-play-v0': (750, 10, 256, .99),
}
METHODS = {'coghp': 'coghp', 'joint_ff': 'joint_ff', 'hrm': 'hrm'}
STAGES = (100_000, 200_000, 300_000)
EVAL_STAGES = (100_000, 300_000)
EVAL_SEED = 193007
CONFIG_DIR = ROOT / 'HRP' / 'configs'


def config(method, dataset):
    if method == 'coghp':
        cfg = coghp_config()
        cfg.update(pilot.read(CONFIG_DIR / 'navigation_hrm_action.json')['common_agent'])
        agent_class = CoGHPAgent
    else:
        cfg = navigation_config('joint_planner')
        profile = pilot.read(CONFIG_DIR / 'joint_planner_v0_antmaze_giant.json')
        cfg.update(profile['common_agent'])
        cfg.update(profile['methods']['hrm_h4l2_m3']['overrides'])
        if method == 'joint_ff':
            cfg.planner_core_type = 'matched_feedforward'
        agent_class = NavigationAgent
    _, cfg.subgoal_steps, cfg.feature_dim, cfg.discount = DATASETS[dataset]
    cfg.num_subgoals = 3
    if dataset == 'scene-play-v0':
        cfg.gc_enc = None
    return cfg, agent_class


def initialize(rows, seed, method, source, dataset):
    cfg, agent_class = config(method, dataset)
    data_seed = pilot.derive_seed(seed, 1)
    data = Dataset.create(seed=data_seed, **rows)
    sampler = MultiHGCDataset(data, cfg, rng=np.random.default_rng(data_seed))
    if method != 'coghp':
        sampler = NavigationDataset(sampler, cfg)
    agent = agent_class.create(seed, data['observations'][:1], data['actions'][:1], cfg)
    metadata = build_checkpoint_metadata(cfg, environment=dataset, seed=seed,
                                         git_commit=source['commit'], code_signature=source['signature'])
    return agent, sampler, cfg, metadata


def check_batches(receipts):
    for stage in zip(*receipts.values(), strict=True):
        for key in ('update', 'first_batch_sha256', 'sampler_rng'):
            if any(state[key] != stage[0][key] for state in stage[1:]):
                raise RuntimeError(f'Matched training inputs differ at update {stage[0]["update"]} in {key}.')


def protocol(out, args, checksum):
    path = out / 'protocol.json'
    expected = dict(dataset=args.dataset, seed=0, archive_sha256=checksum, source=pilot.source_receipt(),
                    updates=[2] if args.smoke else list(STAGES), methods=METHODS, eval_seed=EVAL_SEED,
                    eval_tasks=list(pilot.TASKS), episodes_per_task=1 if args.smoke else 50,
                    sweep=True, smoke=args.smoke,
                    configs={method: config(method, args.dataset)[0].to_dict() for method in METHODS})
    # Checkpoint receipts use JSON-compatible scalar and list forms.
    import json
    expected = json.loads(json.dumps(expected))
    if path.is_file():
        if pilot.read(path) != expected:
            raise RuntimeError(f'Run inputs or source changed: {path}')
    elif args.action == 'train':
        pilot.write(path, expected)
    else:
        raise FileNotFoundError(path)
    return expected


def evaluate(rows, out, settings, update):
    settings = dict(settings, updates=[stage for stage in settings['updates'] if stage <= update])
    reset_protocol = nullcontext()
    if settings['dataset'] == 'scene-play-v0':
        from play_eval import paired_action_spaces, SeededActionReset
        reset_protocol = paired_action_spaces()
        wrap = SeededActionReset
    else:
        wrap = lambda env: env

    def make_environment(dataset):
        return wrap(pilot.make_environment(dataset, episode_cap=DATASETS[dataset][0]))

    with reset_protocol:
        rows_by_method, checkpoints, elapsed = pilot.evaluate_arms(
            rows, out, settings, build_agent=initialize, check_training=check_batches,
            environment=make_environment,
        )
    contrasts = {}
    for reference, treatment in (('joint_ff', 'hrm'), ('coghp', 'hrm'), ('coghp', 'joint_ff')):
        contrasts[f'{treatment}-vs-{reference}'] = pilot.compare_pair(
            rows_by_method[reference], rows_by_method[treatment], reference, treatment)
    result = dict(
        dataset=settings['dataset'], update=update, seed=settings['seed'], checkpoints=checkpoints,
        eval_seconds=elapsed, contrasts=contrasts,
        action_space_seed='derive_seed(episode_seed, 3)' if settings['dataset'] == 'scene-play-v0' else None,
    )
    pilot.write(out / f'eval-{update}' / 'paired.json', result)
    print(settings['dataset'], update, contrasts['hrm-vs-joint_ff']['overall'], flush=True)


def summarize(root):
    pending = root / 'summary.tmp'
    with pending.open('w', newline='') as stream:
        report = csv.writer(stream, delimiter='	')
        report.writerow(('dataset', 'updates', 'starts', 'CoGHP', 'joint feedforward', 'HRM',
                         'HRM vs CoGHP pp', 'HRM vs joint feedforward pp'))
        for dataset in DATASETS:
            for update in EVAL_STAGES:
                path = root / dataset / f'eval-{update}' / 'paired.json'
                if not path.is_file():
                    report.writerow((dataset, update))
                    continue
                contrasts = pilot.read(path)['contrasts']
                control = contrasts['hrm-vs-joint_ff']['overall']
                plain = contrasts['hrm-vs-coghp']['overall']
                report.writerow((dataset, update, control['n'], plain['coghp'], control['joint_ff'],
                                 control['hrm'], round(plain['difference_pp'], 4),
                                 round(control['difference_pp'], 4)))
    pending.replace(root / 'summary.tsv')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('inventory', 'train', 'evaluate', 'summarize'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--dataset', choices=tuple(DATASETS))
    parser.add_argument('--update', type=int, choices=(2, *EVAL_STAGES))
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--cpu-smoke', action='store_true')
    args = parser.parse_args()
    if args.action == 'summarize':
        summarize(args.out)
        return
    if args.dataset is None or (args.cpu_smoke and not args.smoke):
        parser.error('Specify a dataset. CPU training is restricted to smoke tests.')
    if args.action == 'inventory':
        inventory(args.data, (args.dataset,))
        return
    if args.action == 'train':
        pilot.verify_device(args.cpu_smoke)
    if args.action == 'evaluate' and args.update not in ((2,) if args.smoke else EVAL_STAGES):
        parser.error('Specify the evaluation checkpoint.')
    args.out.mkdir(parents=True, exist_ok=True)
    lock_name = '.train.lock' if args.action == 'train' else f'.eval-{args.update}.lock'
    with (args.out / lock_name).open('a') as lock:
        flock(lock, LOCK_EX)
        checksum = pilot.read(args.data / 'archives.json')[args.dataset]['sha256']
        settings = protocol(args.out, args, checksum)
        rows = pilot.load_data(args.data, args.dataset, checksum)
        if args.action == 'train':
            pilot.fit(rows, args.out, settings, build_agent=initialize, check_training=check_batches)
        else:
            evaluate(rows, args.out, settings, args.update)


if __name__ == '__main__':
    main()
