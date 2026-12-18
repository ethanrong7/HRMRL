"""Matched 100k CoGHP planner-refinement pilot."""

from argparse import ArgumentParser
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

from package import configure_imports, source_files

configure_imports()

from agents.coghp import CoGHPAgent, get_config
import gymnasium as gym
from gymnasium.envs.mujoco import MujocoEnv
import jax
import mujoco
import numpy as np
from ogbench.utils import load_dataset
from prepare_data import ARCHIVES
from sweep_profiles import SWEEP, SWEEP_CHECKPOINTS, SWEEP_EPISODES_PER_GOAL
from utils.datasets import Dataset, MultiHGCDataset
from utils.evaluation import derive_seed, evaluate
from utils.flax_utils import build_checkpoint_metadata, restore_agent, save_agent

HERE = Path(__file__).resolve().parent
STITCH = 'antmaze-medium-stitch-v0'
ARCHIVE = f'{STITCH}.npz'
TASKS = (1, 2, 3, 4, 5)
METHODS = {'coghp': 1, 'coghp-refine3': 3}
CHECKPOINTS = (25_000, 50_000, 75_000, 100_000)
EVAL_SEED = 188201


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def array_digest(tree):
    hasher = sha256()
    for leaf in jax.tree_util.tree_leaves(tree):
        array = np.asarray(leaf)
        hasher.update(repr((array.shape, array.dtype.str)).encode())
        hasher.update(array.tobytes())
    return hasher.hexdigest()


def config(passes, dataset=STITCH):
    cfg = get_config()
    cfg.update(SWEEP[dataset][1])
    cfg.high_actor_refinement_passes = passes
    return cfg


def load_data(directory, dataset, expected_hash):
    archive = directory / f'{dataset}.npz'
    if not archive.is_file() or digest(archive) != expected_hash:
        raise RuntimeError(f'Missing or mismatched official archive: {archive}. Run setup first.')
    return load_dataset(str(archive), compact_dataset=True)


def initialize(rows, seed, passes, source, dataset_name):
    cfg = config(passes, dataset_name)
    data_seed = derive_seed(seed, 1)
    dataset = Dataset.create(seed=data_seed, **rows)
    sampler = MultiHGCDataset(dataset, cfg, rng=np.random.default_rng(data_seed))
    agent = CoGHPAgent.create(seed, dataset['observations'][:1], dataset['actions'][:1], cfg)
    metadata = build_checkpoint_metadata(cfg, environment=dataset_name, seed=seed,
                                         git_commit=source['commit'], code_signature=source['signature'])
    return agent, sampler, cfg, metadata


def source_receipt():
    files = {name: digest(path) for name, path in source_files()}
    signature = sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return dict(commit=f"source-sha256:{signature}", signature=signature, files=files)


def open_manifest(out, seed, smoke, source, dataset, archive_hash, sweep):
    path = out / 'protocol.json'
    expected = dict(
        dataset=dataset, archive_sha256=archive_hash, seed=seed, source=source,
        jax=jax.__version__, smoke=smoke, sweep=sweep,
        updates=[2] if smoke else list(SWEEP_CHECKPOINTS if sweep else CHECKPOINTS),
        methods=METHODS, config=config(1, dataset).to_dict(), eval_seed=EVAL_SEED,
        episodes_per_task=1 if smoke else SWEEP_EPISODES_PER_GOAL if sweep else 20, eval_tasks=list(TASKS),
    )
    # ConfigDict uses tuples in memory and lists on disk.
    expected = json.loads(json.dumps(expected))
    if path.exists():
        if read(path) != expected:
            raise RuntimeError(f'Run settings or source changed: {path}. Choose a new output directory.')
    else:
        write(path, expected)
    return expected


def verify_device(cpu_smoke):
    devices = jax.devices()
    if cpu_smoke and len(devices) == 1 and devices[0].platform == 'cpu':
        return
    if len(devices) != 1 or devices[0].platform not in ('gpu', 'cuda'):
        raise RuntimeError(f'Expected one visible CUDA device, found {devices}.')
    x = jax.numpy.arange(32, dtype=jax.numpy.float32)
    product = jax.jit(lambda a: a @ a)(x)
    if not np.isfinite(np.asarray(product)):
        raise RuntimeError('CUDA preflight produced a nonfinite result.')
    print(f'Using {devices[0].device_kind}, JAX {jax.__version__}', flush=True)


def verified_checkpoint(agent, metadata, directory, update):
    receipt = read(directory / f'state-{update}.json')
    if receipt['update'] != update or receipt['checkpoint_sha256'] != digest(directory / f'params_{update}.pkl'):
        raise RuntimeError(f'Checkpoint receipt mismatch: {directory}')
    agent = restore_agent(agent, str(directory), update, expected_checkpoint_metadata=metadata,
                          require_checkpoint_metadata=True)
    if int(agent.network.step) != update + 1 or array_digest(agent.network.params) != receipt['params_sha256']:
        raise RuntimeError(f'Checkpoint parameters or step mismatch: {directory}')
    return agent, receipt


def fit(rows, out, protocol, *, build_agent=initialize, check_training=None):
    completed = {}
    for method, setting in protocol['methods'].items():
        agent, sampler, cfg, metadata = build_agent(
            rows, protocol['seed'], setting, protocol['source'], protocol['dataset'])
        initial = array_digest((agent.network.params, agent.rng))
        completed[method] = []
        previous = 0
        parent_digest = None
        for update in protocol['updates']:
            dest = out / method / str(update)
            dest.parent.mkdir(exist_ok=True)
            if dest.exists():
                agent, state = verified_checkpoint(agent, metadata, dest, update)
                if (state['previous'], state['parent_sha256'], state['initial_sha256']) != (previous, parent_digest, initial):
                    raise RuntimeError(f'Checkpoint parent mismatch: {dest}')
                sampler.rng.bit_generator.state = state['sampler_rng']
            else:
                stage = Path(mkdtemp(prefix=f'.{update}-', dir=dest.parent))
                started = perf_counter()
                with (stage / 'train.jsonl').open('x') as log:
                    for step in range(previous + 1, update + 1):
                        batch = sampler.sample(cfg.batch_size)
                        if step == previous + 1:
                            first_batch = array_digest(batch)
                        agent, metrics = agent.update(batch)
                        if step in (previous + 1, update) or step % 1000 == 0:
                            values = {name: float(np.asarray(value).mean()) for name, value in metrics.items()}
                            if not all(np.isfinite(value) for value in values.values()):
                                raise FloatingPointError(f'{method}: nonfinite training metrics at {step}')
                            log.write(json.dumps(dict(update=step, seconds=perf_counter() - started, metrics=values)) + '\n')
                            log.flush()
                            print(f'{method}: {step}/{protocol["updates"][-1]}', flush=True)
                seconds = perf_counter() - started
                save_agent(agent, str(stage), update, checkpoint_metadata=metadata)
                state = dict(update=update, previous=previous, parent_sha256=parent_digest, initial_sha256=initial,
                             first_batch_sha256=first_batch, sampler_rng=sampler.rng.bit_generator.state,
                             checkpoint_sha256=digest(stage / f'params_{update}.pkl'),
                             params_sha256=array_digest(agent.network.params), train_seconds=seconds,
                             device=jax.devices()[0].device_kind,
                             parameters=sum(leaf.size for leaf in jax.tree_util.tree_leaves(agent.network.params)))
                write(stage / f'state-{update}.json', state)
                if int(agent.network.step) != update + 1:
                    raise RuntimeError(f'{method}: wrong update count')
                stage.rename(dest)
            completed[method].append(state)
            previous, parent_digest = update, state['checkpoint_sha256']

    (check_training or check_pair)(completed)
    write(out / 'training.json', {method: dict(
        parameters=states[-1]['parameters'], train_seconds=sum(state['train_seconds'] for state in states),
        updates=[state['update'] for state in states],
    ) for method, states in completed.items()})


def check_pair(receipts):
    for first, second in zip(*receipts.values(), strict=True):
        for key in ('update', 'initial_sha256', 'first_batch_sha256', 'sampler_rng', 'parameters'):
            if first[key] != second[key]:
                raise RuntimeError(f'Paired training mismatch at {first["update"]} in {key}')


def make_environment(dataset=STITCH, *, episode_cap=None):
    def camera_only(env):
        env.mujoco_renderer.viewer = SimpleNamespace(cam=mujoco.MjvCamera())

    env_name = dataset.rsplit('-', 2)[0] + '-v0'
    if dataset.startswith(('antmaze-', 'humanoidmaze-')):
        # Locomaze initializes a camera even in state-only mode.
        with patch.object(MujocoEnv, 'render', camera_only):
            env = gym.make(env_name, render_mode=None)
        env.unwrapped.mujoco_renderer.viewer = None
    else:
        env = gym.make(env_name, render_mode=None)
    expected_cap = SWEEP[dataset][0] if episode_cap is None else episode_cap
    if env.spec.max_episode_steps != expected_cap or len(env.unwrapped.task_infos) != len(TASKS):
        env.close()
        raise RuntimeError(f'Unexpected OGBench layout for {dataset}.')
    return env


def route_group(env, observation, goal):
    start, target = observation[:2], goal[:2]
    waypoint, distances = env.get_oracle_subgoal(start, target)
    if distances[env.xy_to_ij(start)] < 1:
        return 'ambiguous'
    move, direct = waypoint - start, target - start
    if min(np.linalg.norm(move), np.linalg.norm(direct)) < 0.75:
        return 'ambiguous'
    return 'detour' if move @ direct < 0 else 'other'


def evaluate_arms(rows, out, protocol, *, build_agent=initialize, check_training=check_pair,
                  environment=make_environment):
    if jax.default_backend() != 'cpu':
        raise RuntimeError('Run the evaluation with JAX_PLATFORMS=cpu.')
    update = protocol['updates'][-1]
    states = {method: [read(out / method / str(mark) / f'state-{mark}.json') for mark in protocol['updates']]
              for method in protocol['methods']}
    check_training(states)
    records = {}
    anchors = {}
    policies = {}
    elapsed = {}
    output = out / f'eval-{update}'
    output.mkdir(exist_ok=True)
    for method, setting in protocol['methods'].items():
        dataset = protocol['dataset']
        agent, _, cfg, metadata = build_agent(rows, protocol['seed'], setting, protocol['source'], dataset)
        agent, receipt = verified_checkpoint(agent, metadata, out / method / str(update), update)
        policies[method] = receipt['checkpoint_sha256']
        directory = output / method
        directory.mkdir(exist_ok=True)
        records[method] = []
        started = perf_counter()
        env = environment(dataset)
        # A wall-only route label cannot represent transitions through teleporters.
        measure_detour = dataset.startswith(('antmaze-', 'humanoidmaze-')) and '-teleport-' not in dataset
        try:
            for task in TASKS:
                print(f'Evaluating {method} goal {task}/{len(TASKS)} at {update}', flush=True)
                _, trajectories, _ = evaluate(
                    agent, env, task_id=task, config=cfg, num_eval_episodes=protocol['episodes_per_task'],
                    seed=derive_seed(protocol['eval_seed'], task), record_trajectory_metadata=True,
                )
                for episode, trace in enumerate(trajectories):
                    info = trace['_metadata']
                    goal = info['goal']
                    observations = np.concatenate((trace['observation'], trace['next_observation'][-1][None]))
                    actions = np.asarray(trace['action'])
                    start = observations[0]
                    closest_xy = None
                    if measure_detour:
                        distance = np.linalg.norm(observations[:, :2] - goal[:2], axis=1)
                        if bool(distance[-1] <= env.unwrapped._goal_tol) != info['success']:
                            raise RuntimeError('Native termination disagrees with the recorded final XY.')
                        closest_xy = float(distance.min())
                    key = (task, episode, info['episode_seed'], info['actor_seed'])
                    anchor = anchors.setdefault(key, (start, goal))
                    np.testing.assert_array_equal(start, anchor[0])
                    np.testing.assert_array_equal(goal, anchor[1])
                    group = route_group(env.unwrapped, start, goal) if measure_detour else 'not_applicable'
                    artifact = directory / f'task-{task}-{episode}.npz'
                    trace_fields = dict(goal=goal, terminated=info['terminated'], truncated=info['truncated'])
                    if protocol['sweep']:
                        # Keep enough to audit exact pairing and native outcomes across 6,500 episodes.
                        trace_fields.update(observations=observations[[0, -1]], final_reward=trace['reward'][-1])
                    else:
                        trace_fields.update(observations=observations, actions=actions)
                    np.savez_compressed(artifact, **trace_fields)
                    records[method].append(dict(task=task, episode=episode, reset_seed=key[2], actor_seed=key[3],
                                                group=group, success=info['success'], steps=len(actions),
                                                closest_xy=closest_xy, trace=artifact.name,
                                                trace_sha256=digest(artifact)))
        finally:
            env.close()
        elapsed[method] = perf_counter() - started
        write(directory / 'episodes.json', records[method])
    return records, policies, elapsed


def score(rows, out, protocol):
    records, policies, elapsed = evaluate_arms(rows, out, protocol)
    update = protocol['updates'][-1]
    output = out / f'eval-{update}'
    result = dict(dataset=protocol['dataset'], update=update, seed=protocol['seed'],
                  eval_seed=protocol['eval_seed'], checkpoints=policies,
                  eval_seconds=elapsed, comparisons=compare(records))
    main = result['comparisons']['overall']
    other = result['comparisons']['other']
    result['replication_signal'] = (
        not protocol['smoke'] and main['difference_pp'] >= 10 and (other['n'] == 0 or other['difference_pp'] >= -5)
    )
    write(output / 'paired.json', result)
    print(json.dumps(result, indent=2), flush=True)


def compare(records):
    return compare_pair(*records.values(), 'coghp', 'coghp_refine3')


def compare_pair(plain, refined, reference, treatment):
    fields = ('task', 'episode', 'reset_seed', 'actor_seed', 'group')
    for left, right in zip(plain, refined, strict=True):
        if any(left[name] != right[name] for name in fields):
            raise RuntimeError('Evaluation rosters differ.')
    tasks = np.array([row['task'] for row in plain])
    groups = np.array([row['group'] for row in plain])
    left = np.array([row['success'] for row in plain], dtype=int)
    right = np.array([row['success'] for row in refined], dtype=int)
    masks = {'overall': np.ones(len(left), dtype=bool)}
    masks.update({f'task_{task}': tasks == task for task in TASKS})
    masks.update({group: groups == group for group in ('detour', 'other', 'ambiguous')})
    result = {}
    for name, mask in masks.items():
        values, strata = (right - left)[mask], tasks[mask]
        n = len(values)
        interval = None
        if n:
            rng = np.random.default_rng(EVAL_SEED)
            bootstrap = np.zeros(10_000)
            for task in np.unique(strata):
                group = values[strata == task]
                bootstrap += group[rng.integers(len(group), size=(len(bootstrap), len(group)))].sum(axis=1)
            interval = np.percentile(100 * bootstrap / n, [2.5, 97.5]).tolist()
        result[name] = dict(n=n, difference_pp=100 * float(values.mean()) if n else None,
                            paired_ci95_pp=interval, wins=int((values > 0).sum()),
                            losses=int((values < 0).sum()))
        result[name].update({reference: int(left[mask].sum()), treatment: int(right[mask].sum())})
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train', 'evaluate'))
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--data', type=Path, default=HERE / 'data')
    parser.add_argument('--dataset', choices=tuple(SWEEP), default=STITCH)
    parser.add_argument('--sweep', action='store_true', help='Use the paper-slate pilot schedule and compact trace format')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--cpu-smoke', action='store_true')
    args = parser.parse_args()
    if args.cpu_smoke and not args.smoke:
        parser.error('--cpu-smoke requires --smoke')
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be an unsigned 32-bit integer')
    suffix = f'{"smoke-" if args.smoke else ""}seed-{args.seed}'
    out = (args.out or HERE / 'runs' / suffix).resolve()
    if args.action == 'train':
        verify_device(args.cpu_smoke)
    elif not (out / 'protocol.json').is_file():
        parser.error(f'No training run found at {out}')
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        filename = f'{args.dataset}.npz'
        expected_hash = ARCHIVES.get(filename)
        if args.sweep:
            expected_hash = read(args.data / 'archives.json')[args.dataset]['sha256']
            if filename in ARCHIVES and expected_hash != ARCHIVES[filename]:
                raise RuntimeError(f'Sweep archive disagrees with the verified original: {filename}')
        if expected_hash is None:
            parser.error('This dataset needs --sweep and its archive manifest.')
        protocol = open_manifest(out, args.seed, args.smoke, source_receipt(), args.dataset, expected_hash, args.sweep)
        rows = load_data(args.data.resolve(), args.dataset, expected_hash)
        if args.action == 'train':
            fit(rows, out, protocol)
        else:
            score(rows, out, protocol)


if __name__ == '__main__':
    main()
