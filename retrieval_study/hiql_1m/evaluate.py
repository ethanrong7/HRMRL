"""Evaluate each HIQL checkpoint on a fixed panel of official OGBench goals."""

from argparse import ArgumentParser
from contextlib import ExitStack
from fcntl import LOCK_EX, flock
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

# The training entry point can use GPUs, but checkpoint restoration and policy
# inference for this entry point must stay on CPU.
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'

import gymnasium as gym
from gymnasium.envs.mujoco import MujocoEnv
import mujoco
import numpy as np
import ogbench  # Registers the OGBench environments.
from utils.reproducibility import derive_seed


DATASETS = {
    'antmaze-large-navigate-v0': 1000,
    'antmaze-giant-navigate-v0': 1000,
    'humanoidmaze-large-navigate-v0': 2000,
    'pointmaze-giant-navigate-v0': 1000,
}
ARMS = ('vanilla', 'high', 'low')
TASKS = (1, 2, 3, 4, 5)
UPDATES = tuple(range(100_000, 1_000_001, 100_000))
EVAL_SEED = 193007
EPISODES_PER_TASK = 50
SMOKE_STEPS = 5


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def array_digest(value):
    array = np.ascontiguousarray(value)
    hasher = sha256()
    hasher.update(repr((array.shape, array.dtype.str)).encode())
    hasher.update(array.tobytes())
    return hasher.hexdigest()


def roster_digest(records):
    keys = ('task', 'episode', 'reset_seed', 'actor_seed', 'initial_observation_sha256', 'goal_sha256')
    roster = [{key: record[key] for key in keys} for record in records]
    return sha256(json.dumps(roster, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def make_environment(dataset):
    """Use the native state environment without opening an OpenGL context."""
    def camera_only(env):
        env.mujoco_renderer.viewer = SimpleNamespace(cam=mujoco.MjvCamera())

    name = dataset.removesuffix('-navigate-v0') + '-v0'
    # The locomaze constructor initializes camera fields even in state mode.
    # Keep the native reset and simulation paths, and supply only the camera.
    with patch.object(MujocoEnv, 'render', camera_only):
        env = gym.make(name, render_mode=None)
    env.unwrapped.mujoco_renderer.viewer = None
    if (env.spec.max_episode_steps != DATASETS[dataset]
            or len(env.unwrapped.task_infos) != len(TASKS)
            or not isinstance(env.action_space, gym.spaces.Box)
            or not np.all(env.action_space.low == -1)
            or not np.all(env.action_space.high == 1)):
        env.close()
        raise RuntimeError(f'Unexpected native OGBench environment for {dataset}.')
    return env


def make_policy(agent):
    import jax

    # Vmap RLC's native action API over independent episode RNGs. Keep a
    # fixed batch size across the rollout to avoid shape-dependent recompiles
    # and changes in the compiled policy path when episodes finish early.
    @jax.jit
    def actions(current_agent, observations, goals, keys):
        def one_action(observation, goal, key):
            next_key, action_key = jax.random.split(key)
            action = current_agent.sample_actions(
                observations=observation, goals=goal, seed=action_key, temperature=0.0,
            )
            return action, next_key
        return jax.vmap(one_action)(observations, goals, keys)

    def policy(observations, goals, keys):
        return actions(agent, observations, goals, keys)
    return policy


def actor_keys(seeds):
    import jax
    return jax.vmap(jax.random.PRNGKey)(np.asarray(seeds, dtype=np.uint32))


def evaluate_task(envs, policy, task, smoke):
    records = []
    starts, goals = [], []
    task_seed = derive_seed(EVAL_SEED, task)
    for episode, env in enumerate(envs):
        reset_seed = derive_seed(task_seed, episode, 0)
        actor_seed = derive_seed(task_seed, episode, 1)
        observation, info = env.reset(seed=reset_seed, options={'task_id': task, 'render_goal': False})
        start = np.asarray(observation).copy()
        goal = np.asarray(info['goal']).copy()
        if start.shape != goal.shape or not np.isfinite(start).all() or not np.isfinite(goal).all():
            raise RuntimeError(f'Invalid state or goal for task {task}, episode {episode}.')
        starts.append(start)
        goals.append(goal)
        records.append(dict(
            task=task, episode=episode, reset_seed=reset_seed, actor_seed=actor_seed,
            initial_observation_sha256=array_digest(start), goal_sha256=array_digest(goal),
        ))
    starts = np.stack(starts)
    goals = np.stack(goals)
    observations = starts.copy()
    keys = actor_keys([record['actor_seed'] for record in records])
    low, high = envs[0].action_space.low, envs[0].action_space.high
    active = np.ones(len(envs), dtype=bool)
    horizon = envs[0].spec.max_episode_steps
    cap = SMOKE_STEPS if smoke else horizon

    for step in range(1, cap + 1):
        actions, next_keys = policy(observations, goals, keys)
        actions = np.asarray(actions)
        if actions.shape != (len(envs), *low.shape) or not np.isfinite(actions[active]).all():
            raise RuntimeError(f'Malformed or non-finite action for task {task} at step {step}.')
        if step == 1:
            # At temperature zero, changing the random stream must not change
            # a continuous HIQL actor's first action.
            alternate_keys = actor_keys([derive_seed(row['actor_seed'], 7) for row in records])
            alternate, _ = policy(observations, goals, alternate_keys)
            np.testing.assert_array_equal(actions, np.asarray(alternate))
        keys = next_keys
        actions = np.clip(actions, low, high)
        for episode in np.flatnonzero(active):
            env = envs[episode]
            observation, reward, terminated, truncated, info = env.step(actions[episode])
            observations[episode] = observation
            if not np.isfinite(observation).all() or not np.isfinite(reward):
                raise RuntimeError(f'Non-finite transition for task {task}, episode {episode}, step {step}.')
            if terminated or truncated or step == cap:
                if not smoke and not (terminated or truncated):
                    raise RuntimeError(f'Native horizon did not terminate task {task}, episode {episode}.')
                if info['success'] not in (0.0, 1.0):
                    raise RuntimeError(f'Invalid native success for task {task}, episode {episode}.')
                success = bool(info['success'])
                position_success = np.linalg.norm(env.unwrapped.get_xy() - env.unwrapped.cur_goal_xy) <= env.unwrapped._goal_tol
                if success != bool(position_success):
                    raise RuntimeError(f'Native success disagrees with final XY for task {task}, episode {episode}.')
                records[episode].update(
                    success=success, steps=step, terminated=bool(terminated), truncated=bool(truncated),
                    final_reward=float(reward), smoke_limit_reached=bool(smoke and not (terminated or truncated)),
                    final_observation_sha256=array_digest(observations[episode]),
                )
                active[episode] = False
        if not active.any():
            break
    return records, dict(initial_observations=starts, goals=goals, final_observations=observations)


def score(records):
    count = sum(row['success'] for row in records)
    n = len(records)
    return dict(n=n, success_count=count, success=count / n, success_percent=100 * count / n)


def run_evaluation(agent, dataset, update, arm, smoke):
    episodes = 1 if smoke else EPISODES_PER_TASK
    records = []
    panels = []
    started = perf_counter()
    policy = make_policy(agent)
    with ExitStack() as stack:
        envs = []
        for _ in range(episodes):
            env = make_environment(dataset)
            stack.callback(env.close)
            envs.append(env)
        for task in TASKS:
            print(f'{dataset} {arm} at {update}: evaluating official goal {task}/{len(TASKS)}', flush=True)
            task_records, panel = evaluate_task(envs, policy, task, smoke)
            print(json.dumps(dict(task=task, **score(task_records))), flush=True)
            records.extend(task_records)
            panels.append(panel)
    arrays = {key: np.concatenate([panel[key] for panel in panels]) for key in panels[0]}
    return records, arrays, perf_counter() - started


def verify_roster(out, records, checksum, smoke):
    # Every checkpoint for this run must use the same panel. Across arms the
    # collector can compare the same digest, and the saved arrays permit
    # exact reconstruction independent of the evaluator.
    with (out / '.roster.lock').open('a') as lock:
        flock(lock, LOCK_EX)
        path = out / 'evaluation_roster.json'
        receipt = dict(evaluation_seed=EVAL_SEED, smoke=smoke, n=len(records), roster_sha256=checksum)
        if path.exists():
            if read_json(path) != receipt:
                raise RuntimeError(f'Evaluation roster differs from prior checkpoints: {path}')
        else:
            write_json(path, receipt)


def evaluate(args):
    import jax
    from train import load_agent

    if jax.default_backend() != 'cpu':
        raise RuntimeError('HIQL evaluation must run on CPU.')
    identity = dict(dataset=args.dataset, arm=args.arm, seed=args.seed, smoke=args.smoke)
    run = read_json(args.out / 'run.json')
    if any(run.get(key) != value for key, value in identity.items()):
        raise RuntimeError(f'Run metadata differs from the requested evaluation: {args.out}')
    checkpoint = args.out / 'checkpoints' / f'params_{args.update}.pkl'
    checksum = digest(checkpoint)
    output = args.out / f'eval-{args.update}'
    output.mkdir(exist_ok=True)
    settings = dict(
        **identity, update=args.update, checkpoint_sha256=checksum,
        evaluation_seed=EVAL_SEED, episodes_per_task=1 if args.smoke else EPISODES_PER_TASK,
        native_horizon=DATASETS[args.dataset], smoke_steps=SMOKE_STEPS if args.smoke else None,
        temperature=0.0, action_noise=None,
        evaluation_implementation_sha256=digest(Path(__file__)),
    )
    summary_path = output / 'summary.json'
    with (output / '.eval.lock').open('a') as lock:
        flock(lock, LOCK_EX)
        if summary_path.exists():
            summary = read_json(summary_path)
            if (any(summary.get(key) != value for key, value in settings.items())
                    or summary['episodes_sha256'] != digest(output / 'episodes.json')
                    or summary['arrays_sha256'] != digest(output / 'arrays.npz')):
                raise RuntimeError(f'Existing evaluation is mismatched or corrupt: {output}')
            print(json.dumps(summary), flush=True)
            return
        agent = load_agent(checkpoint)
        if agent.config['discrete']:
            raise RuntimeError('The navigate benchmark requires continuous HIQL actors.')
        records, arrays, elapsed = run_evaluation(agent, args.dataset, args.update, args.arm, args.smoke)
        if digest(checkpoint) != checksum:
            raise RuntimeError(f'Checkpoint changed during evaluation: {checkpoint}')
        roster = roster_digest(records)
        verify_roster(args.out, records, roster, args.smoke)
        write_json(output / 'episodes.json', records)
        pending = output / 'arrays.tmp.npz'
        np.savez_compressed(pending, **arrays)
        pending.replace(output / 'arrays.npz')
        summary = dict(
            **settings, **score(records), tasks={str(task): score([row for row in records if row['task'] == task])
                                                for task in TASKS},
            roster_sha256=roster, episodes_sha256=digest(output / 'episodes.json'),
            arrays_sha256=digest(output / 'arrays.npz'), eval_seconds=elapsed,
            dataset_sha256=run['dataset_sha256'], backend=jax.default_backend(),
            jax_version=jax.__version__, gymnasium_version=gym.__version__, mujoco_version=mujoco.__version__,
        )
        write_json(summary_path, summary)
        print(json.dumps(summary), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=tuple(DATASETS), required=True)
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--data', type=Path, required=True, help='Training archive directory (checkpoint restores without loading it).')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--update', type=int, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.update not in ((2,) if args.smoke else UPDATES):
        parser.error('Specify update 2 for a smoke check or an evaluation checkpoint at a multiple of 100,000 through 1,000,000.')
    if not args.data.is_dir():
        parser.error(f'Missing training archive directory: {args.data}')
    evaluate(args)


if __name__ == '__main__':
    main()
