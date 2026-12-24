"""Paired, controller-neutral evaluation with the archived native environments."""

from contextlib import ExitStack
from time import perf_counter, process_time

import numpy as np


BATCH = 10


def read_training(path, obs_dim, action_dim):
    with np.load(path, allow_pickle=False) as data:
        obs = data['observations']
        actions = data['actions']
        terminals = data['terminals'].reshape(-1)
    n = len(terminals)
    if n < 2 or obs.shape != (n, obs_dim) or actions.shape != (n, action_dim):
        raise ValueError('Training archive dimensions differ from the frozen actor')
    if not terminals[-1] or not ((terminals == 0) | (terminals == 1)).all():
        raise ValueError('Training archive has malformed or incomplete episodes')
    for array in (obs, actions):
        if array.dtype.kind not in 'fiu':
            raise ValueError('Expected numeric training observations and actions')
        for start in range(0, n, 65536):
            if not np.isfinite(array[start:start + 65536]).all():
                raise ValueError('Nonfinite training observations or actions')
    for array in (obs, actions, terminals):
        array.setflags(write=False)
    return obs, actions, terminals


def readonly(array):
    value = array.view()
    value.setflags(write=False)
    return value


def optional_rows(values, shape, name):
    if values is None:
        return None, np.zeros(shape[0], dtype=bool)
    values = np.asarray(values)
    if values.shape != shape or values.dtype.kind not in 'fiu':
        raise ValueError(f'{name} must be a numeric array with shape {shape}')
    provided = np.isfinite(values).all(axis=1)
    omitted = np.isnan(values).all(axis=1)
    if not (provided | omitted).all():
        raise ValueError(f'{name} rows must be entirely finite or entirely NaN')
    return values, provided


def batched_metadata(metadata):
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise ValueError('Controller metadata must be a dictionary or None')
    data = {}
    for name, values in metadata.items():
        values = np.asarray(values)
        if (not isinstance(name, str) or not values.ndim or values.shape[0] != BATCH
                or values.dtype.kind not in 'bfiu' or not np.isfinite(values).all()):
            raise ValueError('Controller metadata must contain finite numeric arrays, one entry per row')
        data[name] = values
    if 'offered' in data and (data['offered'].shape != (BATCH,) or data['offered'].dtype.kind != 'b'):
        raise ValueError('Offered must be a boolean mask with shape (10,)')
    return data


def first_value(row, key, t):
    if row[key] is None:
        row[key] = t


def checked_actions(actor, obs, goals, shape):
    values = np.asarray(actor(obs, goals))
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError('Malformed frozen actor output')
    return np.clip(values, -1, 1)


def rollout(ev, dataset, task, envs, actor, mode, controller):
    started, cpu_started = perf_counter(), process_time()
    roster, obs, goals = ev.reset_batch(envs, dataset, task, range(BATCH))
    goals.setflags(write=False)
    active = np.ones(BATCH, dtype=bool)
    _, action_dim, horizon, _ = ev.DATASETS[dataset]
    action_shape = (BATCH, action_dim)
    observations = np.empty((horizon + 1, *obs.shape), dtype=obs.dtype)
    actions = np.empty((horizon, *action_shape), dtype=np.float64)
    observations[0] = obs
    rows = [dict(first_offer=None, first_intervention=None, last_intervention=None, first_action_change=None,
                 first_changed_command=None,
                 offered_steps=0, intervention_steps=0, direct_action_steps=0,
                 target_goal_steps=0, goal_changed_steps=0, action_changed_steps=0,
                 blended_action_steps=0, clipped_action_steps=0, offers=[]) for _ in roster]
    costs = dict(native_actor_calls=0, target_actor_calls=0, native_actor_seconds=0.,
                 target_actor_seconds=0., controller_seconds=0., simulator_seconds=0.)
    if controller is not None:
        start = perf_counter()
        controller.reset(readonly(obs.copy()), readonly(goals))
        costs['controller_seconds'] += perf_counter() - start
    if mode == 'vanilla' and controller is not None:
        raise ValueError('Vanilla must run without a controller')

    for t in range(horizon):
        start = perf_counter()
        native = checked_actions(actor, obs, goals, action_shape)
        costs['native_actor_calls'] += 1
        costs['native_actor_seconds'] += perf_counter() - start
        current = native.copy()
        if controller is not None:
            start = perf_counter()
            command = controller.propose(
                t, readonly(obs), readonly(goals), readonly(active), readonly(native), mode)
            if len(command) not in (3, 4):
                raise ValueError('Propose must return targets, actions, metadata and optional mix')
            targets, overrides, metadata = command[:3]
            mix = command[3] if len(command) == 4 else None
            targets, use_target = optional_rows(targets, goals.shape, 'targets')
            overrides, use_action = optional_rows(overrides, action_shape, 'actions')
            metadata = batched_metadata(metadata)
            if mix is None:
                weights = np.broadcast_to(use_action[:, None].astype(native.dtype), action_shape)
            else:
                mix = np.asarray(mix)
                if (mix.shape != action_shape or mix.dtype.kind not in 'fiu'
                        or not np.isfinite(mix).all() or (mix < 0).any() or (mix > 1).any()):
                    raise ValueError('Mix must be finite, shaped like native actions, and in [0, 1]')
                weights = np.where(use_action[:, None], mix, 0)
            intervention = active & (use_action | use_target)
            direct = active & (weights > 0).any(axis=1)
            retains_actor = (weights < 1).any(axis=1)
            use_target &= active & retains_actor
            offered = active & metadata.get('offered', intervention)
            changed_goal = np.zeros(BATCH, dtype=bool)
            clipped = np.zeros(BATCH, dtype=bool)
            if use_target.any():
                commanded = goals.copy()
                commanded[use_target] = targets[use_target]
                if not np.isfinite(commanded[use_target]).all():
                    raise ValueError('Proposed target overflows the native goal dtype')
                changed_goal = use_target & np.any(commanded != goals, axis=1)
                if changed_goal.any():
                    compute_start = perf_counter()
                    proposal = checked_actions(actor, obs, commanded, action_shape)
                    duration = perf_counter() - compute_start
                    costs['target_actor_calls'] += 1
                    costs['target_actor_seconds'] += duration
                    costs['controller_seconds'] -= duration
                    current[changed_goal] = proposal[changed_goal]
            if direct.any():
                w = weights[direct]
                applied = (1 - w) * current[direct] + w * overrides[direct]
                if not np.isfinite(applied).all():
                    raise ValueError('Proposed mixture overflows the action dtype')
                clipped[direct] = (np.abs(applied) > 1).any(axis=1)
                current[direct] = np.clip(applied, -1, 1)
            changed = active & np.any(current != native, axis=1)
            for i in np.flatnonzero(offered | intervention):
                row = rows[i]
                if offered[i]:
                    first_value(row, 'first_offer', t)
                    row['offered_steps'] += 1
                    if len(row['offers']) < 50:
                        row['offers'].append(dict(t=t, observation_sha256=ev.array_digest(obs[i]),
                                                  target_goal=targets[i].tolist() if use_target[i] else None,
                                                  proposed_action=overrides[i].tolist() if direct[i] else None,
                                                  mix=weights[i].tolist(),
                                                  native_action=native[i].tolist(), executed_action=current[i].tolist(),
                                                  metadata={k: v[i].tolist() for k, v in metadata.items()}))
                if intervention[i]:
                    first_value(row, 'first_intervention', t)
                    row['last_intervention'] = t
                    row['intervention_steps'] += 1
                    row['direct_action_steps'] += int(direct[i])
                    row['target_goal_steps'] += int(use_target[i])
                    row['goal_changed_steps'] += int(changed_goal[i])
                    row['blended_action_steps'] += int(direct[i] and retains_actor[i])
                    row['clipped_action_steps'] += int(clipped[i])
                if changed[i]:
                    if row['first_action_change'] is None:
                        row['first_changed_command'] = dict(t=t, native_action=native[i].tolist(),
                                                            executed_action=current[i].tolist(), mix=weights[i].tolist(),
                                                            target_goal=targets[i].tolist() if use_target[i] else None)
                    first_value(row, 'first_action_change', t)
                    row['action_changed_steps'] += 1
            costs['controller_seconds'] += perf_counter() - start
        actions[t] = current

        start = perf_counter()
        for i in np.flatnonzero(active):
            env = envs[i]
            observation, reward, terminated, truncated, info = env.step(current[i])
            if not np.isfinite(observation).all() or not np.isfinite(reward):
                raise ValueError('Nonfinite native transition')
            obs[i] = observation
            if terminated or truncated:
                if truncated and t + 1 != horizon:
                    raise ValueError('Premature native truncation')
                if ev.native_goal_identity(env, dataset, goals[i]) != roster[i]['native_goal_sha256']:
                    raise ValueError('Native simulator goal changed during rollout')
                rows[i].update(success=ev.native_success(env, dataset, info, reward),
                               final_reward=float(reward), steps=t + 1, terminated=bool(terminated),
                               truncated=bool(truncated), final_observation_sha256=ev.array_digest(obs[i]))
                active[i] = False
        costs['simulator_seconds'] += perf_counter() - start
        observations[t + 1] = obs
        if not active.any():
            break
    if active.any():
        raise ValueError('An episode exceeded its native deadline')
    costs.update(wall_seconds=perf_counter() - started, cpu_seconds=process_time() - cpu_started)
    return roster, rows, observations, actions, costs


def pair_arm(ev, result, reference, *, limit=None):
    roster, items, states, actions, _ = result
    ref_roster, ref_items, ref_states, ref_actions, _ = reference
    if roster != ref_roster:
        raise ValueError('Paired starts or native goal fingerprints differ')
    for i, (item, base) in enumerate(zip(items, ref_items, strict=True)):
        first = item['first_offer']
        intervention = item['first_intervention']
        change = item['first_action_change']
        events = [step for step in (first, intervention) if step is not None]
        prefix = min(events, default=item['steps'])
        if events and prefix >= min(base['steps'], item['steps']):
            raise ValueError('First intervention or offer falls outside the paired rollout')
        if limit is not None and item['intervention_steps'] > limit:
            raise ValueError('Intervention exceeds the preset action budget')
        if limit is not None and intervention is not None and (
                first is None or intervention < first or item['last_intervention'] >= first + limit):
            raise ValueError('Intervention falls outside the preset first-offer window')
        np.testing.assert_array_equal(states[:prefix + 1, i], ref_states[:prefix + 1, i])
        np.testing.assert_array_equal(actions[:prefix, i], ref_actions[:prefix, i])
        unchanged = item['steps'] if change is None else change
        if unchanged > base['steps']:
            raise ValueError('Trajectory continued past vanilla before any action change')
        np.testing.assert_array_equal(states[:unchanged + 1, i], ref_states[:unchanged + 1, i])
        np.testing.assert_array_equal(actions[:unchanged, i], ref_actions[:unchanged, i])
        if change is None:
            fields = ('success', 'steps', 'terminated', 'truncated', 'final_reward', 'final_observation_sha256')
            if any(item[field] != base[field] for field in fields):
                raise ValueError('Native outcome changed before any action change')
        item.update(prefix_steps=prefix, prefix_verified=True,
                    prefix_observations_sha256=ev.array_digest(states[:prefix + 1, i]),
                    prefix_actions_sha256=ev.array_digest(actions[:prefix, i]),
                    rescue=bool(item['success'] and not base['success']),
                    harm=bool(base['success'] and not item['success']))


def evaluate(ev, dataset, task, actor, modes, controller, *, limit=None, require_same_offer=False):
    with ExitStack() as stack:
        envs = []
        for _ in range(BATCH):
            env = ev.make_environment(dataset)
            stack.callback(env.close)
            envs.append(env)
        reference = rollout(ev, dataset, task, envs, actor, 'vanilla', None)
        roster, baseline, _, _, first_costs = reference
        pair_arm(ev, reference, reference)
        rows = [dict(**identity, arms={'vanilla': result})
                for identity, result in zip(roster, baseline, strict=True)]
        timing = {'vanilla': first_costs}
        first_offers = None
        for mode in modes:
            result = rollout(ev, dataset, task, envs, actor, mode, controller)
            _, items, _, _, timing[mode] = result
            pair_arm(ev, result, reference, limit=limit)
            if require_same_offer:
                offers = [item['first_offer'] for item in items]
                if first_offers is not None and offers != first_offers:
                    raise ValueError(f'{mode} first opportunities differ across controlled arms')
                first_offers = offers
            for row, item in zip(rows, items, strict=True):
                row['arms'][mode] = item
    summary_keys = ('success', 'rescue', 'harm', 'steps', 'offered_steps', 'intervention_steps',
                    'direct_action_steps', 'target_goal_steps', 'goal_changed_steps',
                    'action_changed_steps', 'blended_action_steps', 'clipped_action_steps')
    summary = {mode: {key: sum(row['arms'][mode][key] for row in rows) for key in summary_keys}
               for mode in ('vanilla', *modes)}
    return rows, summary, timing
