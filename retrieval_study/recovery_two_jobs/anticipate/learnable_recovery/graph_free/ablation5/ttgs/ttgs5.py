"""Triggered TTGS-L2. Graph and chooser use body position, actions use complete goals."""
from hashlib import sha256
from time import perf_counter
import numpy as np
from scipy.spatial.distance import cdist

N = 4000
NODE_SEED = 3
TAU, T = 24., 48.


def graph(xy, unit):
    # Dense all-pairs soft costs. Work in blocks to limit transient memory.
    weights = cdist(xy, xy)
    weights /= unit
    np.maximum(weights, 1., out=weights)
    for start in range(0, len(weights), 128):
        block = weights[start:start+128]
        expensive = block > TAU
        with np.errstate(over="ignore"):
            block[expensive] *= np.power(1000., block[expensive] / TAU)
    np.fill_diagonal(weights, np.inf)
    return weights


def tree(weights, destination):
    """Dijkstra from the destination, valid since L2 weights are symmetric."""
    n = len(weights)
    cost = np.full(n, np.inf)
    cost[destination] = 0.
    successor = np.full(n, -1, np.int32)
    unsettled = cost.copy()
    for _ in range(n):
        u = int(unsettled.argmin())
        if not np.isfinite(unsettled[u]):
            raise ValueError("TTGS-L2 graph disconnected by overflow")
        alternative = weights[u] + cost[u]
        better = alternative < cost
        cost[better] = unsettled[better] = alternative[better]
        successor[better] = u
        unsettled[u] = np.inf
    return successor, cost


def choose(state, goal, points, radius2, progress):
    """Return updated monotone progress and route index (-1 is native)."""
    delta = points - state[:2]
    dist2 = np.einsum("ij,ij->i", delta, delta)
    k = max(progress, int(dist2.argmin()))
    dg = state[:2] - goal[:2]
    if dg @ dg <= radius2:
        return k, -1
    ahead = np.flatnonzero(dist2[k+1:] < radius2)
    if len(ahead):
        return k, k + 1 + int(ahead[-1])
    nxt = min(k + 1, len(points) - 1)
    if nxt == len(points) - 1:
        residual = points[-1] - goal[:2]
        if residual @ residual > radius2:
            return k, -1
    return k, nxt


class Planner:
    def __init__(self, dataset, raw, actor, case):
        started = perf_counter()
        with np.load(raw, allow_pickle=False) as data:
            observations = data["observations"]
            ends = data["terminals"].reshape(-1)
            assert len(ends) == len(observations) and ends[-1]
            ids = np.random.default_rng(NODE_SEED).choice(len(ends), size=N, replace=False)
            self.nodes = observations[ids].astype(np.float32)
            xy = observations[:, :2].astype(np.float64)
        del observations
        # Exclude cross-episode resets. Retain physical transitions into terminal rows.
        self.unit = float(np.linalg.norm(np.diff(xy, axis=0), axis=1)[ends[:-1] == 0].mean())
        assert np.isfinite(self.unit) and self.unit > 0 and np.isfinite(self.nodes).all()
        self.radius2 = (T * self.unit) ** 2
        self.xy = self.nodes[:, :2].astype(np.float64)
        self.weights = graph(self.xy, self.unit)
        self.trees = {}
        self.metadata = dict(method="triggered_ttgs_l2", dataset=dataset, n=N,
                             seed=NODE_SEED, tau=TAU, threshold=T, step_length=self.unit,
                             radius=T*self.unit, node_sha256=sha256(self.nodes.tobytes()).hexdigest(),
                             ids_sha256=sha256(ids.tobytes()).hexdigest(),
                             weight_bytes=self.weights.nbytes, build_s=perf_counter()-started)

    def route(self, state, goal):
        src, dst = map(int, cdist(np.array([state[:2], goal[:2]]), self.xy).argmin(axis=1))
        if dst not in self.trees:
            self.trees[dst] = tree(self.weights, dst)
        successor, costs = self.trees[dst]
        route = [src]
        while route[-1] != dst:
            route.append(int(successor[route[-1]]))
            assert 0 <= route[-1] < N and len(route) <= N
        path = np.asarray(route, dtype=np.int32)
        cost = float(costs[src])
        assert np.isclose(self.weights[path[:-1], path[1:]].sum(), cost)
        return path, cost

    def propose(self, state, native_goal, **unused):
        # Only the schedule is shared. The route is generated in Adapter at each grant.
        return None, {}

    def adapter(self, timing, support, seeds):
        return Adapter(self, timing, support, seeds)


class Adapter:
    def __init__(self, planner, timing, support, seeds):
        self.planner = planner
        roster = [dict(controller_seed=int(seed)) for seed in seeds]
        self.policy = timing.ScheduledPolicy(support, planner, roster, "ttgs", "repeat", 2)
        self.events = [[] for _ in seeds]
        self.live = {}

    def goals(self, t, obs, native, active):
        cmd, exposed, _ = self.policy.commands(t, obs, native, active)
        p = self.planner
        for i in np.flatnonzero(exposed):
            request = self.policy.histories[i][-1]
            if request["t"] == t:
                route, cost = p.route(obs[i], native[i])
                self.live[i] = route, p.xy[route], 0
                d = dict(route_len=len(route), cost=cost, source=int(route[0]),
                         destination=int(route[-1]), route_sha256=sha256(route.tobytes()).hexdigest(),
                         graph_steps=0, native_steps=0, changed_steps=0)
                self.events[i].append(dict(request, duration=50, diagnostics=d))
            event = self.events[i][-1]
            route, points, progress = self.live[i]
            k, j = choose(obs[i], native[i], points, p.radius2, progress)
            self.live[i] = route, points, k
            if j >= 0:
                cmd[i] = p.nodes[route[j]]
            d = event["diagnostics"]
            d["graph_steps" if j >= 0 else "native_steps"] += 1
            d["changed_steps"] += int(np.any(cmd[i] != native[i]))
            # Existing native evaluators check target on every active tick.
            event.update(target=cmd[i].tolist(), target_xy=cmd[i, :2].tolist(),
                         exposed_steps=request["exposed_steps"], selected=j >= 0)
            if request["t"] == t:
                d.update(initial_index=j, first_target_xy=event["target_xy"])
            d["final_index"] = j
        return cmd
