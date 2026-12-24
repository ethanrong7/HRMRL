"""Transfer regional routing and one graph-supported continuation to locomotion."""

from collections import OrderedDict
from copy import copy
from dataclasses import replace

import numpy as np

import recovery
from retry import Retry
import forecast
from region import install_region

GAIN = 5.
RANDOM_RATE = .50
REGIONAL = {"region", "region_one", "region_random", "region_progress", "region_timing", "margin"}
SUCCESS_RADIUS = .5
OBS_DIMS = {
    f"{embodiment}maze-{size}-{kind}-v0": obs_dim
    for embodiment, obs_dim in (("ant", 29), ("humanoid", 69))
    for size in ("medium", "large", "giant", "teleport")
    for kind in ("navigate", "stitch")
}


def route_distances(index, points, routes):
    xy = np.asarray(points, dtype=np.float64)
    if routes is None:
        return np.full(xy.shape[:-1], np.nan)
    nodes, weights = forecast._lookup(index, xy)
    distances, _ = forecast._distances(nodes, weights, routes)
    return distances


def finite_or_none(value):
    return float(value) if np.isfinite(value) else None


class Gate(Retry):
    def __init__(self, index, seeds, arm, stage, dataset):
        # Radius, terminal set and post-request extension vary independently.
        # All other primitives are exactly R6.
        narrow = arm in {"margin","margin_alone","margin_one","margin_region",
                         "margin_progress","margin_timing"}
        regional = arm in {"region","region_one","margin","margin_region",
                            "margin_progress","margin_timing"}
        mapping = {"margin_alone":"audit", "margin_one":"one", "margin_region":"region",
                   "margin_progress":"region_progress", "margin_timing":"region_timing"}
        arm = mapping.get(arm,arm)
        if (arm not in REGIONAL | {"audit", "one"} or dataset not in OBS_DIMS
                or index.spec.obs_dim != OBS_DIMS[dataset]
                or index.spec.task_columns != (0, 1) or index.spec.task_scales != (1., 1.)
                or index.spec.manipulation or index.targets.ndim != 2 or index.targets.shape[1] != 2):
            raise ValueError("Unexpected AntMaze or HumanoidMaze XY navigation controller")
        if hasattr(index._routes, "_region_original"):
            raise ValueError("Contaminated replay index")
        if regional or narrow:
            index = copy(index)
            index.distance_cache = OrderedDict()
            if narrow:
                index.spec=replace(index.spec,goal_margin=SUCCESS_RADIUS)
            if regional:
                install_region(index, radius=SUCCESS_RADIUS)
        assert recovery.HORIZON == recovery.CHECK_INTERVAL == recovery.COOLDOWN == 50
        assert recovery.STRIDE == GAIN == 5.
        super().__init__(index, seeds)
        self.arm = arm
        self.limit = 1
        self.checks = [[] for _ in seeds]
        self.native = [None] * len(seeds)
        self.last = [None] * len(seeds)

    @staticmethod
    def _request_metrics(event, obs):
        event.update(origin=obs.tolist(), actual_gain=None, expected_gain=None, distance_closed=None,
                     target_distance_before=None, target_distance_after=None)

    def _register_native(self, i, obs, final, event, previous):
        if previous is not None:
            assert previous["first_retrigger"] is None
            previous["first_retrigger"] = event["t"]
            previous["first_retrigger_delay"] = event["t"] - previous["t"]
        event.update(extension=False, extension_count=0, extension_ts=[],
                     return_distance=None, first_retrigger=None, first_retrigger_delay=None)
        xy = obs[i, :2]
        self._request_metrics(event, xy)
        rows = np.asarray(event["candidate_rows"], dtype=np.int64)
        ids = np.searchsorted(self.index.rows, rows)
        assert np.all(ids < len(self.index.rows)) and np.array_equal(self.index.rows[ids], rows)
        top_row = int(rows[np.argmax(event["candidate_scores"])])
        nearby = [target for origin, target in self.interventions[i][:-1]
                  if np.linalg.norm(xy-origin) <= 1.][-3:]
        excluded = np.zeros(len(ids), dtype=bool)
        if nearby:
            gaps = np.linalg.norm(self.index.targets[ids, None, :] - np.asarray(nearby)[None, :, :], axis=2)
            excluded = np.any(gaps < 1., axis=1)
        routes = self.index._routes(final[i,:2])
        distances = route_distances(self.index, np.vstack([xy, self.index.targets[ids]]), routes)
        selected = int(np.flatnonzero(rows == event["train_row"])[0])
        event.update(native_candidate_count=len(ids), native_top_row=top_row,
                     retry_reselected=event["train_row"] != top_row,
                     retry_initial_excluded=int(excluded.sum()),
                     retry_selected_initially_excluded=bool(excluded[selected]),
                     native_current_graph_supported=bool(np.isfinite(distances[0])),
                     native_target_graph_supported=bool(np.isfinite(distances[selected+1])),
                     native_graph_gain=finite_or_none(distances[0]-distances[selected+1]),
                     native_supported_candidates=int(np.isfinite(distances[1:]).sum()))
        self.native[i] = self.last[i] = event

    def _extend(self, t, i, obs, final, out, proposal):
        ids, gaps, scores, gains, j, record = proposal
        native, last = self.native[i], self.last[i]
        k = ids[j]
        row = int(self.index.rows[k])
        xy, goal, target = obs[i, :2], final[i, :2], self.index.targets[k]
        self.targets[i] = final[i]
        self.targets[i, :2] = target
        out[i] = self.targets[i]
        self.until[i] = t + recovery.HORIZON
        self.next_allowed[i] = self.until[i] + recovery.COOLDOWN
        self.interventions[i].append((np.array(xy, dtype=np.float64), np.array(target, dtype=np.float64)))
        native["extension_ts"].append(t)
        native["extension_count"] += 1
        if native["extension_count"] == 1:
            native["extension_t"] = t
        previous_origin = np.asarray(last["origin"])
        event = dict(
            t=t, duration=recovery.HORIZON, extension=True, native_t=native["t"],
            previous_t=last["t"], extension_number=native["extension_count"],
            target=self.targets[i].tolist(), train_row=row, endpoint_row=row+recovery.HORIZON,
            train_episode=int(self.index.episodes[k]), start_gap=float(gaps[j]), score=float(scores[j]),
            stall_motion=float(np.linalg.norm(xy-previous_origin)),
            stall_progress=float(np.linalg.norm(previous_origin-goal)-np.linalg.norm(xy-goal)),
            goal_distance=float(np.linalg.norm(xy-goal)), candidate_graph_gain=record["candidate_gain"],
            candidate_rows=self.index.rows[ids].tolist(), candidate_episodes=self.index.episodes[ids].tolist(),
            candidate_scores=scores.tolist(), candidate_gaps=gaps.tolist())
        self._request_metrics(event, xy)
        event.update(ranked_candidate_gain=record["ranked_candidate_gain"],
                     ranked_candidate_row=record["ranked_candidate_row"],
                     selected_supported=record["selected_supported"])
        self.events[i].append(event)
        self.last[i] = event
        record["fire"] = True

    def _expiry(self, t, i, obs, final):
        native, last = self.native[i], self.last[i]
        xy, goal = obs[i, :2], final[i, :2]
        origin = np.asarray(last["origin"], dtype=np.float64)
        prior_target = np.asarray(last["target"][:2], dtype=np.float64)
        before = float(np.linalg.norm(origin-prior_target))
        after = float(np.linalg.norm(xy-prior_target))
        routes = self.index._routes(goal)
        d0, dt, dc = route_distances(self.index, np.stack([origin, prior_target, xy]), routes)
        expected_gain = finite_or_none(d0-dt)
        actual_gain = finite_or_none(d0-dc)
        last.update(actual_gain=actual_gain, expected_gain=expected_gain,
                    target_distance_before=before, target_distance_after=after, distance_closed=before-after)
        # At the cap, keep the completed segment's diagnostics on its event
        # but perform no additional extension check or model call.
        if native["extension_count"] >= self.limit:
            return None
        record = dict(t=t, native_t=native["t"], previous_t=last["t"], extension_count=native["extension_count"],
                      actual_gain=actual_gain, expected_gain=expected_gain, distance_closed=before-after,
                      target_distance_before=before, target_distance_after=after,
                      supported=bool(np.isfinite(dc)), eligible=False, fire=False, candidate_gain=None)
        self.checks[i].append(record)
        if not record["supported"]:
            record["reason"] = "unsupported_goal" if routes is None else "unsupported_current"
            return None
        if np.linalg.norm(xy-goal) <= self.index.spec.goal_margin:
            record["reason"] = "near_goal"
            return None
        ids, gaps = self.index.candidates(xy)
        if not len(ids):
            record.update(reason="no_candidate", no_candidate=True)
            return None
        scores = self.index.ranked_scores(xy, xy, goal, ids, gaps)
        gains = dc-route_distances(self.index, self.index.targets[ids], routes)
        finite = np.isfinite(gains)
        if not finite.any():
            record.update(supported=False, reason="unsupported_candidates")
            return None
        highest = np.max(gains[finite])
        j = int(np.argmax(np.where(finite & (gains == highest), scores, -np.inf)))
        record.update(candidate_gain=float(highest), candidate_row=int(self.index.rows[ids[j]]),
                      candidate_target=self.index.targets[ids[j]].tolist(), candidate_score=float(scores[j]),
                      ranked_candidate_gain=float(highest), ranked_candidate_row=int(self.index.rows[ids[j]]),
                      selected_supported=True, candidate_count=len(ids),
                      supported_candidates=int(finite.sum()))
        if highest < GAIN:
            record["reason"] = "insufficient_candidate_gain"
            return None
        record["eligible"] = True
        return ids, gaps, scores, gains, j, record

    def _resolve_proposals(self, t, obs, final, out, proposals):
        for i, proposal in proposals.items():
            ids, gaps, scores, gains, j, record = proposal
            if self.arm in ("audit", "region"):
                record["reason"] = "audit"
                continue
            if self.arm == "region_timing":
                fire = bool(self.rngs[i].random() < RANDOM_RATE)
            elif self.arm == "region_progress":
                actual = record["actual_gain"]
                fire = actual is not None and actual >= GAIN
                if actual is None:
                    record["reason"] = "unsupported_preceding_progress"
            else:
                fire = True
            if self.arm == "region_random":
                # Keep the same eligibility and timing as region_one. The
                # randomized waypoint comes from ALL original shortlist rows,
                # including graph-unsupported and regressing endpoints.
                j = int(self.rngs[i].integers(len(ids)))
                record.update(candidate_gain=finite_or_none(gains[j]),
                              candidate_row=int(self.index.rows[ids[j]]),
                              candidate_target=self.index.targets[ids[j]].tolist(),
                              candidate_score=float(scores[j]), selected_supported=bool(np.isfinite(gains[j])))
                proposal = ids, gaps, scores, gains, j, record
            record.setdefault("reason", "trigger" if fire else "condition_failed")
            if fire:
                self._extend(t, i, obs, final, out, proposal)

    def goals(self, t, obs, final_goals, active):
        # All native stalls, candidate ranking and retries remain frozen V2.
        out = super().goals(t, obs, final_goals, active)
        if t % recovery.CHECK_INTERVAL:
            return out
        proposals = {}
        for i in np.flatnonzero(active):
            native, last = self.native[i], self.last[i]
            if native is not None:
                if t-native["t"] == recovery.HORIZON+recovery.COOLDOWN:
                    native["return_distance"] = float(np.linalg.norm(obs[i,:2]-np.asarray(native["origin"])))
                if t-last["t"] == recovery.HORIZON:
                    assert self.until[i] == t and self.next_allowed[i] == t+recovery.COOLDOWN
                    proposal = self._expiry(t, i, obs, final_goals)
                    if proposal is not None:
                        proposals[i] = proposal
            latest = self.events[i][-1] if self.events[i] else None
            if latest is not None and latest["t"] == t and not latest.get("extension", False):
                self._register_native(i, obs, final_goals, latest, native)
        self._resolve_proposals(t, obs, final_goals, out, proposals)
        return out
