"""Recompute published outcomes from the CSVs using only the standard library."""
from collections import defaultdict
from csv import DictReader
from math import isclose
from pathlib import Path
from statistics import mean
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent / "results"


def rows(filename):
    with (ROOT / filename).open(newline="") as stream:
        return list(DictReader(stream))


def require(test, message):
    if not test:
        raise ValueError(message)


def verify_sweeps():
    groups = defaultdict(dict)
    episodes = rows("episodes.csv")
    for row in episodes:
        key = (row["study"], row["dataset"], int(row["updates"]), row["arm"])
        pair = int(row["task"]), int(row["episode"])
        require(pair not in groups[key], f"Duplicate {key} {pair}")
        require(row["success"] in ("0", "1") and int(row["steps"]) > 0, str(row))
        require(re.fullmatch("[a-f0-9]{64}", row["trace_sha256"]), "Invalid trace digest")
        groups[key][pair] = int(row["reset_seed"]), int(row["actor_seed"]), int(row["success"])

    def check(study, dataset, step, methods, n):
        expected = {(t, e) for t in range(1, 6) for e in range(n // 5)}
        panel = None
        counts = []
        for method in methods:
            key = (study, dataset, step, method)
            group = groups.pop(key)
            seeds = {k: v[:2] for k, v in group.items()}
            require(group.keys() == expected, f"Incomplete panel for {key}")
            require(panel is None or panel == seeds, f"Unpaired seeds for {key}")
            panel = seeds
            counts.append(sum(v[2] for v in group.values()))
        return counts

    arms = ["coghp", "coghp-refine3"]
    pilot = check("pilot", "antmaze-medium-stitch-v0", 100000, arms, 100)
    require(pilot == [42, 60], "Pilot counts changed")
    print("Stitch pilot successes out of 100", pilot)
    deltas = []
    for row in rows("refinement.csv"):
        obs = check("refinement", row["dataset"], 100000, arms, 250)
        require(int(row["trials"]) == 250 and obs == [int(row[c]) for c in
                ("CoGHP successes", "Refinement successes")], row)
        delta = 100 * (obs[1] - obs[0]) / 250
        require(isclose(delta, float(row["difference pp"]), abs_tol=1e-8), row)
        deltas.append(delta)
    require(len(deltas) == 13, "Expected 13 refinement datasets")
    print(f"100k refinement mean difference {mean(deltas):+.2f} pp")
    totals = [0, 0, 0]
    maps = defaultdict(set)
    for row in rows("planner.csv"):
        step = int(row["updates"])
        obs = check("planner", row["dataset"], step, ["coghp", "joint_ff", "hrm"], 250)
        maps[step].add(row["dataset"])
        require(int(row["starts"]) == 250 and obs == [int(row[c]) for c in
                ("CoGHP", "joint feedforward", "HRM")], row)
        for i, label in enumerate(["CoGHP", "joint feedforward"]):
            delta = 100 * (obs[2] - obs[i]) / 250
            require(isclose(delta, float(row[f"HRM vs {label} pp"]), abs_tol=1e-8), row)
        if step == 300000:
            totals = [s + x for s, x in zip(totals, obs)]
    require(set(maps) == {100000, 300000} and len(maps[100000]) == 7
            and maps[100000] == maps[300000], "Missing planner datasets")
    require(not groups and len(episodes) == 17200, "Unexpected evaluation coverage")
    print("300k successes out of 1,750 for CoGHP, joint FF and HRM", totals)
    print(f"{len(episodes):,} episode outcomes verified against summaries and matched seeds")


def verify_earlier_results():
    low = rows("low_actor.csv")
    pairs = {}
    for r in low:
        scores = [float(r[f"success_rate_{u}"]) for u in (800000, 900000, 1000000)]
        require(isclose(mean(scores), float(r["mean_success_rate"]), abs_tol=1e-10), r)
        pairs[r["environment"], r["method"], int(r["seed"])] = mean(scores), scores[-1]
    envs = {r["environment"] for r in low}
    require(len(envs) == 9 and len(low) == len(pairs) == 54, "Incomplete low-actor archive")
    for i, label in enumerate(["late mean", "1M"]):
        delta = mean(100 * (pairs[d, "hrm_h2l2_truncated", s][i] - pairs[d, "coghp", s][i])
                     for d in envs for s in range(3))
        print(f"54 low-actor runs, {label} difference {delta:+.2f} pp")
    high = rows("high_actor.csv")
    require(len(high) == len({(r["version"], r["planner"], r["beta"]) for r in high}) == 26,
            "Incomplete high-actor grid")
    for r in high:
        late = mean(float(r[str(u)]) for u in (800000, 900000, 1000000))
        require(abs(late - float(r["late_percent"])) < 0.0051, r)
    print("26 prior high-actor checkpoint means verified")


if __name__ == "__main__":
    verify_sweeps()
    verify_earlier_results()
    subprocess.run([sys.executable, "-B", str(ROOT.parent / "retrieval_study/hiql_1m/compare.py")],
                   check=True)
