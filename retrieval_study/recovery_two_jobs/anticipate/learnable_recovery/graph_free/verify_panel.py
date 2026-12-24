"""Audit public paired outcomes without training data, actors, private logs or a GPU."""
from collections import defaultdict
import csv
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "ablation5/analysis/results"


def read(name):
    with (RESULTS / (name + ".csv")).open(newline="", encoding="utf8") as f:
        yield from csv.DictReader(f)


def check(condition, context):
    if not condition:
        raise ValueError(context)


def close(a, b, label):
    np.testing.assert_allclose(a, np.asarray(b, dtype=float), rtol=0, atol=1e-7, err_msg=label)


def verify():
    meta = json.loads((RESULTS / "summary.json").read_text())
    arms = meta["arms"]
    check(meta["full_matrix"] and len(arms) == 11 and arms[0] == "vanilla", "incomplete matrix")
    profile = {}
    fits = defaultdict(set)
    levels = defaultdict(set)
    batches = defaultdict(list)
    seeds = {}
    for p in read("profile"):
        key = (p["key"], int(p["goal"]))
        check(key not in profile, "duplicate profile")
        profile[key] = p
        cell = (p["dataset"], p["algorithm"])
        fits[cell].add(p["seed"])
        levels[cell, p["seed"]].add(int(p["step"]))
    check(len(profile) == 1020 and len(fits) == 45 and len(levels) == 68, "panel size")
    check(all(s == {800000, 900000, 1000000} for s in levels.values()), "checkpoints")
    check({p["key"] for p in read("inputs")} == {k for k, _ in profile}, "input manifest")
    for r in read("episodes"):
        k = (r["key"], int(r["goal"]))
        index = int(r["episode"])
        check(index == len(batches[k]), f"duplicate or missing episode {k}")
        stream_id = (int(profile[k]["root"]), k[1], index)
        ids = tuple(int(r[key]) for key in ("reset_seed", "actor_seed", "controller_seed"))
        check(seeds.setdefault(stream_id, ids) == ids, "inconsistent reset stream")
        check(all(r[a] in {"0", "1"} for a in arms), "invalid episode outcome")
        batches[k].append([int(r[a]) for a in arms])
    check(batches.keys() == profile.keys(), "incomplete episodes")
    grouped = defaultdict(dict)
    for r in read("by_goal"):
        k = (r["key"], int(r["goal"]))
        check(r["arm"] not in grouped[k], "duplicate goal")
        grouped[k][r["arm"]] = r
    check(batches.keys() == grouped.keys(), "goal coverage")
    totals = [Fraction() for _ in arms]
    streams = defaultdict(list)
    cells = defaultdict(list)
    raw = []
    for k in sorted(profile):
        p = profile[k]
        cell = (p["dataset"], p["algorithm"])
        matrix = np.array(batches[k])
        n = len(matrix)
        check(n == int(p["n"]) and set(grouped[k]) == set(arms), "arm coverage")
        weight = Fraction(1, len(fits) * len(fits[cell]) * 3 * 5)
        for j, arm in enumerate(arms):
            r = grouped[k][arm]
            wins = matrix[:, j]
            observed = (n, wins.sum(), (wins > matrix[:, 0]).sum(), (wins < matrix[:, 0]).sum())
            check(observed == tuple(int(r[m]) for m in ("pairs", "successes", "rescues", "harms")), (k, arm))
            totals[j] += weight * int(wins.sum()) / n
        streams[int(p["root"]), k[1]].append((matrix, weight))
        cells[cell].append(matrix.mean(axis=0))
        raw.append(matrix)
    panel = np.concatenate(raw)
    check(len(panel) == 27150, "paired starts")
    for i, name in enumerate(arms):
        check(totals[i] * 100 == Fraction(meta["exact_pct"][name]), name)
    verified_cells = set()
    for row in read("matrix"):
        parts = row["scope"].split("/")
        if tuple(parts) in cells:
            verified_cells.add(tuple(parts))
            close(np.mean(cells[tuple(parts)], axis=0) * 100, [row[a] for a in arms], row["scope"])

    check(verified_cells == cells.keys(), "missing matrix cells")

    # Draw reset multiplicities together wherever the same stream and goal were reused.
    # A longer stream retains the common prefix and resamples its tail separately.
    draws = meta["bootstrap_draws"]
    sim = np.zeros((draws, len(arms)))
    for (root, goal), group in sorted(streams.items()):
        ends = sorted({len(x) for x, _ in group})
        block = np.zeros((ends[-1], len(arms)))
        for matrix, weight in group:
            block[:len(matrix)] += matrix * float(weight / len(matrix))
        start = 0
        for end in ends:
            n = end - start
            rng = np.random.default_rng([meta["bootstrap_seed"], root, goal, start, n])
            sim += rng.multinomial(n, np.full(n, 1/n), draws) @ block[start:end]
            start = end
    sim *= 100
    for r in read("scores"):
        if r["scope"] == "all":
            i = arms.index(r["arm"])
            close(np.percentile(sim[:, i], [2.5, 97.5]), [r["lo95_pct"], r["hi95_pct"]], r["arm"])
            close(float(totals[i] * 100), r["macro_pct"], r["arm"])
            print(f"{arms[i]:14s} {float(totals[i] * 100):6.2f}%")
    pairs = 0
    for r in read("contrasts"):
        if r["scope"] != "all":
            continue
        i, j = arms.index(r["arm"]), arms.index(r["comparator"])
        label = f"{arms[i]} vs {arms[j]}"
        d = panel[:, i] - panel[:, j]
        check(((d > 0).sum(), (d < 0).sum()) == (int(r["wins"]), int(r["losses"])), label)
        check(Fraction(r["exact_delta_pp"]) == (totals[i] - totals[j]) * 100, label)
        close(np.percentile(sim[:, i] - sim[:, j], [2.5, 97.5]), [r["lo95_pp"], r["hi95_pp"]], label)
        pairs += 1
    print(f"Verified {len(panel):,} starts × {len(arms)} arms, {len(cells)} cells and {pairs} paired contrasts.")


if __name__ == "__main__":
    verify()
