"""Audit the post-hoc episode-start timing mixture with the Python standard library.

Run `python3 timing_mixture.py` from this directory. The optional --results
argument points to a directory containing by_goal.csv and scores.csv.
The script reads aggregate records and writes a Markdown report to stdout.
"""

import argparse
import csv
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple


DEFAULT = Path(__file__).resolve().parents[2] / "recovery_two_jobs/anticipate/learnable_recovery/graph_free/ablation5/analysis/results"
NATIVE, STALL = "vanilla", "cap_stall"
CONTROLS = ("periodic", "random_time")
ARMS = (NATIVE, STALL, *CONTROLS)
PANELS = ("all", "algorithm/crl", "algorithm/hiql", "algorithm/saw",
          "family/antmaze", "family/humanoidmaze", "family/pointmaze",
          "outside_point", "type/navigate", "type/stitch")


class Record(NamedTuple):
    pct: Fraction
    steps: Fraction
    starts: int
    wins: int
    batches: int


def check(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["arm"] in ARMS:
                yield row


def average(group):
    """Give each child equal weight, retaining pooled counts only for checks."""
    result = {}
    for arm in ARMS:
        records = [item[arm] for item in group]
        result[arm] = Record(sum(r.pct for r in records) / len(records),
                             sum(r.steps for r in records) / len(records),
                             sum(r.starts for r in records),
                             sum(r.wins for r in records),
                             sum(r.batches for r in records))
    return result


def collapse(records):
    groups = defaultdict(list)
    for key, item in records.items():
        groups[key[:-1]].append(item)
    return {key: average(group) for key, group in groups.items()}


def read_batches(path):
    batches = defaultdict(dict)
    for row in rows(path):
        key = tuple(row[k] for k in ("dataset", "algorithm", "seed", "step", "goal"))
        arm = row["arm"]
        n, wins = int(row["n"]), int(row["successes"])
        check(arm not in batches[key], f"Duplicate {arm} at {key}")
        check(0 <= wins <= n and n == int(row["pairs"]) > 0, f"Bad counts at {key}")
        check(key[3] in ("800000", "900000", "1000000") and key[4] in ("1", "2", "3", "4", "5"),
              f"Unexpected checkpoint or goal at {key}")
        # Recover integer sums from decimal means rounded by the original report.
        total = Fraction(row["mean_authority"]) * n
        check(total >= 0 and abs(total - round(total)) <= Fraction(n, 10**8),
              f"Inconsistent authority at {key}")
        check(arm != NATIVE or total == 0, f"Nonzero vanilla assistance at {key}")
        batches[key][arm] = Record(Fraction(100 * wins, n), Fraction(round(total), n),
                                    n, wins, 1)
    for key, item in batches.items():
        check(set(item) == set(ARMS) and len({r.starts for r in item.values()}) == 1,
              f"Unmatched arms at {key}")
    return batches


def audit(directory):
    batches = read_batches(directory / "by_goal.csv")
    checkpoints = collapse(batches)
    seeds = collapse(checkpoints)
    cells = collapse(seeds)
    check(tuple(map(len, (batches, checkpoints, seeds, cells))) == (1020, 204, 68, 45),
          "Unexpected matrix coverage")
    groups = defaultdict(list)
    for (dataset, algo), item in cells.items():
        family, _, task, _ = dataset.split("-")
        for label in ("all", f"algorithm/{algo}", f"family/{family}", f"type/{task}",
                      f"family_algorithm/{family}/{algo}", f"{dataset}/{algo}"):
            groups[label].append(item)
        if family != "pointmaze":
            groups["outside_point"].append(item)
    panels = {key: average(group) for key, group in groups.items()}
    check(panels["all"][NATIVE].starts == 27150, "Unexpected start count")
    # Validate all cells and panels used here against the summary of the same runs.
    pending = {(key, arm) for key in panels for arm in ARMS}
    for row in rows(directory / "scores.csv"):
        key, arm = row["scope"], row["arm"]
        if key.startswith("step/"):
            continue
        check((key, arm) in pending, f"Unexpected or duplicate score for {key} {arm}")
        pending.remove((key, arm))
        rec = panels[key][arm]
        counts = tuple(int(row[k]) for k in ("cells", "shards", "pairs", "successes"))
        check(counts == (len(groups[key]), rec.batches, rec.starts, rec.wins),
              f"Count mismatch for {key} {arm}")
        check(rec.pct == Fraction(row["exact_pct"])
              and abs(rec.pct - Fraction(row["macro_pct"])) <= Fraction(1, 10**8)
              and abs(rec.steps - Fraction(row["macro_mean_authority"])) <= Fraction(1, 10**8),
              f"Macro mismatch for {key} {arm}")
    check(not pending, f"Missing scores for {sorted(pending)}")
    return batches, cells, panels


def report(directory):
    batches, cells, panels = audit(directory)
    overall = panels["all"]
    print("# Capped stall versus an episode-start lottery\n")
    print("Verified 27,150 starts per arm in 1,020 checkpoint-goal batches. "
          "Macro estimates weight goals, checkpoints, training seeds and then "
          "dataset-algorithm cells equally at each level. Assisted steps count "
          "executed authority per start, including starts with zero assistance.\n")
    print("Draw the control with probability p before observing the start. Otherwise "
          "use vanilla for the entire episode. For each control, p is overall stall "
          "steps divided by overall control steps. In every panel the expected "
          "success percentage is vanilla + p * (control - vanilla). "
          "The delta is capped stall minus the mixture in percentage points.\n")
    for arm in CONTROLS:
        check(0 < overall[arm].steps and overall[STALL].steps <= overall[arm].steps,
              f"No overall exposure match available for {arm}")
        p = overall[STALL].steps / overall[arm].steps
        print(f"## {arm}\n")
        print(f"Global p = {float(overall[STALL].steps):.6f} / "
              f"{float(overall[arm].steps):.6f} = {float(p):.9f}.\n")
        print("| Panel | Vanilla % | Stall % | Full control % | Mixture % | Delta pp "
              "| Stall steps | Mixture steps |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for label in PANELS:
            item = panels[label]
            v, s, c = item[NATIVE], item[STALL], item[arm]
            mix = v.pct + p * (c.pct - v.pct)
            values = (v.pct, s.pct, c.pct, mix, s.pct - mix, s.steps, p * c.steps)
            print(f"| {label} | " + " | ".join(f"{float(x):.3f}" for x in values) + " |")
        leads = sum(r[STALL].pct > r[NATIVE].pct + p * (r[arm].pct - r[NATIVE].pct)
                    for r in cells.values())
        print(f"\nStall leads this global mixture in {leads}/{len(cells)} cells.\n")
        for unit, records in (("cells", cells), ("checkpoint-goal batches", batches)):
            above = sum(r[STALL].steps > r[arm].steps for r in records.values())
            zero = sum(r[STALL].steps == r[arm].steps == 0 for r in records.values())
            print(f"A separate local match would require p > 1 in "
                  f"{above}/{len(records)} {unit}. "
                  f"Both exposures are zero in {zero}/{len(records)} {unit}.\n")
    print("## Sensitivity to separate panel calibration\n")
    print("Each row below uses a new probability for its own panel. "
          "These overlapping panels describe distinct lotteries.\n")
    print("| Panel | Periodic p | Delta pp | Random-time p | Delta pp |")
    print("|---|---:|---:|---:|---:|")
    for label in PANELS[1:]:
        item = panels[label]
        v, s = item[NATIVE], item[STALL]
        fields = [label]
        for arm in CONTROLS:
            c = item[arm]
            if not c.steps or s.steps > c.steps:
                fields.extend(("unavailable", "unavailable"))
                continue
            p = s.steps / c.steps
            delta = s.pct - (v.pct + p * (c.pct - v.pct))
            fields.extend((f"{float(p):.6f}", f"{float(delta):.3f}"))
        print("| " + " | ".join(fields) + " |")
    print()
    print("## Interpretation limits\n")
    print("This exploratory comparison calibrates p post hoc on the same evaluation "
          "starts. The global lottery matches only overall expected assisted steps. "
          "Early termination "
          "affects exposure, and the mixture can change which episodes receive help "
          "and the dose distribution. These analytic expectations test withholding "
          "whole episodes of assistance. They leave open shorter or less frequent "
          "interventions within episodes and cannot isolate a causal effect of timing. "
          "Aggregate tables do not establish paired uncertainty or independent replication.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT)
    report(parser.parse_args().results)
