"""Compare current-state conditioning and discount on fixed donor menus."""
import argparse
import copy
import csv
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import offline_data as data


ARMS = ("origin_discount", "origin_static", "goal_discount", "goal_static")


def score(model, ds, rows, data_dirs):
    xy, terminals = data.read(data_dirs, ds)
    train, ends = data.split(ds, xy, terminals, rows)
    models = [model(train, ends, name) for name in ("symmetric", "static")]
    for fitted in models[:]:
        # Constructing Model(..., "endpoint") instead would fit a directed operator.
        goal = copy.copy(fitted)
        goal.variant = "endpoint"
        models.append(goal)

    choices = []
    for r in rows:
        if not int(r["n"]):
            continue
        i = int(r["start"])
        ids = np.fromstring(r["candidates"], sep=" ", dtype=np.int64)
        args = xy[i], xy[i + 150], xy[ids + 50]
        picks = np.array([m.score(*args).argmax() for m in models])
        if picks[:2].tolist() != [int(r["symmetric"]), int(r["static"])]:
            raise ValueError(f"Archived choice mismatch for {ds} row {i}")
        g, b = data.outcomes(ds, xy, r, ids)
        choices.append([picks, (g < b)[picks], (b < g)[picks],
                        (g == 0)[picks], ((g < b) & (g > 0))[picks]])
    picks, hits, back, immediate, later = np.transpose(choices, (1, 0, 2))
    z = hits[:, 0] - hits[:, 2] - hits[:, 1] + hits[:, 3]
    counts = {"menus": len(choices)}
    for label, values in (("hit", hits), ("return", back), ("immediate", immediate), ("later", later)):
        counts.update({f"{label}_{arm}": int(n) for arm, n in zip(ARMS, values.sum(axis=0))})
    counts.update(changed_discount=int((picks[:, 0] != picks[:, 2]).sum()),
                  changed_static=int((picks[:, 1] != picks[:, 3]).sum()),
                  same_all=int((np.ptp(picks, axis=1) == 0).sum()),
                  interaction_nonzero=int(np.count_nonzero(z)), interaction_hits=int(z.sum()))
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, nargs="+", required=True,
                        help="Directory or directories containing the five training NPZ files")
    parser.add_argument("--graph-free", type=Path, default=Path(__file__).resolve().parents[2] / "recovery_two_jobs/anticipate/learnable_recovery/graph_free",
                        help="Directory with selector.py and offline/menus.csv")
    args = parser.parse_args()
    root = args.graph_free.resolve()
    data.verify(root / "selector.py", data.SELECTOR_SHA)
    sys.path.insert(0, str(root))
    import selector
    if Path(selector.__file__).resolve() != root / "selector.py":
        raise ImportError("Unexpected selector module")
    results = {ds: score(selector.Model, ds, rows, args.data_dir)
               for ds, rows in data.menus(root).items()}
    keys = list(next(iter(results.values())))
    results["overall"] = {k: sum(v[k] for v in results.values()) for k in keys}
    writer = csv.DictWriter(sys.stdout, ["dataset", *keys, "interaction_pp"], lineterminator="\n")
    writer.writeheader()
    for ds, counts in results.items():
        pp = 100 * counts["interaction_hits"] / counts["menus"]
        writer.writerow(dict(dataset=ds, **counts, interaction_pp=round(pp, 6)))


if __name__ == "__main__":
    main()
