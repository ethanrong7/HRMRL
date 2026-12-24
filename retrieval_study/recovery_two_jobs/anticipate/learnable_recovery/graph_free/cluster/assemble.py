"""Build a self-contained launch directory from local, read-only archived case catalogs.

Inputs remain on their original cluster. No scheduler operation is performed.
"""
import argparse
import ast
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil

HERE = Path(__file__).resolve().parent
ARCHIVE = Path(os.environ.get("HRMRL_SOURCE", HERE.parents[6] / "RL-Project/HRMRL")).resolve()
RESEARCH = ARCHIVE / "retrieval_study/recovery_two_jobs"
ANTICIPATE = RESEARCH / "anticipate"
LEGACY = {
    "point/eval_point.py": "finish_sweep/point/eval_point.py",
    "point/point_recovery.py": "finish_sweep/point/point_recovery.py",
    "point/r6/region.py": "finish_sweep/point/r6/region.py",
    "point/plan.json": "finish_sweep/point/plan.json",
    "eval_case.py": "walk_sweep/eval_case.py",
    "gate.py": "walk_sweep/gate.py",
    "region.py": "walk_sweep/region.py",
    "forecast.py": "walk_sweep/forecast.py",
    "plan.json": "walk_sweep/plan.json",
    "timing.py": "navigation_beyond_ttgs/harness/timing.py",
    "cpu.sh": "walk_sweep/cpu.sh",
}
MEDIUM = "humanoidmaze-medium-navigate-v0"


def read(path):
    return json.loads(path.read_bytes())


def dump(path, value):
    with path.open("x") as f:
        json.dump(value, f, sort_keys=True, indent=2)
        f.write("\n")


def inventory():
    with (HERE.parent / "reference/maze_goals.csv").open() as src:
        rows = list(csv.DictReader(src))
    assert len(rows) == 1020 and sum(int(r["pairs"]) for r in rows) == 27150
    catalog = {}
    for stage in {r["stage"] for r in rows}:
        for c in read(RESEARCH / "work" / stage / "expected.json"):
            catalog[stage, c["weight_sha"]] = c
    cases, refs = {}, {}
    for r in rows:
        key, task = r["key"], r["goal"]
        c = catalog[r["stage"], r["checkpoint"]]
        assert r["archive"] == "0" and c["key"] == key and c["dataset"] == r["dataset"]
        assert c["algo"] == r["algorithm"] and c["backend"] == r["backend"]
        assert (c["step"], c["seed"]) == (int(r["step"]), int(r["seed"]))
        assert c.get("inference_sha", c["weight_sha"]) == r["inference_sha256"]
        assert c.get("raw_dataset_sha", r["dataset_sha256"]) == r["dataset_sha256"]
        assert Path(key).name == key and cases.setdefault(key, c) == c
        assert task not in refs.setdefault(key, {})
        refs[key][task] = r
    assert len(cases) == len({c["weight_sha"] for c in cases.values()}) == 204
    assert all(sorted(records) == list("12345") for records in refs.values())
    return cases, refs


def enroll(args):
    cases, refs = inventory()
    medium = next(c for c in cases.values() if c["algo"] == "saw" and c["dataset"] == MEDIUM)
    selected = {}
    for k, c in sorted(cases.items()):
        on_cccl = c["dataset"] == MEDIUM and c["algo"] == "crl"
        if on_cccl and args.medium_run:
            c = dict(c, source=str(args.medium_run), code=medium["code"], data=medium["data"],
                     original=medium["original"])
            on_cccl = False
        if on_cccl == (args.site == "cccl"):
            selected[k] = c
    assert len(selected) == (3 if args.site == "cccl" else 204 if args.medium_run else 201)
    chosen = {k:c for k,c in selected.items() if re.search(args.keys, k)}
    assert chosen, "No checkpoint on this site matches --keys"
    return chosen, {k:refs[k] for k in chosen}


def build(args):
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    os.umask(0o077)
    chosen, refs = enroll(args)
    out = args.output.resolve()
    assert not out.exists(), "Use an empty, previously nonexistent stage"
    payload = {name: ANTICIPATE / path for name, path in LEGACY.items()}
    payload.update({name: HERE/name for name in ("worker.py", "validate.py", "prepare.py", "pool.py", "run.sh")})
    payload["selector.py"] = args.selector
    for src in args.extra:
        assert src.name not in payload and src.is_file()
        payload[src.name] = src
    history = ANTICIPATE / "navigation_beyond_ttgs/matrix_cpu/uestc/setup/manifest.sha256"
    pins = {name.removeprefix("./"): sig for sig,name in
            (line.split(maxsplit=1) for line in history.read_text().splitlines())}
    for name, source in payload.items():
        if name.endswith(".py"):
            ast.parse(source.read_bytes(), filename=str(source))
        if name in LEGACY and name.endswith((".py", ".sh")):
            key = "harness/timing.py" if name == "timing.py" else name
            assert sha256(source.read_bytes()).hexdigest() == pins[key], source
    out.mkdir(parents=True)
    for name, source in payload.items():
        (out/name).parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source, out/name)
    for directory in ("cases", "refs", "logs", "cache", "results", "queue"):
        (out/directory).mkdir()
    for key, case in chosen.items():
        dump(out/"cases"/f"{key}.json", case)
        dump(out/"refs"/f"{key}.json", refs[key])
    # Put long walking jobs first. Independent subprocess per goal, one native batch
    # at a time. Each job group samples from the remaining shared work list.
    jobs = sorted(((k, t) for k in chosen for t in args.tasks),
                  key=lambda p:(-int(refs[p[0]][str(p[1])]["horizon"]), p[1], p[0]))
    config = dict(site=args.site, variants=args.variant, mode=args.mode, starts=args.starts,
                  eval_seed=args.eval_seed, jobs=jobs, reference_mode=args.starts is None and args.eval_seed is None)
    dump(out/"config.json", config)
    dump(out/"expected.json", list(chosen.values()))
    files = sorted(p for p in out.rglob("*") if p.is_file())
    manifest = out/"manifest.sha256"
    with manifest.open("x") as stream:
        for p in files:
            stream.write(f"{sha256(p.read_bytes()).hexdigest()}  {p.relative_to(out)}\n")
    print(f"{args.site}: {len(chosen)} checkpoints, {len(jobs)} tasks, {args.variant}, {args.mode}, "
          f"historical starts={config['reference_mode']}, SHA256 {sha256(manifest.read_bytes()).hexdigest()}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--site", required=True, choices=["uestc", "cccl"])
    p.add_argument("--medium-run", type=Path, help="Optional verified UESTC copy of the CCCL run")
    p.add_argument("--selector", type=Path, default=HERE.parent/"selector.py")
    p.add_argument("--extra", type=Path, action="append", default=[], help="Copy one selector dependency, repeatable")
    p.add_argument("--variant", nargs="+", default=["main"])
    p.add_argument("--keys", default=".", help="Keep keys matching this regular expression")
    p.add_argument("--starts", type=int, help="Development roster only, shortens starts per task")
    p.add_argument("--eval-seed", type=int, help="Development roster only, replaces the archived seed stream")
    p.add_argument("--tasks", nargs="+", type=int, choices=range(1,6), default=range(1,6))
    p.add_argument("--mode", choices=["first","repeat"], default="repeat")
    a = p.parse_args()
    if a.medium_run and (not a.medium_run.is_absolute() or a.site != "uestc"):
        p.error("--medium-run requires an absolute UESTC path")
    if len(a.variant) != len(set(a.variant)) or any(not re.fullmatch(r"[a-zA-Z0-9_]+", v)
           or v in ("vanilla","margin") for v in a.variant):
        p.error("Arm names must be distinct identifiers")
    if a.starts is not None and not 1 <= a.starts <= 20:
        p.error("Development starts must lie in [1,20]. Omit for the full 50/20 matrix.")
    if (a.eval_seed is not None and not 0 <= a.eval_seed < 2**32) or len(a.tasks) != len(set(a.tasks)):
        p.error("Use a uint32 reset root and unique tasks")
    build(a)


if __name__ == "__main__":
    main()
