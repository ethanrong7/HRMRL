"""Independent standard-library audit of all staged grid outputs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def logical_digest(x):
    return sha256(json.dumps(x, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()).hexdigest()


def arm_digest(rows, arm):
    sequence = tuple((int(row["arms"][arm]["success"]), int(row["arms"][arm]["steps"])) for row in rows)
    return sha256(repr(sequence).encode()).hexdigest()


def reference_check(doc, ref, config):
    assert __debug__, "Run without -O"
    for key in ("key", "dataset", "backend", "dataset_sha256"):
        assert doc[key] == ref[key], key
    assert doc["algo"] == ref["algorithm"]
    for key in ("step", "seed", "horizon"):
        assert doc[key] == int(ref[key]), key
    assert doc["task"] == int(ref["goal"])
    assert doc["checkpoint_sha256"] == ref["checkpoint"]
    assert doc.get("inference_sha256", doc["checkpoint_sha256"]) == ref["inference_sha256"]
    assert doc["platform"] == "cpu" and doc["temperature"] == 0 and doc["complete"]
    rows = doc["rows"]
    n = config["starts"] or int(ref["pairs"])
    root = int(ref["eval_seed"]) if config["eval_seed"] is None else config["eval_seed"]
    assert n == len(rows) == doc["n"] and doc["eval_seed"] == root
    assert doc["batch"] == min(n, int(ref["batch"]))
    arms = ["vanilla", "margin", *config["variants"]]
    assert doc["arms"] == arms
    assert logical_digest(rows) == doc["rows_sha256"]
    roster = "task episode reset_seed actor_seed initial_observation_sha256 goal_sha256".split()
    assert logical_digest([{k:r[k] for k in roster} for r in rows]) == doc["roster_sha256"]
    for i, r in enumerate(rows):
        assert (r["task"], r["episode"]) == (doc["task"], i)
        assert r["arms"].keys() == set(arms)
        for arm in arms:
            v, x = r["arms"]["vanilla"], r["arms"][arm]
            assert x["complete"] and x["prefix_verified"] and 0 < x["steps"] <= doc["horizon"]
            assert x["rescue"] == (x["success"] and not v["success"])
            assert x["harm"] == (v["success"] and not x["success"])
            events = x["events"]
            assert x["first_intervention"] == (events[0]["t"] if events else None)
            assert len(events) == x["event_count"]
            assert x["recovery_steps"] == sum(min(e["duration"], x["steps"]-e["t"]) for e in events)
            assert 0 <= x["goal_changed_steps"] <= x["recovery_steps"] <= x["steps"]
            if arm in config["variants"]:
                ref_arm = r["arms"]["margin"]
                for k in ("first_intervention", "prefix_observations_sha256", "prefix_actions_sha256"):
                    assert x[k] == ref_arm[k], (i, arm, k)
                if config["mode"] == "first":
                    assert len(events) <= 1
                for e in events:
                    d = e["diagnostics"]
                    assert e["duration"] == 50 and 0 <= d["support_count"] <= 16
                    if e["target_xy"] is not None:
                        assert d["support_row"] is not None and d["support_count"] > 0
                        assert e["target_xy"] == e["target"][:2]
    for arm in arms:
        x = [r["arms"][arm] for r in rows]
        totals = doc["summary"][arm]
        for name, field in (("success_count","success"), ("total_steps","steps"), ("events","event_count"),
                            ("rescues","rescue"), ("harms","harm"), ("recovery_steps","recovery_steps"),
                            ("goal_changed_steps","goal_changed_steps")):
            assert totals[name] == sum(item[field] for item in x), (name, arm)
    if config["reference_mode"]:
        assert doc["roster_sha256"] == ref["roster_sha256"], "roster mismatch"
        assert arm_digest(rows, "vanilla") == ref["baseline_sha256"], "vanilla episode mismatch"
        assert arm_digest(rows, "margin") == ref["new_sha256"], "New episode mismatch"
        ids = tuple((i, r["reset_seed"], r["actor_seed"], r["controller_seed"]) for i,r in enumerate(rows))
        assert sha256(repr(ids).encode()).hexdigest() == ref["roster"]
        stats = doc["summary"]["margin"]
        for name, field in (("success_count","new_wins"),("events","interventions"),("rescues","rescues"),
                            ("harms","harms"),("goal_changed_steps","redirected"),("total_steps","new_steps")):
            assert stats[name] == int(ref[field]), (name, stats[name], ref[field])


def audit(stage, results, partial=False):
    cfg = read(stage / "config.json")
    manifest = stage / "manifest.sha256"
    for entry in manifest.read_text().splitlines():
        pin, rel = entry.split("  ", 1)
        assert digest(stage/rel) == pin, rel
    package = digest(manifest)
    expected = {(key,task) for key,task in cfg["jobs"]}
    assert len(expected) == len(cfg["jobs"])
    totals = Counter()
    count = 0
    for path in sorted(results.glob("*/task*.json")):
        d = read(path)
        key, task = d["key"], d["task"]
        expected.remove((key,task))
        assert path == results/key/f"task{task}.json"
        assert d["graph_free"]["manifest_sha256"] == package
        assert d["graph_free"]["selector_sha256"] == digest(stage/"selector.py")
        assert d["case_sha256"] == digest(stage/"cases"/f"{key}.json")
        ref = read(stage/"refs"/f"{key}.json")[str(task)]
        reference_check(d, ref, cfg)
        count += 1
        totals["starts"] += d["n"]
        for arm in d["arms"]:
            totals[arm] += d["summary"][arm]["success_count"]
    print("verified",count,"shards,",len(expected),"missing, raw counts",dict(totals))
    if not partial and expected:
        raise RuntimeError(f"Missing results, e.g. {sorted(expected)[:3]}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",type=Path,default=Path(__file__).resolve().parent)
    parser.add_argument("--results",type=Path)
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    audit(args.stage, args.results or args.stage/"results", args.partial)
