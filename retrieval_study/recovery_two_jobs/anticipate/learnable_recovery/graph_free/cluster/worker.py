"""One independent native execution per checkpoint/task with archived controller comparisons."""
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np

from validate import digest, read, reference_check

STAGE = Path(__file__).resolve().parent


def module(name, source):
    spec = spec_from_file_location(name, source)
    out = module_from_spec(spec)
    sys.modules[name] = out
    spec.loader.exec_module(out)
    return out


class Checked:
    """Verify the selected endpoint against the pre-existing, graph-free menu."""

    def __init__(self, selector, support):
        self.selector = selector
        self.support = support
        self.proposal_seconds = 0.
        self.calls = 0
        if hasattr(selector, "bind_support"):
            selector.bind_support(support)

    def propose(self, state, native_goal, *, episode, variant, t, history):
        ids, gaps = self.support.candidates(state[:2])
        rows = self.support.rows[ids]
        assert len(ids) <= 16
        started = perf_counter()
        xy, diagnostics = self.selector.propose(state, native_goal, episode=episode,
                                                 variant=variant, t=t, history=history)
        self.proposal_seconds += perf_counter() - started
        self.calls += 1
        selected = None
        if xy is not None:
            xy = np.asarray(xy)
            assert xy.shape == (2,) and np.isfinite(xy).all()
            matches = np.flatnonzero((self.support.end_local[ids] == xy.astype(np.float32)).all(axis=1))
            if not len(matches):
                raise ValueError(f"Candidate endpoint outside the native menu at {t}, {variant}")
            selected = int(rows[matches[0]])
            # Preserve the XY precision used by the native actor's goal tensor.
            xy = xy.astype(native_goal.dtype)
        return xy, dict(diagnostics, support_count=len(ids), support_row=selected)


class Adapter:
    def __init__(self, timing, checked, seeds, variant, mode):
        roster = [dict(controller_seed=int(s)) for s in seeds]
        self.policy = timing.ScheduledPolicy(checked.support, checked, roster, variant, mode, 2)
        self.events = [[] for _ in roster]

    def goals(self, t, obs, native, active):
        commands, exposed, selected = self.policy.commands(t, obs, native, active)
        for i in np.flatnonzero(exposed):
            event = self.policy.histories[i][-1]
            if t == event["t"]:
                self.events[i].append(dict(event, target=commands[i].tolist(), duration=50,
                                           selected=bool(selected[i])))
            self.events[i][-1]["exposed_steps"] = int(event["exposed_steps"])
        return commands


def run(key, task):
    if not sys.dont_write_bytecode or not __debug__ or os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("JAX_PLATFORMS") != "cpu":
        raise RuntimeError("Expected -B, CPU platform and no visible devices. Run without -O.")
    config = read(STAGE/"config.json")
    assert [key,task] in config["jobs"]
    manifest = digest(STAGE/"manifest.sha256")
    case_path = STAGE/"cases"/f"{key}.json"
    case = read(case_path)
    ref = read(STAGE/"refs"/f"{key}.json")[str(task)]
    assert case["key"] == key and case["weight_sha"] == ref["checkpoint"]
    point = case["dataset"].startswith("pointmaze-")
    parent = Path(os.environ["IMPORT_ROOT"]).resolve()
    # Use the immutable importer. The independent case loader checks its path.
    sys.path.insert(0, str(parent))
    import eval_import
    assert Path(eval_import.__file__).resolve() == parent/"eval_import.py"
    legacy = module("gf_original", STAGE / ("point/eval_point.py" if point else "eval_case.py"))
    legacy.PARENT = parent
    sys.path.insert(0, str(parent))
    timing = module("gf_schedule", STAGE/"timing.py")
    selector = module("gf_selector", STAGE/"selector.py")
    old_plan, old_run = legacy.read_plan, legacy.run_batch
    arms = ["vanilla", "margin", *config["variants"]]
    loaded = {}

    def plan(*args):
        seed, n, batch, before = old_plan(*args)
        assert before == arms[:2]
        assert (seed,n,batch) == tuple(int(ref[k]) for k in ("eval_seed","pairs","batch"))
        if config["eval_seed"] is not None:
            seed = config["eval_seed"]
        n = config["starts"] or n
        return seed, n, min(batch,n), arms

    def run_batch(ev, envs, dataset, actor, task_id, episodes, names, new_factory):
        if not loaded:
            import recovery
            started = perf_counter()
            raw = Path(case["data"])
            if "index_sha" in case:
                raw = Path(os.environ["RAW_ROOT"])/f"{dataset}.npz"
            if digest(raw) != ref["dataset_sha256"]:
                raise ValueError(f"Training archive differs from reference at {raw}")
            support = timing.LocalSupport(recovery, dataset, raw)
            support_seconds = perf_counter() - started
            started = perf_counter()
            checked = Checked(selector.factory(dataset, raw, actor), support)
            if hasattr(checked.selector, "prepare"):
                for name in config["variants"]:
                    checked.selector.prepare(name)
            fit_seconds = perf_counter() - started
            loaded.update(checked=checked)
            write = ev.write_json

            def verified_publish(path, doc):
                reference_check(doc, ref, config)
                doc["graph_free"] = dict(
                    manifest_sha256=manifest, selector_sha256=digest(STAGE/"selector.py"),
                    timing_sha256=digest(STAGE/"timing.py"), worker_sha256=digest(STAGE/"worker.py"),
                    raw_dataset_sha256=ref["dataset_sha256"], reference_file_sha256=ref["file_sha256"],
                    mode=config["mode"], variants=config["variants"], historical_match=config["reference_mode"],
                    support_seconds=support_seconds, fit_seconds=fit_seconds,
                    proposal_seconds=checked.proposal_seconds, calls=checked.calls,
                    process_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                )
                assert digest(STAGE/"manifest.sha256") == manifest
                write(path, doc)

            ev.write_json = verified_publish

        def factory(name, seeds):
            if name == "margin":
                return new_factory(name, seeds)
            assert name in config["variants"]
            return Adapter(timing, loaded["checked"], seeds, name, config["mode"])

        return old_run(ev, envs, dataset, actor, task_id, episodes, names, factory)

    legacy.read_plan = plan
    legacy.run_batch = run_batch
    result = legacy.main(case_path, task)
    assert result["graph_free"]["manifest_sha256"] == manifest
    reference_check(result, ref, config)
    print(key, task, {k:result["summary"][k]["success_count"] for k in arms},
          round(result["elapsed_seconds"], 2), flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
