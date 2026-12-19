"""CPU-only checks against the original, serial smoke runs before switching code."""
import json
import os
from pathlib import Path
import pickle
import sys
import time

import flax
import jax
import numpy as np

import train


def checkpoint(root, step):
    return train.read_checkpoint(train.checkpoint_file(root, step),
                                 json.loads((root / "run.json").read_text()))


def check(stage, data_dir, index):
    old_job, new_job = "serial", "prefetch"
    assert jax.default_backend() == "cpu"
    schedule = "seed4/sweep.tsv" if os.environ.get("HIQL_SEED") == "4" else "sweep.tsv"
    dataset, arm, seed = (Path(__file__).parent / schedule).read_text().splitlines()[index].split()
    old = stage / "smoke" / old_job / dataset / arm
    new = stage / "smoke" / new_job / dataset / arm
    for step in (1, 2):
        reference = checkpoint(old, step)
        actual = checkpoint(new, step)
        assert reference["checkpoint_metadata"]["config"] == actual["checkpoint_metadata"]["config"]
        train.assert_same_arrays(reference["agent"], actual["agent"])
        assert pickle.dumps(reference["rngs"]) == pickle.dumps(actual["rngs"])
        del reference, actual
    result = dict(dataset=dataset, arm=arm, old_job=old_job, new_job=new_job,
                  exact_serial_checkpoints=[1, 2])
    # Check the longer asynchronous path on one representative of each map,
    # covering all three architectures. Exercise a full metric window and a tail.
    if index in (0, 4, 8, 9):
        train.seed_everything(int(seed))
        data = train.load_training_dataset(data_dir / (dataset + ".npz"),
                                           train.make_config(dataset, arm), int(seed))
        state = checkpoint(new, 2)["rngs"]
        initial_agent = train.load_agent(train.checkpoint_file(new, 2))
        train.restore_rngs(data, state)
        ref = initial_agent
        metrics = []
        batches = []
        for step in range(1, 38):
            batch = data.sample(train.BATCH_SIZE)
            batches.append(batch)
            ref, info = ref.update(batch)
            metrics.append((step, train.finite_metrics(info, step)))
        expected = pickle.dumps(train.capture_rngs(data))
        train.restore_rngs(data, state)
        agent = initial_agent
        checked, pending = [], []
        with train.PrefetchedBatches(data, 37, 16) as feeder:
            for step, batch in enumerate(feeder, 1):
                train.assert_same_arrays(jax.device_put(batches[step - 1]), batch)
                agent, info = agent.update(batch)
                train.stage_metrics(pending, step, info)
                if len(pending) == 32 or step == 37:
                    checked.extend(train.flush_metrics(pending))
        assert checked == metrics and not pending
        assert expected == pickle.dumps(train.capture_rngs(data))
        train.assert_same_arrays(flax.serialization.to_state_dict(ref),
                                 flax.serialization.to_state_dict(agent))
        result["additional_exact_updates"] = 37
        # Reject numerical faults inside a window, including a good final row.
        for step in range(1, 6):
            train.stage_metrics(pending, step, {"probe": jax.numpy.array(np.nan if step == 3 else 1.)})
        try:
            train.flush_metrics(pending)
        except FloatingPointError as exc:
            assert "step 3" in str(exc)
        else:
            raise AssertionError("Missing non-finite metric")
        result["nonfinite_test"] = "passed"
        # Estimate CPU supply capacity independently. No GPU is used here.
        started = time.monotonic()
        with train.PrefetchedBatches(data, 512, 16) as feeder:
            for batch in feeder:
                jax.block_until_ready(batch)
        result["cpu_batches_per_second"] = 512 / (time.monotonic() - started)
    train.write_json_new(new / "pipeline.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), int(sys.argv[3]))
