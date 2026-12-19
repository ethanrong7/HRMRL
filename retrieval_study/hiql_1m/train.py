"""Matched HIQL training from the RLC M9 source, without online evaluation."""

import argparse
import contextlib
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import queue
import random
import re
import sys
import tempfile
import threading
import time
import uuid

# Set the smoke backend before any imports which could initialize JAX.
if __name__ == "__main__":
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if "--smoke" in sys.argv:
        os.environ["JAX_PLATFORMS"] = "cpu"

ROOT = Path(__file__).resolve().parent
RLC = ROOT / "RLC"
sys.path[:0] = [str(RLC), str(RLC / "impls")]

import flax
import jax
import jax.numpy as jnp
import numpy as np

from impls.agents.hiql import HIQLAgent, get_config
from impls.utils.datasets import Dataset, HGCDataset
from impls.utils.reproducibility import derive_seed, seed_everything

RLC_REVISION = "f30b64bf81e1738235eef4f213d3019820ee918a"
RECIPE_REVISION = "6b20cacd3d9cb2cf73ab30864f7d33d2179e3709"
SOURCE_CONFIGS = {"vanilla": "M9A-C001", "high": "M9B-C006", "low": "M9B-C010"}
DATASETS = {
    "antmaze-large-navigate-v0": (0.99, 25),
    "antmaze-giant-navigate-v0": (0.995, 25),
    "humanoidmaze-large-navigate-v0": (0.995, 100),
    "pointmaze-giant-navigate-v0": (0.995, 25),
}
FULL_STEPS = 1_000_000
CHECKPOINT_INTERVAL = 100_000
LOG_INTERVAL = 5_000
BATCH_SIZE = 1024
PREFETCH_BATCHES = 16
METRIC_CHECK_INTERVAL = 32
CHECKPOINT_PATTERN = re.compile(r"params_(\d+)\.pkl")


def make_config(dataset, arm):
    """Apply the published OGBench recipe and the exact selected M9 override."""
    discount, subgoal_steps = DATASETS[dataset]
    config = get_config()
    config.batch_size = BATCH_SIZE
    config.discount = discount
    config.subgoal_steps = subgoal_steps
    config.high_alpha = 3.0
    config.low_alpha = 3.0
    if arm not in SOURCE_CONFIGS:
        raise ValueError(f"Unknown arm {arm!r}")
    if arm != "vanilla":
        config.compute[f"{arm}_actor"] = {
            "enabled": True,
            "primitive": "mlp",
            "topology": "two_state",
            "credit": "one_step",
            "topology_kwargs": {
                "h_cycles": 2,
                "l_cycles": 1,
                "input_injection": "l_receives_x",
                "state_dim": 512,
                "state_init": "normal_buffer",
                "state_init_std": 1.0,
            },
        }
    return config


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def normalized_config(config):
    return json.loads(json_bytes(config.to_dict()))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_signature():
    """Fingerprint this driver, vendored source, and original recipe files."""
    files = [Path(__file__).resolve(),
             *sorted(p for p in RLC.rglob("*") if p.suffix in (".py", ".yaml", ".xml"))]
    digest = hashlib.sha256()
    for path in files:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(b"\0")
        digest.update(sha256(path).encode())
        digest.update(b"\n")
    return digest.hexdigest()


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_new(path, write):
    """Durably publish complete files while refusing to replace any destination."""
    path = Path(path)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp_name, path)
        fsync_dir(path.parent)
    finally:
        os.unlink(tmp_name)


def write_json_new(path, value):
    write_new(path, lambda stream: stream.write(json_bytes(value)))


@contextlib.contextmanager
def run_lock(out):
    """Exclude concurrent writers for a run, including after a process dies."""
    out.mkdir(parents=True, exist_ok=True)
    with open(out / ".train.lock", "a+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another trainer owns {out}") from exc
        yield


def array_count(tree):
    return sum(int(np.prod(leaf.shape)) for leaf in jax.tree_util.tree_leaves(tree))


def parameter_counts(agent):
    params = agent.network.params
    return {slot: array_count(params[f"modules_{slot}"])
            for slot in ("high_actor", "low_actor", "goal_rep", "value", "target_value")}


def make_metadata(args, config, path, example, agent):
    versions = {
        package: importlib.metadata.version(package)
        for package in ("jax", "jaxlib", "flax", "optax", "distrax", "numpy", "ml_collections")
    }
    return {
        "schema_version": 1,
        "dataset": args.dataset,
        "arm": args.arm,
        "seed": args.seed,
        "smoke": args.smoke,
        "steps": 2 if args.smoke else FULL_STEPS,
        "checkpoint_interval": 1 if args.smoke else CHECKPOINT_INTERVAL,
        "config": normalized_config(config),
        "source_config": SOURCE_CONFIGS[args.arm],
        "rlc_revision": RLC_REVISION,
        "recipe_revision": RECIPE_REVISION,
        "source_sha256": source_signature(),
        "dataset_sha256": sha256(path),
        "dataset_filename": path.name,
        "observation_shape": list(example["observations"].shape[1:]),
        "action_shape": list(example["actions"].shape[1:]),
        "parameter_counts": parameter_counts(agent),
        "buffer_elements": array_count(agent.network.model_state),
        "runtime": {
            "python": sys.version.split()[0],
            "versions": versions,
            "platform": jax.default_backend(),
            "device_kind": jax.devices()[0].device_kind,
            "xla_flags": os.environ.get("XLA_FLAGS", ""),
            "jax_enable_x64": bool(jax.config.jax_enable_x64),
        },
    }


def capture_rngs(dataset):
    return {
        "hgc_dataset": dataset.rng.bit_generator.state,
        "raw_dataset": dataset.dataset.rng.bit_generator.state,
        "numpy_global": np.random.get_state(),
        "python_global": random.getstate(),
    }


def restore_rngs(dataset, states):
    dataset.rng.bit_generator.state = states["hgc_dataset"]
    dataset.dataset.rng.bit_generator.state = states["raw_dataset"]
    np.random.set_state(states["numpy_global"])
    random.setstate(states["python_global"])


def hash_sidecar(path):
    return path.with_name(path.name + ".sha256")


def verify_checkpoint_hash(path, recover=False):
    digest = sha256(path)
    sidecar = hash_sidecar(path)
    expected = f"{digest}  {path.name}\n"
    if sidecar.is_file():
        if sidecar.read_text() != expected:
            raise ValueError(f"Checkpoint hash mismatch: {path}")
    elif recover:
        write_new(sidecar, lambda stream: stream.write(expected.encode()))
    else:
        raise FileNotFoundError(f"Checkpoint hash sidecar not present: {sidecar}")
    return digest


def checkpoint_file(out, step):
    return out / "checkpoints" / f"params_{step}.pkl"


def save_checkpoint(out, step, metadata, agent, dataset):
    path = checkpoint_file(out, step)
    if int(agent.network.step) != step + 1:
        raise ValueError("Underlying RLC training step is inconsistent with update count")
    payload = {
        "agent": jax.device_get(flax.serialization.to_state_dict(agent)),
        "checkpoint_metadata": dict(metadata, step=step),
        "rngs": capture_rngs(dataset),
    }
    write_new(path, lambda stream: pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL))
    return path, verify_checkpoint_hash(path, recover=True)


def checkpoint_step(path):
    match = CHECKPOINT_PATTERN.fullmatch(path.name)
    if match is None:
        raise ValueError(f"Unexpected checkpoint filename {path}")
    return int(match[1])


def read_checkpoint(path, metadata, recover=False):
    """Read only a checkpoint whose run identity and optimizer count match."""
    path = Path(path)
    step = checkpoint_step(path)
    if not (0 < step <= metadata["steps"] and step % metadata["checkpoint_interval"] == 0):
        raise ValueError(f"Checkpoint step {step} outside the run schedule")
    if hash_sidecar(path).exists() or not recover:
        verify_checkpoint_hash(path)
    with path.open("rb") as stream:
        payload = pickle.load(stream)
    if payload["checkpoint_metadata"] != dict(metadata, step=step):
        raise ValueError(f"Checkpoint identity mismatch: {path}")
    if int(payload["agent"]["network"]["step"]) != step + 1:
        raise ValueError(f"Checkpoint optimizer step mismatch: {path}")
    if recover and not hash_sidecar(path).exists():
        # A process can die after the checkpoint has been published but before
        # writing its checksum. Validate the payload before recovering the hash.
        verify_checkpoint_hash(path, recover=True)
    return payload


def restore_agent_state(template, payload):
    restored = flax.serialization.from_state_dict(template, payload["agent"])
    return jax.device_put(restored)


def load_agent(checkpoint_path):
    """Restore a full HIQL checkpoint independently of the training dataset."""
    path = Path(checkpoint_path)
    metadata = json.loads((path.parent.parent / "run.json").read_text())
    config = make_config(metadata["dataset"], metadata["arm"])
    if (metadata["schema_version"] != 1 or metadata["config"] != normalized_config(config)
            or metadata["rlc_revision"] != RLC_REVISION
            or metadata["source_sha256"] != source_signature()):
        raise ValueError("Checkpoint configuration/source does not match this trainer")
    payload = read_checkpoint(path, metadata)
    observations = np.ones((1, *metadata["observation_shape"]), dtype=np.float32)
    actions = np.ones((1, *metadata["action_shape"]), dtype=np.float32)
    template = HIQLAgent.create(metadata["seed"], observations, actions, config)
    return restore_agent_state(template, payload)


def load_training_dataset(path, config, seed):
    from ogbench.utils import load_dataset

    # For the four state-based Navigate datasets, this is exactly the compact
    # training-data path used by make_env_and_datasets, minus unused env/val data.
    data = load_dataset(str(path), compact_dataset=True)
    raw = Dataset.create(seed=derive_seed(seed, 1), **data)
    if raw["observations"].ndim != 2 or raw["actions"].ndim != 2:
        raise ValueError(f"Expected state observations and continuous actions: {path}")
    if not np.isfinite(raw["observations"]).all() or not np.isfinite(raw["actions"]).all():
        raise ValueError(f"Dataset contains non-finite observations or actions: {path}")
    return HGCDataset(raw, config, rng=derive_seed(seed, 11))


def append_event(out, event):
    with (out / "train.jsonl").open("ab") as stream:
        line = json.dumps(event, sort_keys=True, allow_nan=False) + "\n"
        stream.write(line.encode())
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps(event, sort_keys=True), flush=True)


def finite_metrics(update_info, step):
    # One device-to-host transfer for all scalar metrics. RLC checks these
    # every update and we retain that behavior.
    metrics = {key: float(value) for key, value in jax.device_get(update_info).items()}
    if not all(np.isfinite(value) for value in metrics.values()):
        raise FloatingPointError(f"Non-finite update at step {step}: {metrics}")
    return metrics


class PrefetchedBatches:
    """Sample, in order, at most one checkpoint interval on a producer thread."""

    def __init__(self, dataset, count, depth):
        self.dataset = dataset
        self.count = count
        self.depth = depth
        self.queue = queue.Queue(maxsize=depth)
        self.stop = threading.Event()
        self.done = threading.Event()
        self.thread = None
        self.error = None
        self.produced = 0
        self.consumed = 0
        self.empty_reads = 0
        self.consumer_wait = 0.0
        self.sample_seconds = 0.0
        self.device_put_seconds = 0.0
        self.producer_wait = 0.0

    def __enter__(self):
        if self.depth and self.count:
            self.thread = threading.Thread(target=self._produce, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()

    def _sample(self):
        start = time.monotonic()
        batch = self.dataset.sample(BATCH_SIZE)
        self.sample_seconds += time.monotonic() - start
        self.produced += 1
        return batch

    def _produce(self):
        try:
            for _ in range(self.count):
                if self.stop.is_set():
                    break
                batch = self._sample()
                start = time.monotonic()
                batch = jax.device_put(batch)
                self.device_put_seconds += time.monotonic() - start
                start = time.monotonic()
                while not self.stop.is_set():
                    try:
                        self.queue.put(batch, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                self.producer_wait += time.monotonic() - start
        except BaseException as exc:
            self.error = exc
        finally:
            self.done.set()

    def __iter__(self):
        return self

    def __next__(self):
        if self.consumed == self.count:
            raise StopIteration
        start = time.monotonic()
        if not self.depth:
            batch = self._sample()
        else:
            try:
                batch = self.queue.get_nowait()
            except queue.Empty:
                self.empty_reads += 1
                while True:
                    try:
                        batch = self.queue.get(timeout=0.1)
                        break
                    except queue.Empty:
                        if self.done.is_set():
                            if self.error is not None:
                                raise RuntimeError("Batch producer failed") from self.error
                            raise RuntimeError("Batch producer stopped prematurely")
        self.consumer_wait += time.monotonic() - start
        self.consumed += 1
        return batch

    def counters(self):
        return {
            "produced_batches": self.produced,
            "consumed_batches": self.consumed,
            "empty_reads": self.empty_reads,
            "consumer_wait_seconds": self.consumer_wait,
            "sample_seconds": self.sample_seconds,
            "device_put_seconds": self.device_put_seconds,
            "producer_wait_seconds": self.producer_wait,
        }


@jax.jit
def pack_metrics(update_info):
    # Keep HIQLAgent.update itself unchanged. Gather its scalar outputs into
    # one small transfer, without introducing any arithmetic on their values.
    return jnp.stack([update_info[key] for key in sorted(update_info)])


def stage_metrics(pending, step, update_info):
    values = pack_metrics(update_info)
    values.copy_to_host_async()
    pending.append((step, tuple(sorted(update_info)), values))


def flush_metrics(pending):
    """Check every staged update in order, with a bounded dispatch window."""
    rows = jax.device_get([entry[2] for entry in pending])
    checked = []
    for (step, keys, _), values in zip(pending, rows):
        metrics = {key: float(value) for key, value in zip(keys, values)}
        if not np.isfinite(values).all():
            raise FloatingPointError(f"Non-finite update at step {step}: {metrics}")
        checked.append((step, metrics))
    pending.clear()
    return checked


def assert_same_arrays(left, right):
    lhs, ldef = jax.tree_util.tree_flatten(left)
    rhs, rdef = jax.tree_util.tree_flatten(right)
    if ldef != rdef:
        raise AssertionError("Resume changed PyTree structure")
    for a, b in zip(lhs, rhs):
        np.testing.assert_array_equal(a, b)


def resume_probe(agent, dataset, out, metadata):
    """Compare uninterrupted and restored second updates, including optimizer."""
    first_checkpoint = checkpoint_file(out, 1)
    # Reference branch continues the current state without a restore.
    expected_batch = dataset.sample(BATCH_SIZE)
    expected_agent, expected_info = agent.update(expected_batch)
    expected_rngs = capture_rngs(dataset)
    # The tested branch starts instead from the serialized first update.
    payload = read_checkpoint(first_checkpoint, metadata)
    agent = restore_agent_state(agent, payload)
    restore_rngs(dataset, payload["rngs"])
    batch = dataset.sample(BATCH_SIZE)
    assert_same_arrays(expected_batch, batch)
    agent, update_info = agent.update(batch)
    assert_same_arrays(flax.serialization.to_state_dict(expected_agent),
                       flax.serialization.to_state_dict(agent))
    assert_same_arrays(expected_info, update_info)
    if pickle.dumps(expected_rngs) != pickle.dumps(capture_rngs(dataset)):
        raise AssertionError("Resume changed RNG state")
    return agent, update_info


def latest_checkpoint(out, metadata):
    existing = sorted((out / "checkpoints").glob("params_*.pkl"), key=checkpoint_step)
    steps = [checkpoint_step(path) for path in existing]
    if steps and steps != list(range(metadata["checkpoint_interval"], steps[-1] + 1,
                                      metadata["checkpoint_interval"])):
        raise ValueError(f"Missing or unexpected checkpoint in {out}: {steps}")
    return existing[-1] if existing else None


def run(args):
    if jax.default_backend() != ("cpu" if args.smoke else "gpu"):
        raise RuntimeError(f"Unexpected JAX backend: {jax.default_backend()}")
    out = Path(args.out).resolve()
    path = Path(args.data).resolve() / f"{args.dataset}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Required local dataset missing: {path}")

    with run_lock(out):
        run_file = out / "run.json"
        def unrelated_file(path):
            # A terminated process might leave its own temporary metadata file
            # behind before the atomic link. That is safe to retry under lock.
            return path.name != ".train.lock" and not (
                path.name.startswith(".run.json.") and path.name.endswith(".tmp")
            )

        if not run_file.exists() and any(unrelated_file(p) for p in out.iterdir()):
            raise FileExistsError(f"Refusing to initialize a non-empty run without run.json: {out}")
        config = make_config(args.dataset, args.arm)
        seed_everything(args.seed)
        input_stat = path.stat()
        dataset = load_training_dataset(path, config, args.seed)
        example = dataset.sample(1)
        agent = HIQLAgent.create(args.seed, example["observations"], example["actions"], config)
        metadata = make_metadata(args, config, path, example, agent)
        after_stat = path.stat()
        if (input_stat.st_ino, input_stat.st_size, input_stat.st_mtime_ns) != (
            after_stat.st_ino, after_stat.st_size, after_stat.st_mtime_ns
        ):
            raise RuntimeError(f"Dataset changed during loading and fingerprinting: {path}")
        if run_file.exists():
            if json.loads(run_file.read_text()) != metadata:
                raise ValueError(f"Existing run metadata differs from requested run: {run_file}")
        else:
            write_json_new(run_file, metadata)
        checkpoint_dir = out / "checkpoints"
        checkpoint_dir.mkdir(exist_ok=True)
        fsync_dir(out)
        last = latest_checkpoint(out, metadata)
        resumed_step = 0
        if last is not None:
            payload = read_checkpoint(last, metadata, recover=True)
            agent = restore_agent_state(agent, payload)
            restore_rngs(dataset, payload["rngs"])
            resumed_step = checkpoint_step(last)

        completion = out / "completion.json"
        if resumed_step == metadata["steps"]:
            record = {"step": resumed_step, "checkpoint": str(last.relative_to(out)),
                      "sha256": verify_checkpoint_hash(last), "status": "completed"}
            if completion.exists():
                if json.loads(completion.read_text()) != record:
                    raise ValueError(f"Completion metadata mismatch: {completion}")
            else:
                write_json_new(completion, record)
            print(f"Already finished at {resumed_step}: {out}", flush=True)
            return
        if completion.exists():
            raise RuntimeError(f"Completion record exists for an unfinished run: {out}")

        attempt = uuid.uuid4().hex
        append_event(out, {"event": "start", "attempt": attempt,
                           "resume_from": resumed_step, "time": time.time(),
                           "prefetch_batches": args.prefetch_batches,
                           "metric_check_interval": args.metric_check_interval})
        start_time = previous_time = time.monotonic()
        previous_step = resumed_step

        interval = metadata["checkpoint_interval"]
        for first in range(resumed_step + 1, metadata["steps"] + 1, interval):
            last_step = min(first + interval - 1, metadata["steps"])
            # The smoke resume probe samples its own batch, then rewinds and
            # resamples. Its one-update interval must remain serial.
            count = 0 if args.resume_test and first == 2 else last_step - first + 1
            batches = PrefetchedBatches(dataset, count, args.prefetch_batches)
            previous_counters = batches.counters()
            pending = []
            with batches:
                for step in range(first, last_step + 1):
                    if args.resume_test and step == 2:
                        agent, update_info = resume_probe(agent, dataset, out, metadata)
                        append_event(out, {"event": "resume_test", "attempt": attempt, "step": step,
                                           "status": "passed"})
                    else:
                        agent, update_info = agent.update(next(batches))
                    should_log = step == resumed_step + 1 or step % LOG_INTERVAL == 0 or step == metadata["steps"]
                    if args.metric_check_interval == 1:
                        metrics = finite_metrics(update_info, step)
                    else:
                        stage_metrics(pending, step, update_info)
                        if len(pending) >= args.metric_check_interval or should_log or step == last_step:
                            metrics = flush_metrics(pending)[-1][1]
                    if should_log:
                        now = time.monotonic()
                        elapsed = max(now - previous_time, 1e-9)
                        counters = batches.counters()
                        prefetch = {key: value - previous_counters[key] for key, value in counters.items()}
                        prefetch.update({
                            "queued_batches": batches.queue.qsize(),
                            "consumer_wait_fraction": prefetch["consumer_wait_seconds"] / elapsed,
                            "starved_read_fraction": prefetch["empty_reads"] / max(prefetch["consumed_batches"], 1),
                        })
                        append_event(out, {"event": "train", "attempt": attempt, "step": step,
                                           "resume_from": resumed_step, "seconds": now - start_time,
                                           "updates_per_second": (step - previous_step) / elapsed,
                                           "metrics": metrics, "prefetch": prefetch})
                        previous_time, previous_step = now, step
                        previous_counters = counters

            # The producer has joined after sampling exactly this interval;
            # the metric window is drained before publishing its checkpoint.
            path, digest = save_checkpoint(out, step, metadata, agent, dataset)
            append_event(out, {"event": "checkpoint", "attempt": attempt,
                               "step": step, "path": str(path.relative_to(out)), "sha256": digest})

        write_json_new(completion, {"step": step, "checkpoint": str(path.relative_to(out)),
                                    "sha256": digest, "status": "completed"})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--arm", choices=SOURCE_CONFIGS, required=True)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--data", required=True, help="Local directory containing OGBench .npz files")
    parser.add_argument("--out", required=True, help="One run directory (fresh or matching resume)")
    parser.add_argument("--smoke", action="store_true", help="Two CPU updates with the formal architecture and batch")
    parser.add_argument("--resume-test", action="store_true", help="Check exact state and sampler restoration after the first smoke update")
    parser.add_argument("--prefetch-batches", type=int, default=PREFETCH_BATCHES,
                        help="Device-side batch prefetch depth (0 for synchronous sampling)")
    parser.add_argument("--metric-check-interval", type=int, default=METRIC_CHECK_INTERVAL,
                        help="Maximum number of updates between host metric checks (1 for synchronous checks)")
    args = parser.parse_args(argv)
    if args.resume_test and not args.smoke:
        parser.error("--resume-test requires --smoke")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be a uint32")
    if args.prefetch_batches < 0 or args.metric_check_interval < 1:
        parser.error("--prefetch-batches must be >= 0 and --metric-check-interval must be >= 1")
    from gpu_monitor import monitor

    with (contextlib.nullcontext() if args.smoke else monitor(Path(args.out).resolve())):
        run(args)


if __name__ == "__main__":
    main()
