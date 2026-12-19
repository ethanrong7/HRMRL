"""Best-effort telemetry for the GPU already checked by the Slurm worker."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid


@contextmanager
def monitor(out):
    job = os.environ.get("SLURM_JOB_ID", "")
    if not job.isdecimal():
        yield
        return

    out = Path(out).resolve()
    process = None
    try:
        logs = out.parents[2] / "logs"
        receipt = json.loads((logs / f"device-{job}.json").read_text())
        card = "GPU-" + str(uuid.UUID(receipt["uuid"].removeprefix("GPU-")))
        if receipt["uuid"] != card or receipt["slurm_job"] != job:
            raise ValueError("Device receipt does not match the current job")
        log = logs / f"gpu-{out.parent.name}-{out.name}-{job}.csv"
        with log.open("a", buffering=1) as stream:
            if stream.tell() == 0:
                stream.write("timestamp_utc,gpu_pct,memory_pct,memory_used_MiB,"
                             "memory_total_MiB,power_W\n")
            process = subprocess.Popen(
                ["stdbuf", "-oL", "nvidia-smi", "-i", card,
                 "--query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,"
                 "memory.total,power.draw", "--format=csv,noheader,nounits", "--loop=5"],
                stdout=stream, env=dict(os.environ, TZ="UTC"),
            )
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        print(f"GPU telemetry unavailable: {exc}", file=sys.stderr, flush=True)

    try:
        yield
    finally:
        if process is not None:
            try:
                if process.poll() is not None:
                    print(f"GPU telemetry exited early ({process.returncode})", file=sys.stderr)
                else:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired) as exc:
                print(f"GPU telemetry cleanup: {exc}", file=sys.stderr)
