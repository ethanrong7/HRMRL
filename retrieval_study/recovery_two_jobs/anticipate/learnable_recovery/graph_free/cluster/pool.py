"""Each allocation steals one unfinished case/task per worker, under a shared stage lock."""
from concurrent.futures import ThreadPoolExecutor
from fcntl import flock, LOCK_EX, LOCK_NB
import json
import os
from pathlib import Path
from queue import Empty, Queue
import socket
import subprocess
import sys
import time

STAGE = Path(__file__).resolve().parent


def affinity():
    cpus = sorted(os.sched_getaffinity(0))
    preferred = {}
    for cpu in cpus:
        path = Path("/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list" % cpu)
        preferred.setdefault(path.read_text().strip() if path.is_file() else cpu, cpu)
    return list(preferred.values()) + [i for i in cpus if i not in preferred.values()]


def execute(index, slots):
    assert __debug__ and index > 0 and slots > 0
    assert os.environ["JAX_PLATFORMS"] == "cpu" and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    cfg = json.loads((STAGE/"config.json").read_bytes())
    cpus = affinity()
    assert len(cpus) >= slots
    available = [cpus[((index-1)*slots + i) % len(cpus)] for i in range(slots)]
    queue = Queue()
    for job in cfg["jobs"]:
        queue.put(job)
    host = socket.gethostname().split(".")[0]
    job_id = os.environ.get("SLURM_JOB_ID") or os.environ.get("LSB_JOBID") or str(os.getpid())
    batch = "%s-%s-%s" % (host, job_id, index)
    retry = int(os.environ.get("GF_RETRY", "0"))
    print(time.strftime("%FT%T"), batch, available, "of", len(cpus), "CPU slots", flush=True)

    def worker(cpu):
        temp = STAGE/"cache"/("%s-cpu%d" % (batch, cpu))
        temp.mkdir(exist_ok=True)
        env = dict(os.environ, TMPDIR=str(temp), JAX_COMPILATION_CACHE_DIR=str(temp/"jax"),
                   XDG_CACHE_HOME=str(temp/"xdg"))
        cmd = ["taskset", "-c", str(cpu), "/usr/bin/env", "LD_LIBRARY_PATH="+os.environ["PYTHON_LD"],
               str(STAGE/"venv/bin/python"), "-Bu", str(STAGE/"worker.py")]
        errors = done = streak = 0
        while streak < 2:
            try:
                key, task = queue.get_nowait()
            except Empty:
                break
            label = "%s.task%d" % (key, task)
            result = STAGE/"results"/key/("task%d.json" % task)
            failed = STAGE/"queue"/("%s.%d.failed" % (label,retry))
            if result.exists() or failed.exists():
                continue
            with (STAGE/"queue"/(label+".lock")).open("a") as claim:
                try:
                    flock(claim, LOCK_EX | LOCK_NB)
                except BlockingIOError:
                    continue
                if result.exists() or failed.exists():
                    continue
                run = "%s.%d.%s.%d" % (label, retry, batch, int(time.time()*1000))
                log = STAGE/"logs"/(run+".log")
                start = time.monotonic()
                print(time.strftime("%FT%T"), "start", cpu, run, flush=True)
                with log.open("xb") as f:
                    rc = subprocess.call(cmd+[key,str(task)], env=env, stdout=f, stderr=subprocess.STDOUT,
                                         pass_fds=(claim.fileno(),))
                rc = rc or int(not result.is_file())
                print(time.strftime("%FT%T"), "finish", cpu, run, rc, round(time.monotonic()-start,1), flush=True)
                if rc:
                    failed.write_text("%d %s\n" % (rc, log.name))
                    errors += 1
                    streak += 1
                else:
                    done += 1
                    streak = 0
        return done, errors

    with ThreadPoolExecutor(max_workers=slots) as group:
        counts = list(group.map(worker, available))
    done, errors = map(sum, zip(*counts))
    print(time.strftime("%FT%T"), batch, "finished", done, "errors", errors, flush=True)
    return int(errors > 0)


if __name__ == "__main__":
    sys.exit(execute(int(sys.argv[1]), int(sys.argv[2])))
