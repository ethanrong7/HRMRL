"""Refuse a job with extra GPU visibility or an already active allocation."""
import ctypes
import json
import os
import subprocess
import time
import uuid


def idle_device(query, card, pause=time.sleep):
    """Let the previous allocation's last utilization sample age out."""
    for attempt in range(6):
        info = query("--query-gpu=name,driver_version,memory.used,utilization.gpu")
        name, driver, memory, load = (v.strip() for v in info.split(","))
        pids = query("--query-compute-apps=pid")
        if not pids and int(memory) <= 256 and int(load) == 0:
            return name, driver
        if attempt < 5:
            pause(2)
    raise SystemExit(f"GPU {card} is already active. Refusing to start.")


def main():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible:
        raise SystemExit("Set CUDA_VISIBLE_DEVICES to one idle device")
    cuda = ctypes.CDLL("libcuda.so.1")
    count = ctypes.c_int()
    device = ctypes.c_int()
    raw = (ctypes.c_ubyte * 16)()
    if cuda.cuInit(0) or cuda.cuDeviceGetCount(ctypes.byref(count)) or count.value != 1:
        raise SystemExit("CUDA must expose exactly one GPU")
    if cuda.cuDeviceGet(ctypes.byref(device), 0) or cuda.cuDeviceGetUuid(ctypes.byref(raw), device):
        raise SystemExit("Failed to identify the allocated GPU")
    card = "GPU-" + str(uuid.UUID(bytes=bytes(raw)))
    def query(option):
        return subprocess.check_output(
            ["nvidia-smi", "-i", card, option, "--format=csv,noheader,nounits"], text=True
        ).strip()
    name, driver = idle_device(query, card)
    record = dict(gpu=name, driver=driver)
    job = os.environ.get("SLURM_JOB_ID", "")
    if job.isdecimal():
        record.update(slurm_job=job, uuid=card)
    print(json.dumps(record))


if __name__ == "__main__":
    main()
