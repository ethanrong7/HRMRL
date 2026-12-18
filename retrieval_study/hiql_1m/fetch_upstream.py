"""Restore pinned RLC source files and optionally download OGBench training archives."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import time
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = json.loads((HERE / "provenance.json").read_text())
from verify import ARCHIVES as DATA
BASE = f"https://raw.githubusercontent.com/AIogry/RLC/{MANIFEST['commit']}"
DATA_BASE = "https://rail.eecs.berkeley.edu/datasets/ogbench"


def git_hash(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def fetch(name, checkout):
    src = name.startswith("ogbench/")
    path = ROOT / "HRP" / name if src else HERE / "RLC" / name
    expected = MANIFEST['public_blob_sha1'].get(name, MANIFEST['blob_sha1'][name])
    if path.exists() or src:
        content = path.read_bytes()
    elif checkout:
        content = (checkout / name).read_bytes()
    else:
        for n in range(3):
            try:
                with urllib.request.urlopen(f"{BASE}/{name}", timeout=45) as f:
                    content = f.read()
                break
            except OSError:
                if n == 2:
                    raise
                time.sleep(2 ** n)
    if git_hash(content) != expected:
        raise ValueError(f"Source mismatch at {name}, refusing to overwrite")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(content)


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archive(name, folder):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / (name + ".npz")
    if not path.exists():
        print(f"Downloading {name}", flush=True)
        with tempfile.TemporaryDirectory(dir=folder) as work:
            candidate = Path(work) / path.name
            with urllib.request.urlopen(f"{DATA_BASE}/{path.name}", timeout=180) as f:
                with candidate.open("wb") as dst:
                    shutil.copyfileobj(f, dst)
            if checksum(candidate) != DATA[name]:
                raise ValueError(f"Invalid archive {name}")
            candidate.rename(path)
    elif checksum(path) != DATA[name]:
        raise ValueError(f"Existing {path} differs from the pinned dataset")
    print(f"Verified {name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkout", type=Path, help="Offline source directory at the pinned RLC revision")
    p.add_argument("--data-dir", type=Path, default=HERE / "data")
    p.add_argument("--dataset", choices=[*DATA, "all"], help="Optional verified training data download")
    args = p.parse_args()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda name: fetch(name, args.checkout), MANIFEST['blob_sha1']))
    print("Verified all pinned RLC and OGBench sources.")
    if args.dataset:
        for name in (DATA if args.dataset == "all" else [args.dataset]):
            archive(name, args.data_dir)
