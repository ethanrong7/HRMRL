"""Read-only cluster asset checks, then link the runtime into this stage."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def checksum(path):
    m = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            m.update(block)
    return m.hexdigest()


def roots(stage, site):
    if site == "cccl":
        exp = stage.parent / "recovery-hm-crl-cont-dec24-s3"
        return exp/"venv", exp/"cccl_hm_crl_eval/recovery-select-dec23-sweep", exp/"data"
    exp = stage.parent/"navmatrix-241224a"
    return exp/"venv", stage.parent/"recovery-select-dec23-sweep", exp/"raw"


def prepare(stage, check_data=False):
    if not __debug__:
        raise RuntimeError("Do not use -O")
    os.umask(0o077)
    for entry in (stage/"manifest.sha256").read_text().splitlines():
        pin, rel = entry.split("  ", 1)
        assert checksum(stage/rel) == pin, rel
    cfg = read(stage/"config.json")
    items = read(stage/"expected.json")
    venv, parent, raw = roots(stage, cfg["site"])
    has_compact = any("inference_sha" in case for case in items)
    required = [venv/"bin/python", parent/"eval_import.py", parent/"retry.py"]
    if has_compact:
        required.append(parent/"compact.py")
    missing = set()
    checked = {}

    def check(path, pin):
        if check_data and path.is_file():
            if path not in checked:
                checked[path] = checksum(path)
            assert checked[path] == pin, path

    for case in items:
        key = case["key"]
        assert case == read(stage/"cases"/(key+".json"))
        src, code, data = map(Path, (case["source"], case["code"], case["data"]))
        required.extend([src/"run.json", code/"eval_pair.py", code/"recovery.py", data])
        ref = read(stage/"refs"/(key+".json"))["1"]
        check(data, case.get("index_sha", ref["dataset_sha256"]))
        if "index_sha" in case:
            original = raw/(case["dataset"]+".npz")
            required.append(original)
            check(original, ref["dataset_sha256"])
        ckpt = src/"checkpoints"/("params_%d.pkl" % case["step"])
        for field in ("weight_sha","inference_sha"):
            if field not in case:
                continue
            asset = ckpt if field == "weight_sha" else ckpt.with_suffix(".compact.pkl.gz")
            sidecar = Path(str(asset)+".sha256")
            required.append(sidecar)
            if sidecar.is_file():
                assert sidecar.read_text().split()[0] == case[field], sidecar
            if field == "inference_sha" or "inference_sha" not in case:
                required.append(asset)
                check(asset, case[field])
    missing.update(str(p) for p in set(required) if not p.is_file())
    if missing:
        raise FileNotFoundError("Missing %d assets:\n%s" % (len(missing), "\n".join(sorted(missing))))
    link = stage/"venv"
    if not link.is_symlink():
        link.symlink_to(venv.resolve(), target_is_directory=True)
    assert link.resolve() == venv.resolve() and os.access(str(link/"bin/python"), os.X_OK)
    for folder in ("logs","results","cache","queue"):
        (stage/folder).mkdir(exist_ok=True)
    print("checked", cfg["site"], len(items), "checkpoints,", len(cfg["jobs"]), "shards,",
          len(set(required)), "files,", len(checked), "asset hashes,", "runtime", link.resolve())


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--hash", action="store_true", help="Also read large files; workers always verify hashes")
    prepare(BASE, p.parse_args().hash)
