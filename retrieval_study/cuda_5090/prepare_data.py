"""Download and verify the official public OGBench training archives."""

from argparse import ArgumentParser
from hashlib import file_digest
from pathlib import Path
import shutil
import tempfile
import urllib.request

URL = "https://rail.eecs.berkeley.edu/datasets/ogbench"
ARCHIVES = {
    "antmaze-giant-navigate-v0.npz": "387791c414cfba2d77eda64a47f3b6db7950bdf146ae901e4f08c2c2f9e0f3aa",
    "antmaze-large-navigate-v0.npz": "2dbe946ac107ca5ac524f82f7a72efa951ceab0be915201d6b32e612d823f2e7",
    "antmaze-large-stitch-v0.npz": "f688759187a2d193760eab70a66ec4f16aa5b20f953ebb63b1f1f4e8a5743cbf",
    "antmaze-medium-navigate-v0.npz": "d9e72e4380443cbbcdee4e02863a1d869b670d9b1686915345fc8bc78349662e",
    "antmaze-medium-stitch-v0.npz": "b3fa34eef8d24dc812d734abaf74db279a5f39cd63debf23961d62c314d71e99",
    "antmaze-teleport-navigate-v0.npz": "8cdd95889cec40871f7b663f3b34f6544c629844d07dc924badaada61738be9b",
    "antmaze-teleport-stitch-v0.npz": "3a828608b9ec9bbd10f500fbe2327fefd3f80fc7e660ecc30ba853ca2db3fabd",
    "cube-double-play-v0.npz": "a73d1a33d029cedb8bc170ef94791ec585fa2d9450096f4f2a02b8cfbcf608c9",
    "cube-single-play-v0.npz": "80f3b6fd27f4f9d9e9eb6f0d07d6951559012f45b1e15ea4046ef8ecd8d3684e",
    "humanoidmaze-giant-navigate-v0.npz": "45ddab6229de35547d723281ce02fd66203038bd4e8b83f647ccee8f1b1f1cc4",
    "humanoidmaze-large-navigate-v0.npz": "a27771bc533d66b451d2117d5954c6c0ec7e319d34afea2cc9c5066e3d07478b",
    "humanoidmaze-medium-navigate-v0.npz": "d5f7e9e73b612934ad223f1be27f17db562d584045af84d1bbd8a2f333cfd241",
    "humanoidmaze-medium-stitch-v0.npz": "1d935d1461a0823b0230274335ceba2b06abd915150e1a41f29a8d46b9df0165",
    "scene-play-v0.npz": "66625e0cd9f2fcf92f5988f4d1bedeb2aa8b1e748316e507e89f4a9afb87c341",
}


def check(path, expected):
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise RuntimeError(f"Unexpected SHA-256 for {path}: {actual}")


def get(name, expected, directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    if path.exists():
        check(path, expected)
        print(f"Verified {name}", flush=True)
        return
    print(f"Downloading {name}", flush=True)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with urllib.request.urlopen(f"{URL}/{name}", timeout=120) as response, pending.open("wb") as stream:
            shutil.copyfileobj(response, stream)
        check(pending, expected)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dataset", action="append", choices=[name.removesuffix(".npz") for name in ARCHIVES],
                        help="Repeat to select multiple datasets; omit to fetch all training archives.")
    args = parser.parse_args()
    names = [name + ".npz" for name in args.dataset] if args.dataset else ARCHIVES
    for name in names:
        get(name, ARCHIVES[name], args.data)


if __name__ == "__main__":
    main()
