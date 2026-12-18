"""Install only the pinned MuJoCo manipulation meshes and texture."""

from argparse import ArgumentParser
import hashlib
import json
from urllib.error import HTTPError, URLError
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
UPSTREAMS = (
    'https://raw.githubusercontent.com/AIogry/RLC/f30b64bf81e1738235eef4f213d3019820ee918a/',
    'https://raw.githubusercontent.com/AIogry/HRP/2f9a239566f274844074290882322e70c1048e06/',
)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def download(path, digest):
    for upstream in UPSTREAMS:
        try:
            with urlopen(upstream + quote(path), timeout=60) as response:
                data = response.read()
        except (HTTPError, URLError, TimeoutError):
            continue
        if sha256(data) == digest:
            return data
    raise ValueError(f'Unable to obtain matching asset {path}; use --source with a matching checkout.')


def fetch(source=None):
    checksums = json.loads((ROOT / 'asset-checksums.json').read_text())
    for path, digest in checksums.items():
        target = ROOT / path
        if target.is_file() and sha256(target.read_bytes()) == digest:
            continue
        if source is None:
            data = download(path, digest)
        else:
            data = (source / path).read_bytes()
        if sha256(data) != digest:
            raise ValueError(f'Asset checksum mismatch: {path}')
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + '.download')
        temporary.write_bytes(data)
        temporary.replace(target)
    print(f'Verified {len(checksums)} simulator assets.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='Alternative checkout containing the pinned ogbench tree')
    fetch(parser.parse_args().source)
