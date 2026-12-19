"""Recreate the six-fit worker in a fresh directory from the frozen file list."""
import argparse
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
REPO = STUDY.parents[1]


def payload():
    files = {'code.sha256': (HERE / 'code.sha256').read_bytes()}
    for line in files['code.sha256'].decode().splitlines():
        expected, name = line.split('  ', 1)
        if Path(name).is_absolute() or '..' in Path(name).parts or name in files:
            raise ValueError(f'Invalid bundle entry {name}')
        if name == 'sweep.tsv':
            data = b''.join((HERE.parent / name).read_bytes().splitlines(True)[2:])
        else:
            root = (REPO if name.startswith('HRP/') else
                    HERE if name == 'reference.json' else
                    HERE.parent if name == 'report.py' else STUDY)
            data = (root / name).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError(f'Content differs from the GPU run for {name}')
        files[name] = data
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='New, empty worker path')
    work = parser.parse_args().destination
    files = payload()
    work.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, data in files.items():
        path = work / 'code' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    for name in ('driver.py', 'score.py', 'score.sh', 'run.sh', 'fetch.sh',
                 'data.sha256', 'requirements.txt'):
        (work / name).write_bytes((HERE / name).read_bytes())
    (work / 'data').mkdir()
    print(f'Prepared {work} with {len(files) - 1} verified source and reference files.')


if __name__ == '__main__':
    main()
