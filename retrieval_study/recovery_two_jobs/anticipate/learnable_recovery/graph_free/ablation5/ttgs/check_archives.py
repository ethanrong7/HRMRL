"""Read-only unit check from matching local training splits. No actors or rollouts."""
import csv
from hashlib import file_digest
from pathlib import Path
import sys

from ttgs5 import Planner, TAU

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from offline import check

with (ROOT / 'reference' / 'maze_goals.csv').open() as f:
    pins = {row['dataset']: row['dataset_sha256'] for row in csv.DictReader(f)}
files = {ds:check.SRC/(prefix+ds+'.npz') for ds,(prefix,_) in check.FILES.items()}
for directory in ('../HRP/impls/exp/runs/cpu_repair/ogbench', '../retrieval_study/data',
                  '../retrieval_study/discovery/loop/59_bridges/data'):
    for path in (check.SRC / directory).glob('*.npz'):
        if path.stem in pins:
            files.setdefault(path.stem, path)
writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['dataset','step_length','penalty_distance','subgoal_distance',
                 'sampled_nodes_sha256','training_sha256'])
for ds, path in sorted(files.items()):
    with path.open("rb") as f:
        assert file_digest(f, "sha256").hexdigest() == pins[ds]
    p = Planner(ds, path, None, None)
    for i in [0, 250, 3999]:
        route, _ = p.route(p.nodes[i], p.nodes[3000])
        assert len(route)
    writer.writerow([ds,p.unit,p.unit*TAU,p.metadata['radius'],p.metadata['node_sha256'],pins[ds]])
    del p
