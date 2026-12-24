"""Build one browser-readable, offline view from the verified summary, without raw paths."""
from pathlib import Path
import csv, json

HERE=Path(__file__).resolve().parent
src=HERE/'analysis/results'
def read(file):
    with (src/(file+'.csv')).open() as s:
        return list(csv.DictReader(s))

def pack(r, fields):
    return {f: None if not r[f] else round(float(r[f]),5) for f in fields.split()}

def build():
    assert json.loads((src/'summary.json').read_text())['full_matrix']
    scopes={r['scope']:dict(scores={},deltas={}) for r in read('matrix')}
    assert len([s for s in scopes if '-v0/' in s])==45
    for r in read('scores'):
        if r['scope'] in scopes:
            scopes[r['scope']]['scores'][r['arm']]=pack(r, 'macro_pct pairs native_successes rescues harms touched_success rescued_suffix_ge50 mean_authority retained_pct macro_rescues_pp macro_harms_pp macro_long_rescues_pp macro_mean_authority')
    for r in read('contrasts'):
        if r['scope'] in scopes:
            scopes[r['scope']]['deltas'][r['arm']+'-'+r['comparator']]=pack(r,'delta_pp lo95_pp hi95_pp wins losses rescue_diff_pp harm_diff_pp macro_authority_diff')
    doc=(HERE/'explore.html.in').read_text()
    assert doc.count('__RESULTS__')==1
    (HERE/'matrix.html').write_text(doc.replace('__RESULTS__',json.dumps(scopes,separators=(',',':'),allow_nan=False)))

if __name__=='__main__':
    build()
