"""Calculate p28 statistics for a caller-supplied CSV of paired case outcomes."""

import argparse
import csv
import json
from pathlib import Path

from .p28_statistics import OUTCOMES, analyze


def read_cases(path):
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            yield dict(dataset=row['dataset'], task=int(row['task']), slot=int(row['slot']),
                       offered=int(row['offered']), t=int(row['t']) if row['t'] else None,
                       error=float(row['error']), **{key: int(row[key]) for key in OUTCOMES})


def gate(panel):
    enough = panel['blind_same'] + panel['blind_opposite'] >= 5
    repeatable = (panel['blind_cov'] is not None and panel['blind_cov'] > 0
                  and panel['blind_adj_cov'] is not None and panel['blind_adj_cov'] > 0
                  and panel['blind_p'] is not None and panel['blind_p'] <= .01)
    advantage = all(panel[f'{name}_gap_pp'] >= 6 and panel[f'{name}_lo_pp'] > 0
                    for name in ('vanilla', 'blind', 'sham'))
    both_halves = all(panel[f'vanilla_{half}_wins'] > panel[f'vanilla_{half}_losses'] for half in ('a', 'b'))
    return enough and repeatable and advantage and both_halves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', type=Path, help='paired case CSV in the README schema')
    panels = analyze(read_cases(parser.parse_args().cases))
    if not panels:
        raise ValueError('Expected at least one complete dataset panel')
    for panel in panels:
        panel['passed'] = gate(panel)
    walking = any(p['passed'] and p['dataset'].startswith(('antmaze-', 'humanoidmaze-')) for p in panels)
    play = any(p['passed'] and p['dataset'].endswith('-play-v0') for p in panels)
    print(json.dumps({'panels': panels, 'both_domains_passed': walking and play}, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
