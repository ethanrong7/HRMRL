"""Exercise the reporter on the separately collected smoke batch. No smoke results are saved."""
from copy import deepcopy
import csv
from pathlib import Path
import tempfile
import unittest

import analyze
import divergence
from receipts import ROOT, HERE, ARMS, check_row, get_reference, make, pin


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files = list((ROOT/'work/gf241224-ab5test-uestc/results').glob('*/task*.json'))
        if not files:
            raise unittest.SkipTest('Local smoke receipt is absent')
        cls.docs = [pin(p)[0] for p in files]

    def test_rows(self):
        for d in self.docs:
            with self.subTest(key=d['key']):
                self.report(d)

    def report(self, d):
        data = [check_row(row,d,i) for i,row in enumerate(d['rows'])]
        profile = dict(wall_s=d['elapsed_seconds'],peak_mib=d['graph_free']['process_peak_mib'],
                       **{'seconds_'+k:v for k,v in d['arm_elapsed_seconds'].items()})
        ref = get_reference()[d['key'],d['task']]
        panel = [make(ref,d['task'],d['eval_seed'],d['arms'],data,profile)]
        divergence.record(panel[0],d)
        with tempfile.TemporaryDirectory(dir=HERE) as folder:
            out = Path(folder)
            analyze.render(panel,{},[('smoke',1)],out)
            for file in ('MATRIX.md','RESULTS.md'):
                self.assertIn('Incomplete run', (out/file).read_text())
            with (out/'scores.csv').open() as f:
                rows = {r['arm']:r for r in csv.DictReader(f) if r['scope']=='all'}
            self.assertEqual(len(rows),len(ARMS))
            for arm,r in rows.items():
                self.assertEqual(int(r['successes']),d['summary'][arm]['success_count'])
                self.assertEqual(int(r['harms']),d['summary'][arm]['harms'])
            with (out/'contrasts.csv').open() as f:
                contrasts = {(r['arm'],r['comparator']):r for r in csv.DictReader(f) if r['scope']=='all'}
            for pair in analyze.PRIMARY+analyze.SECONDARY:
                r = contrasts[pair]
                self.assertAlmostEqual(float(r['delta_pp']),float(r['rescue_diff_pp'])-float(r['harm_diff_pp']))
                self.assertEqual(int(r['wins']),int(r['new_rescues'])+int(r['prevented_harms']))
                self.assertEqual(int(r['losses']),int(r['foregone_rescues'])+int(r['extra_harms']))

    def test_routing_and_pairing(self):
        self.doc = self.docs[0]
        row = deepcopy(self.doc['rows'][0])
        row['actor_seed'] += 1
        with self.assertRaises(AssertionError):
            check_row(row,self.doc,0)
        row = deepcopy(self.doc['rows'][0])
        row['arms']['ttgs']['prefix_actions_sha256'] = 'broken'
        with self.assertRaises(AssertionError):
            check_row(row,self.doc,0)
        row = deepcopy(self.doc['rows'][0])
        row['arms']['periodic']['recovery_steps'] += 1
        with self.assertRaises(AssertionError):
            check_row(row,self.doc,0)


if __name__=='__main__':
    unittest.main()
