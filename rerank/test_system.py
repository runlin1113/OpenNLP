"""Local unit and acceptance tests for the release and independent replay."""
import csv
import json
import unittest
import numpy as np
from .inputs import DOMAINS, OUT, ROOT, RESULTS, source
from .features import features, support, reuse, z
from baseline.score import parse_run


class FeatureTests(unittest.TestCase):
    def test_constant_and_empty(self):
        np.testing.assert_array_equal(z([3]*100),0)
        values = features('', ['']*100, [1]*100,[0]*100)
        self.assertTrue(np.isfinite(list(values.values())).all())

    def test_asymmetric_overlap(self):
        a = reuse(['one two three four'.split(),'one two three four five six'.split(),['one']])
        np.testing.assert_allclose(a['contained'],[1,1/3,0])
        np.testing.assert_allclose(a['contains'],[1/3,1,0])

    def test_remove_query_and_self(self):
        docs = [{'word':1,'a':1},{'word':1,'b':1},{'c':1}]
        self.assertEqual(support(docs,{'word'},np.zeros(3))['nearest'].max(),0)
        self.assertGreater(support(docs,set(),np.zeros(3))['nearest'].max(),0)


@unittest.skipUnless((OUT/'official/metrics_dev.json').exists(), 'requires original experiment and replay archives')
class AcceptanceTests(unittest.TestCase):
    def test_replay(self):
        n = 0
        for d in DOMAINS:
            path = f'runs/Main/{d}/run_1a_dev.trec'
            self.assertEqual((OUT/path).read_bytes(),(RESULTS/'20261223_inference'/path).read_bytes())
            runs = parse_run(OUT/path)
            old = parse_run(source('dev',d))
            self.assertEqual(old.keys(),runs.keys())
            for q,row in runs.items():
                self.assertEqual(len(row),100)
                self.assertEqual(set(row),set(old[q]))
                n += 1
        self.assertEqual(n,519)
        for p in (ROOT/'rerank/release').glob('*.txt'):
            self.assertEqual(p.read_bytes(),(OUT/'models'/p.name).read_bytes())
        for name in ['dev.npz','dev.raw.npy']:
            a,b = [np.load(base/name) for base in (OUT,RESULTS/'20261223_inference')]
            if name.endswith('.npz'):
                with a,b:
                    for key in a.files:
                        np.testing.assert_array_equal(a[key],b[key])
            else:
                np.testing.assert_array_equal(a,b)

    def test_score_and_fixed_controls(self):
        stats = json.loads((OUT/'official/metrics_dev.json').read_text())
        for d in DOMAINS:
            info = stats['per_domain'][d]
            self.assertEqual(info['run_coverage'],1)
            self.assertFalse(any(info['official_scorer_diagnostics'].values()))
        for name,n,expected in [('dev',519,stats['macro']['macro_ndcg@10']),('train_val',348,.3707682492570641)]:
            with (OUT/f'{name}_queries.csv').open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows),n)
            self.assertEqual(len(set((r['domain'],r['qid']) for r in rows)),n)
            self.assertTrue(all(r['Main_recall']==r['Source_recall'] for r in rows))
            def macro(k):
                return np.mean([np.mean([float(r[k]) for r in rows if r['domain']==d]) for d in DOMAINS])
            self.assertAlmostEqual(macro('Main'),expected,places=12)
            if name=='train_val':
                self.assertAlmostEqual(macro('R3'),.318005,places=6)
                self.assertAlmostEqual(macro('R1'),.307969,places=6)
            else:
                self.assertAlmostEqual(macro('Source'),.2996116854069724,places=12)
                self.assertAlmostEqual(macro('B1'),.316136,places=6)
                with (OUT/'dev_pairs.csv').open() as f:
                    main_pairs = [r for r in csv.DictReader(f) if r['holm']]
                self.assertEqual(len(main_pairs),3)
                for r in main_pairs:
                    self.assertAlmostEqual(macro('Main')-macro(r['control']),float(r['delta']),places=12)
                    self.assertLess(float(r['holm']),.001)
                    self.assertGreater(float(r['low']),0)


if __name__ == '__main__':
    unittest.main()
