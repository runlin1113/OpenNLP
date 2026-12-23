"""Run from a clean checkout without corpus, qrels, external models or GPU."""
import csv
import hashlib
import json
import unittest
from statistics import mean

import lightgbm as lgb
import numpy as np

from baseline.score import _load_official_scorer
from .inputs import DOMAINS, ROOT
from .learn import manifest, select, predict, matrix
from .features import features

EVIDENCE = ROOT / 'rerank/evidence/20261223'


class ReleaseTests(unittest.TestCase):
    def test_frozen_models_and_scorer(self):
        _load_official_scorer()
        hashes = {}
        for row in (EVIDENCE/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines():
            digest, path = row.split('  ', 1)
            hashes[path] = digest
        cfg = json.loads((EVIDENCE/'selected.json').read_text())
        names = select(cfg['groups'])
        self.assertEqual(len(names), 23)
        folder = ROOT/'rerank/release'
        files = json.loads((folder/'index.json').read_text())['Main']
        self.assertEqual(files, [f'Main_{seed}.txt' for seed in cfg['seeds']])
        texts = ['river flood' if i % 2 else 'river flood records of 2001' for i in range(100)]
        cols = features('river', texts, np.arange(100, 0, -1), np.linspace(1, -1, 100))
        x = matrix(cols, names)[None, :, :]
        for file in files:
            p = folder/file
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), hashes['rerank/release/'+file])
            model = lgb.Booster(model_str=p.read_text(encoding='utf8'))
            self.assertEqual(model.feature_name(), names)
            self.assertEqual(model.num_trees(), cfg['rounds'])
            scores = predict(model, x)
            self.assertEqual(scores.shape, (1, 100))
            self.assertTrue(np.isfinite(scores).all())

    def test_published_tables(self):
        splits = manifest()
        for split, n in [('dev', 519), ('train_val', 348)]:
            with (EVIDENCE/f'{split}_queries.csv').open(encoding='utf8') as f:
                rows = list(csv.DictReader(f))
            keys = {(r['domain'], r['qid']) for r in rows}
            self.assertEqual(len(keys), n)
            self.assertEqual(len(rows), n)
            if split == 'train_val':
                self.assertEqual(keys, {k for k, v in splits.items() if v == split})
            self.assertTrue(all(r['Source_recall'] == r['Main_recall'] for r in rows))
            with (EVIDENCE/f'{split}_summary.csv').open(encoding='utf8') as f:
                results = {r['method']: float(r['ndcg']) for r in csv.DictReader(f)}
            for method in ['Main', 'NoContext', 'Source', 'R3']:
                value = mean(mean(float(r[method]) for r in rows if r['domain']==d) for d in DOMAINS)
                self.assertAlmostEqual(value, results[method], places=12)
            if split == 'dev':
                self.assertAlmostEqual(results['Main'], 0.4113007062372993, places=12)
