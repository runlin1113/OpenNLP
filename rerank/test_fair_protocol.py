#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""成员 C 公平调参协议的前置测试（member_C_reranking.md 阶段二）。

验证：
  1. ``learn.train`` 的 num_leaves 已参数化，默认 9 与发布版行为一致；
  2. 5 / 9 / 15 叶产生不同但确定性的模型；
  3. ``learn.folds`` 在 863 条 train_fit 上做分域五折，稳定且无未分配查询；
  4. 23 项特征名与发布证据一致。

运行： python -m unittest -v rerank.test_fair_protocol
"""
import json
import unittest
import numpy as np

from .inputs import DOMAINS, ROOT
from .learn import CORE, folds, manifest, select, train

EVIDENCE = ROOT / 'rerank/evidence/20261223'


def synthetic(n=40, m=100, names=('a', 'b', 'c')):
    rng = np.random.default_rng(7)
    x = rng.random((n, m, len(names)))
    y = np.zeros((n, m))
    y[:, :3] = 1
    rng.shuffle(y, axis=1)
    return x, y, list(names)


class ParameterizationTests(unittest.TestCase):
    def test_default_matches_published_num_leaves(self):
        x, y, names = synthetic()
        a = train(x, y, names, 'lambdarank', 8, 20261223)
        b = train(x, y, names, 'lambdarank', 8, 20261223, num_leaves=9)
        self.assertEqual(a.model_to_string(), b.model_to_string())
        self.assertEqual(int(b.params['num_leaves']), 9)

    def test_num_leaves_changes_model_deterministically(self):
        x, y, names = synthetic()
        texts = {}
        for leaves in (5, 9, 15):
            m = train(x, y, names, 'lambdarank', 8, 20261223, num_leaves=leaves)
            self.assertEqual(int(m.params['num_leaves']), leaves)
            self.assertEqual(m.model_to_string(),
                             train(x, y, names, 'lambdarank', 8, 20261223,
                                   num_leaves=leaves).model_to_string())
            texts[leaves] = m.model_to_string()
        self.assertEqual(len(set(texts.values())), 3)

    def test_invalid_num_leaves(self):
        x, y, names = synthetic()
        with self.assertRaises(ValueError):
            train(x, y, names, 'binary', 5, 1, num_leaves=1)


class FoldTests(unittest.TestCase):
    def test_five_folds_are_stratified_and_stable(self):
        m = manifest()
        keys = np.asarray([k for k, v in m.items() if v == 'train_fit'], dtype=object)
        self.assertEqual(len(keys), 863)
        f = folds(keys)
        self.assertEqual(f.shape, (863,))
        self.assertEqual(set(f.tolist()), {0, 1, 2, 3, 4})
        np.testing.assert_array_equal(f, folds(keys))
        for d in DOMAINS:
            sub = f[keys[:, 0] == d]
            self.assertGreater(len(sub), 0)
            self.assertEqual(set(sub.tolist()), {0, 1, 2, 3, 4})

    def test_feature_names_match_release(self):
        cfg = json.loads((EVIDENCE / 'selected.json').read_text(encoding='utf8'))
        names = select(cfg['groups'])
        self.assertEqual(len(names), 23)
        self.assertEqual(names[:3], ['base', 'similarity', 'rank'])
        self.assertEqual(len(select(CORE)), 10)


if __name__ == '__main__':
    unittest.main()
