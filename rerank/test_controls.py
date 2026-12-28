#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""成员 C 强对照的正式单元测试（无需语料、模型或 GPU）。

运行： python -m unittest -v rerank.test_controls
"""
import unittest
import numpy as np
from .controls import endpoint_report, minmax, mmr_rerank, threshold_demote


class ControlTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(20261228)
        self.rel = np.array([0.1, 0.9, 0.5, 0.5, 0.2, 0.7, 0.3, 0.3, 0.8, 0.4])
        self.sim = rng.random((10, 10))
        self.sim = (self.sim + self.sim.T) / 2
        np.fill_diagonal(self.sim, 0.0)
        self.ov = np.array([0.9, 0.1, 0.8, 0.0, 0.6, 0.2, 0.7, 0.1, 0.3, 0.5])
        self.base = np.argsort(-minmax(self.rel), kind='stable')

    def test_minmax_constant(self):
        np.testing.assert_array_equal(minmax([3.0] * 10), np.zeros(10))

    def test_mmr_weight_one_restores_source_order(self):
        for w in (1.0,):
            order = mmr_rerank(self.rel, self.sim, w)
            np.testing.assert_array_equal(order, self.base)
        self.assertEqual(len(order), 10)
        self.assertEqual(sorted(order.tolist()), list(range(10)))

    def test_mmr_ties_are_stable(self):
        rel = np.array([0.5, 0.5, 0.5, 0.5])
        sim = np.zeros((4, 4))
        np.testing.assert_array_equal(mmr_rerank(rel, sim, 1.0), [0, 1, 2, 3])

    def test_mmr_weight_zero_is_not_relevance(self):
        rel = np.array([1.0, 0.0, 0.0, 0.0])
        sim = np.zeros((4, 4))
        sim[0] = [0, 1, 1, 1]
        sim[:, 0] = [0, 1, 1, 1]
        order = mmr_rerank(rel, sim, 0.0)
        self.assertEqual(order[0], 0)  # 无已选集时仍取相关性最高者
        self.assertTrue(set(order) == {0, 1, 2, 3})

    def test_threshold_demote_endpoints_restore_order(self):
        for t, d in [(0.5, 0.0), (2.0, 100.0), (0.3, 0.0)]:
            order, score = threshold_demote(self.rel, self.ov, t, d)
            np.testing.assert_array_equal(order, self.base)
            self.assertTrue(np.isfinite(score).all())
        order, _ = threshold_demote(self.rel, self.ov, 0.5, 1.0)
        self.assertFalse(np.array_equal(order, self.base))
        self.assertEqual(sorted(order.tolist()), list(range(10)))

    def test_sim_cutoff_and_validation(self):
        order = mmr_rerank(self.rel, self.sim, 0.5, sim_cutoff=2.0)
        self.assertEqual(sorted(order.tolist()), list(range(10)))
        with self.assertRaises(ValueError):
            mmr_rerank(self.rel, np.zeros((3, 3)), 0.5)
        with self.assertRaises(ValueError):
            mmr_rerank(self.rel, self.sim, 1.5)
        with self.assertRaises(ValueError):
            threshold_demote(self.rel, self.ov, 0.5, -1.0)

    def test_endpoint_report_covers_all_knobs(self):
        rows = endpoint_report(self.rel, self.ov, self.sim)
        self.assertEqual(len(rows), 3 * 4 + 3)
        self.assertTrue(all('restores_source_order' in r for r in rows))
        # 两个端点必须还原原序
        self.assertTrue(any(r['control'] == 'mmr' and r['weight'] == 1.0
                            and r['restores_source_order'] for r in rows))
        self.assertTrue(any(r['control'] == 'threshold_demote' and r['demotion'] == 0.0
                            and r['restores_source_order'] for r in rows))


if __name__ == '__main__':
    unittest.main()
