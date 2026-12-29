#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for the P4 control input matrices (no corpus, model or GPU).

Run:  python -m unittest -v rerank.test_control_inputs
"""
import unittest

import numpy as np

from .control_inputs import (contained_from_parts, fourgram_parts,
                             peer_similarity, reuse_similarity)


class PeerSimilarityTests(unittest.TestCase):
    def test_shape_symmetry_diagonal_and_identical_docs(self):
        docs = ['alpha beta gamma delta epsilon',
                'alpha beta gamma delta epsilon',
                'zeta eta theta iota kappa']
        sim = peer_similarity('query words', docs)
        self.assertEqual(sim.shape, (3, 3))
        np.testing.assert_array_equal(sim, sim.T)
        np.testing.assert_array_equal(np.diag(sim), np.zeros(3))
        self.assertAlmostEqual(sim[0, 1], 1.0, places=12)
        self.assertEqual(sim[0, 2], 0.0)
        self.assertEqual(sim[1, 2], 0.0)

    def test_query_terms_are_excluded(self):
        # docs consist only of query terms -> no non-query vocabulary -> zero sim
        sim = peer_similarity('apple banana cherry', ['apple banana cherry', 'apple banana cherry'])
        self.assertEqual(sim.tolist(), [[0.0, 0.0], [0.0, 0.0]])

    def test_partial_overlap_is_between_zero_and_one(self):
        docs = ['alpha beta gamma', 'alpha beta delta', 'omega sigma tau']
        sim = peer_similarity('unrelated', docs)
        self.assertGreater(sim[0, 1], 0.0)
        self.assertLess(sim[0, 1], 1.0)
        self.assertEqual(sim[0, 2], 0.0)


class ReuseSimilarityTests(unittest.TestCase):
    def test_fourgram_parts_and_contained(self):
        docs = ['aa bb cc dd ee', 'aa bb cc dd ee', 'aa bb cc dd xx', 'aa bb']
        shared, counts = fourgram_parts(docs)
        np.testing.assert_array_equal(counts, [2, 2, 2, 0])
        np.testing.assert_array_equal(shared, [[0, 2, 1, 0],
                                               [2, 0, 1, 0],
                                               [1, 1, 0, 0],
                                               [0, 0, 0, 0]])
        np.testing.assert_allclose(contained_from_parts(shared, counts), [1.0, 1.0, 0.5, 0.0])

    def test_overlap_coefficient(self):
        docs = ['aa bb cc dd ee', 'aa bb cc dd ee', 'aa bb cc dd xx', 'aa bb']
        sim = reuse_similarity('ignored', docs)
        np.testing.assert_array_equal(sim, sim.T)
        np.testing.assert_array_equal(np.diag(sim), np.zeros(4))
        self.assertEqual(sim[0, 1], 1.0)
        self.assertEqual(sim[0, 2], 0.5)
        self.assertEqual(sim[0, 3], 0.0)

    def test_query_does_not_affect_reuse(self):
        docs = ['aa bb cc dd ee', 'aa bb cc dd ff']
        np.testing.assert_array_equal(reuse_similarity('x', docs), reuse_similarity('y z', docs))


if __name__ == '__main__':
    unittest.main()
