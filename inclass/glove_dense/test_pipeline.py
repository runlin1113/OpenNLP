from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from preprocess import load_stopwords, tokenize
from retrieve import normalize, write_run
from score import independent_ndcg, read_run


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stopwords = load_stopwords(Path(__file__).with_name("stopwords_en.txt"))

    def test_preprocessing_is_deterministic_and_keeps_years(self):
        text = "<p>The BITCOIN price jumped in 2023!</p>"
        self.assertEqual(tokenize(text, self.stopwords), ["bitcoin", "price", "jumped", "2023"])
        self.assertEqual(tokenize(text, self.stopwords), tokenize(text, self.stopwords))

    def test_cosine_normalization(self):
        matrix = normalize(np.asarray([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
        self.assertAlmostEqual(float(np.linalg.norm(matrix[0])), 1.0, places=6)
        self.assertTrue(np.all(matrix[1] == 0))

    def test_independent_ndcg_matches_known_example(self):
        ranked = ["a", "x", "b", "y"]
        gold = {"a", "b"}
        dcg = 1.0 + 1.0 / np.log2(4)
        ideal = 1.0 + 1.0 / np.log2(3)
        self.assertAlmostEqual(independent_ndcg(ranked, gold), dcg / ideal, places=12)

    def test_trec_round_trip_and_tie_break(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_path = Path(tmp) / "run.trec"
            raw_path = Path(tmp) / "raw.tsv"
            write_run(
                run_path, ["q1"], ["doc_b", "doc_a"],
                np.asarray([[1.0, 0.0]], dtype=np.float32),
                np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32),
                2, "test", raw_path,
            )
            run, unknown = read_run(run_path, {"doc_a", "doc_b"})
            ordered = sorted(run["q1"], key=run["q1"].get, reverse=True)
            self.assertEqual(ordered, ["doc_b", "doc_a"])
            self.assertEqual(unknown, 0)
            self.assertEqual(run["q1"]["doc_b"], 2.0)
            self.assertEqual(run["q1"]["doc_a"], 1.0)


if __name__ == "__main__":
    unittest.main()
