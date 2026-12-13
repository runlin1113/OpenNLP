"""课内方法组 B（GloVe 平均池化，合并口径）· 4 个正式单元测试。

映射自组员 B `glove_dense/test_pipeline.py` 的 4 个测试，改写为适配本目录的
PreprocessConfig / CSR 池化 / search / write_trec_run / make_top100 / score_file_rank：

  1. test_preprocessing_is_deterministic_and_keeps_years  预处理确定性、年份保留、198 词表生效
  2. test_normalization_and_scoring                        L2 归一、全 OOV 零向量、同分 docid 降序
  3. test_independent_ndcg_matches_known_example           独立 nDCG 与手算样例一致
  4. test_trec_round_trip_and_tie_break                    六列 TREC 往返、格式与同分规则

运行：在本目录执行 `python -m unittest -v test_pipeline.py`
依赖：numpy（venv `.../envs/default/Scripts/python.exe`），不加载 GloVe 全量权重。
"""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from glove_retrieval import search, vectorize_queries, write_trec_run
from make_top100 import process
from preprocess import ALIGN_CONFIG, DEFAULT_CONFIG, tokenize
from score_file_rank import ndcg_at_k, order_file_rank, order_score, read_run

FINGERPRINT_MERGED = "165158519ddfcf1b"


class PipelineTests(unittest.TestCase):
    def test_preprocessing_is_deterministic_and_keeps_years(self):
        text = "<p>The BITCOIN price jumped in 2023!</p>"
        expected = ["bitcoin", "price", "jumped", "2023"]
        self.assertEqual(tokenize(text, DEFAULT_CONFIG), expected)
        self.assertEqual(tokenize(text, DEFAULT_CONFIG), tokenize(text, DEFAULT_CONFIG))

        t2 = "In 2023, aren't there couldn't 1942 transactions?"
        toks = tokenize(t2, DEFAULT_CONFIG)
        self.assertIn("2023", toks)
        self.assertIn("1942", toks)
        for bad in ("aren", "couldn", "t", "in", "there"):
            self.assertNotIn(bad, toks, f"stopword {bad!r} should be filtered")

        # A/B 的 preprocess.py 逐字节同源，指纹必须一致
        self.assertEqual(DEFAULT_CONFIG.fingerprint(), FINGERPRINT_MERGED)
        self.assertNotEqual(ALIGN_CONFIG.fingerprint(), FINGERPRINT_MERGED)

    def test_normalization_and_scoring(self):
        # 合成 2 维词向量：[3,4] 归一后 L2=1；全 OOV 查询必须是零向量而非 NaN
        E = np.asarray([[3.0, 4.0]], dtype=np.float32)
        vocab = {"alpha": 0}
        Q, stats = vectorize_queries(
            [{"query": "alpha"}, {"query": "zzzznotinvocab"}],
            vocab, E, DEFAULT_CONFIG,
        )
        self.assertAlmostEqual(float(np.linalg.norm(Q[0])), 1.0, places=6)
        self.assertTrue(np.all(Q[1] == 0))
        self.assertTrue(np.isfinite(Q).all())
        self.assertEqual(stats["n_all_oov_queries"], 1)

        # 同分排序：score 降序 + doc_id 降序（官方 score_runs.py 规则）
        Q2 = np.asarray([[1.0, 0.0]], dtype=np.float32)
        D = np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        rows = search(Q2, D, ["doc_a", "doc_b"], ["q1"], top_k=2)
        self.assertEqual(len(rows), 1)
        qid, ranked = rows[0]
        self.assertEqual(qid, "q1")
        self.assertEqual([d for d, _ in ranked], ["doc_b", "doc_a"])
        self.assertTrue(all(ranked[i][1] >= ranked[i + 1][1] for i in range(len(ranked) - 1)))

    def test_independent_ndcg_matches_known_example(self):
        ranked = ["a", "x", "b", "y"]
        grades = {"a": 1, "b": 1}
        dcg = 1.0 + 1.0 / math.log2(4)
        ideal = 1.0 + 1.0 / math.log2(3)
        self.assertAlmostEqual(ndcg_at_k(ranked, grades), dcg / ideal, places=12)

    def test_trec_round_trip_and_tie_break(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src", Path(tmp) / "dst"
            run = src / "track1_tempo" / "iota" / "run_1a_dev.trec"
            # 直接走本目录的写 run 函数，再截断与读回
            n = write_trec_run(run, [("q1", [("doc_b", 1.0), ("doc_a", 1.0)])], "test")
            self.assertEqual(n, 2)
            info = process(src, dst, "iota", "dev", 100)
            self.assertTrue(info["valid"], info["issues"])
            self.assertEqual(info["written_lines"], 2)

            out = dst / "track1_tempo" / "iota" / "run_1a_dev.trec"
            lines = [l.split() for l in out.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), 2)
            for cols in lines:
                self.assertEqual(len(cols), 6)
                self.assertEqual(cols[1], "Q0")
            self.assertEqual([int(c[3]) for c in lines], [1, 2])
            self.assertGreaterEqual(float(lines[0][4]), float(lines[1][4]))

            entries = read_run(out)["q1"]
            self.assertEqual([e[1] for e in entries], ["doc_b", "doc_a"])
            self.assertEqual(order_file_rank(entries), order_score(entries))


if __name__ == "__main__":
    unittest.main()
