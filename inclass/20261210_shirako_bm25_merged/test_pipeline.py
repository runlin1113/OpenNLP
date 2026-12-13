"""课内方法组 A（从零 BM25，合并口径）· 4 个正式单元测试。

映射自组员 B `glove_dense/test_pipeline.py` 的 4 个测试，改写为适配本目录的
PreprocessConfig / BM25Scratch / evaluate / make_top100 / score_file_rank：

  1. test_preprocessing_is_deterministic_and_keeps_years  预处理确定性、年份保留、198 词表生效
  2. test_normalization_and_scoring                        BM25 打分公式与同分排序（原 cosine normalization）
  3. test_independent_ndcg_matches_known_example           独立 nDCG 与手算样例一致
  4. test_trec_round_trip_and_tie_break                    六列 TREC 往返、格式与同分规则

运行：在本目录执行 `python -m unittest -v test_pipeline.py`
依赖：numpy/scipy 非必需（本文件只用标准库 + 本目录脚本），pytrec_eval 不参与。
"""
from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from bm25_scratch import BM25Scratch, _naive_score
from evaluate import ndcg_at_10, ordered_docids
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

        # 合并口径关键：NLTK 198 词表的无撇号形式在 [a-z0-9]+ 下必须生效
        t2 = "In 2023, aren't there couldn't 1942 transactions?"
        toks = tokenize(t2, DEFAULT_CONFIG)
        self.assertIn("2023", toks)
        self.assertIn("1942", toks)
        for bad in ("aren", "couldn", "t", "in", "there"):
            self.assertNotIn(bad, toks, f"stopword {bad!r} should be filtered")

        # 配置指纹把停用词表一并哈希，改动配置必须改变指纹
        self.assertEqual(DEFAULT_CONFIG.fingerprint(), FINGERPRINT_MERGED)
        self.assertNotEqual(ALIGN_CONFIG.fingerprint(), FINGERPRINT_MERGED)

    def test_normalization_and_scoring(self):
        texts = ["alpha in 2023", "alpha in 2024"]
        model = BM25Scratch(["doc_a", "doc_b"], texts, config=DEFAULT_CONFIG)
        q_terms = tokenize("alpha", DEFAULT_CONFIG)
        self.assertEqual(q_terms, ["alpha"])

        # 倒排索引打分与按定义重算的朴素实现逐位一致
        for i, text in enumerate(texts):
            expect = _naive_score(
                q_terms, tokenize(text, DEFAULT_CONFIG),
                model.idf, model.avgdl, model.k1, model.b,
            )
            self.assertAlmostEqual(model._score_terms(q_terms, i), expect, places=12)
        self.assertEqual(model.k1, 0.9)
        self.assertEqual(model.b, 0.4)

        # 两文档 doc_len / tf 相同 -> 同分；官方规则为 doc_id 降序
        res = model.search("alpha")
        self.assertEqual([d for d, _ in res], ["doc_b", "doc_a"])
        self.assertTrue(all(res[i][1] >= res[i + 1][1] for i in range(len(res) - 1)))

    def test_independent_ndcg_matches_known_example(self):
        ranked = ["a", "x", "b", "y"]
        grades = {"a": 1, "b": 1}
        dcg = 1.0 + 1.0 / math.log2(4)
        ideal = 1.0 + 1.0 / math.log2(3)
        self.assertAlmostEqual(ndcg_at_k(ranked, grades), dcg / ideal, places=12)
        self.assertAlmostEqual(ndcg_at_10(ranked, grades), dcg / ideal, places=12)
        self.assertEqual(ordered_docids({"a": 1.0, "b": 1.0}), ["b", "a"])

    def test_trec_round_trip_and_tie_break(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src", Path(tmp) / "dst"
            run = src / "track1_tempo" / "iota" / "run_1a_dev.trec"
            run.parent.mkdir(parents=True)
            # 同分组按 doc_id 降序写入（官方规则），score 随 rank 不增加
            run.write_text(
                "q1\tQ0\tdoc_b\t1\t1.000000\ttest\n"
                "q1\tQ0\tdoc_a\t2\t1.000000\ttest\n",
                encoding="utf-8", newline="\n",
            )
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
