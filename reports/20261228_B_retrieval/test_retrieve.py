#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""成员 B 无标签召回入口的正式单元测试。

覆盖文档 §4.1 / §4.2 / §8 与 D 的五类反例要求：
  1. 推理路径不允许读取 qrels 类文件（白名单拒绝）
  2. 极小假数据 + 无 qrels 目录可完整跑通（冒烟）
  3. 恰好 100 行、100 个唯一合法 ID、rank 1..100、score 有限且非递增
  4. 查询顺序可恢复
  5. 缺文件与重复 ID 有清晰报错
  6. 已完成域可恢复跳过，--force 才重算
  7. reasonir 后端缺少 model/index 时清晰失败且不伪造候选

运行： python -m unittest -v test_retrieve.py
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import retrieve  # noqa: E402

PY = sys.executable


def make_fake(root: Path, domain="iota", n_docs=137, n_queries=3, split="dev", duplicate=False):
    folder = root / domain
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "documents.jsonl").open("w", encoding="utf8") as f:
        for i in range(n_docs):
            f.write(json.dumps({"id": f"doc_{i:04d}", "content": f"bitcoin transaction year 2023 topic {i % 7} text"}) + "\n")
        if duplicate:
            f.write(json.dumps({"id": "doc_0000", "content": "duplicate"}) + "\n")
    with (folder / f"examples_{split}.jsonl").open("w", encoding="utf8") as f:
        for i in range(n_queries):
            f.write(json.dumps({"id": f"q{i}", "query": "bitcoin transaction 2023"}) + "\n")
    return folder


def run_cli(*args):
    return subprocess.run([PY, str(HERE / "retrieve.py"), *args], capture_output=True, text=True)


class UnlabeledPathTests(unittest.TestCase):
    def test_whitelist_rejects_qrels(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "qrels_dev.txt"
            p.write_text("q 0 d 1\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "not allowed"):
                retrieve.read_jsonl(p, "query")

    def test_missing_input_clear_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "iota").mkdir()
            queries, ids, texts = None, None, None
            with self.assertRaises(FileNotFoundError):
                retrieve.load_inputs(root / "iota", "dev", "bm25")

    def test_duplicate_doc_id_clear_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_fake(root, duplicate=True)
            os.environ["RETECO_SPLIT"] = "dev"
            with self.assertRaisesRegex(ValueError, "duplicate id"):
                retrieve.read_jsonl(root / "iota" / "documents.jsonl", "content")

    def test_reasonir_requires_model_and_index(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_fake(root)
            r = run_cli("--data", str(root), "--split", "dev", "--output", str(root / "out"),
                        "--config", str(HERE / "retrieve_config.json"),
                        "--report-dir", str(root / "rep"), "--backend", "reasonir",
                        "--domains", "iota")
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("--model and --index", r.stderr + r.stdout)


class CandidateFormatTests(unittest.TestCase):
    def test_smoke_no_qrels_and_full_format(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_fake(root)
            rep = root / "rep"
            out = root / "out"
            r = run_cli("--data", str(root), "--split", "dev", "--output", str(out),
                        "--config", str(HERE / "retrieve_config.json"),
                        "--report-dir", str(rep), "--domains", "iota")
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            trec = out / "iota" / "run_1a_dev.trec"
            self.assertTrue(trec.is_file())
            lines = trec.read_text(encoding="utf8").splitlines()
            self.assertEqual(len(lines), 300)
            per_q = {}
            for line in lines:
                q, marker, doc, rank, score, tag = line.split()
                self.assertEqual(marker, "Q0")
                per_q.setdefault(q, []).append((int(rank), doc, float(score)))
            self.assertEqual(set(per_q), {"q0", "q1", "q2"})
            self.assertEqual(lines[0].split()[0], "q0")  # 查询顺序可恢复
            for q, rows in per_q.items():
                self.assertEqual([r for r, _, _ in rows], list(range(1, 101)))
                ids = [d for _, d, _ in rows]
                self.assertEqual(len(set(ids)), 100)
                self.assertTrue(all(d.startswith("doc_") for d in ids))
                self.assertTrue(all(math.isfinite(s) for _, _, s in rows))
                scores = [s for _, _, s in rows]
                self.assertTrue(all(scores[i] >= scores[i + 1] for i in range(99)))
            with (rep / "candidate_audit.csv").open(encoding="utf8") as f:
                audit = list(__import__("csv").DictReader(f))
            self.assertEqual(len(audit), 1)
            self.assertEqual(audit[0]["status"], "OK")
            self.assertEqual(audit[0]["actual_rows"], "300")
            self.assertEqual(audit[0]["unknown_ids"], "0")
            self.assertTrue((rep / "runtime.json").is_file())
            self.assertTrue((rep / "recovery.log").is_file())
            self.assertTrue((rep / "SHA256SUMS.txt").is_file())
            # 推理目录里本来就没有 qrels；显式再放一个也不应被读取
            (root / "iota" / "qrels_dev.txt").write_text("q0 0 doc_0001 1\n", encoding="utf8")
            r2 = run_cli("--data", str(root), "--split", "dev", "--output", str(root / "out2"),
                         "--config", str(HERE / "retrieve_config.json"),
                         "--report-dir", str(root / "rep2"), "--domains", "iota")
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            self.assertEqual(len((root / "out2" / "iota" / "run_1a_dev.trec").read_text().splitlines()), 300)

    def test_resume_skips_completed_domain(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            make_fake(root)
            rep, out = root / "rep", root / "out"
            base = ["--data", str(root), "--split", "dev", "--output", str(out),
                    "--config", str(HERE / "retrieve_config.json"),
                    "--report-dir", str(rep), "--domains", "iota"]
            self.assertEqual(run_cli(*base).returncode, 0)
            first = (out / "iota" / "run_1a_dev.trec").read_text(encoding="utf8")
            r = run_cli(*base)
            self.assertEqual(r.returncode, 0)
            self.assertIn("SKIP iota", r.stdout)
            self.assertEqual(first, (out / "iota" / "run_1a_dev.trec").read_text(encoding="utf8"))
            r = run_cli(*base, "--force")
            self.assertEqual(r.returncode, 0)
            self.assertIn("FORCE recompute", r.stdout)
            self.assertIn("OK iota", r.stdout)


if __name__ == "__main__":
    unittest.main()
