#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全 13 域「同分词档」公式核对：本组从零 BM25 vs 官方 starter_kit/bm25.py（库实现）。

注意：这里对照的是官方 **纯 Python starter `bm25.py`**（教学用简化实现），
不是基线组/官方正式基线 `official_baseline.py`（Pyserini Lucene analyzer +
gensim LuceneBM25Model，查询侧也带 IDF 权重，IDF=log(N+1)-log(df+0.5)）。
两者公式不同，不能混为一谈；详见 20261210_shirako_BM25实验分析.md。

为什么抽样：官方纯 Python starter 的 search() 对每个 query 全表扫描 N 篇文档，
在 13 域全量上耗时过长（history 单域 240 queries x 200k docs）。打分公式与 N 无关，
因此每个域取前 --max-docs 篇文档，核对**统计量 + 逐文档打分**，足以证明公式一致。

核对项（全部来自库实现对象，不使用我们自己的统计量）：
  * token 序列：monkey-patch 官方 tokenize 为 preprocess.tokenize(ALIGN_CONFIG)
  * N / avgdl / 每篇 doc_len / 每个 term 的 idf
  * 官方 BM25._score(q_terms, i) vs 本组 BM25Scratch._score_terms(q_terms, i)

前置：需要官方 starter kit 的 bm25.py（不入库，从官方仓库获取）：
  curl -sSL -o RETECO.tar.gz \\
    https://codeload.github.com/DataScienceUIBK/RETECO/tar.gz/refs/heads/main
  tar -xzf RETECO.tar.gz --strip-components=1 RETECO-main/starter_kit
官方 starter kit 固定 commit：7ee8acfa711639290bed5ff5b5a5aad9480ba539
（见 组员阅读/论文复现/基线复现报告.pdf 附录 A）

用法：
  python verify_formula.py --starter ../RETECO_starter/starter_kit \\
      --data ../reteco_data --max-docs 20000 \\
      --json-out results/20261210_shirako_formula_check.json
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
from pathlib import Path

from bm25_scratch import BM25Scratch
from preprocess import ALIGN_CONFIG, tokenize

HERE = Path(__file__).resolve().parent
DOMAINS = [
    "bitcoin", "cardano", "economics", "genealogy", "history", "hsm",
    "iota", "law", "monero", "politics", "quant", "travel", "workplace",
]


def load_official_bm25(starter_dir: Path):
    """动态加载官方 starter_kit/bm25.py 并统一分词器（不依赖固定本地路径）。"""
    path = Path(starter_dir) / "bm25.py"
    if not path.is_file():
        raise SystemExit(
            f"未找到官方 bm25.py: {path}\n"
            "请先用 --starter 指向官方 starter_kit 目录，获取方式见本文件头部注释。"
        )
    spec = importlib.util.spec_from_file_location("official_bm25", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"无法加载 {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # 让库实现与本组吃完全相同的 token（ALIGN_CONFIG = 小写 + alnum，不去停用词）
    mod.tokenize = lambda t: tokenize(t, ALIGN_CONFIG)
    return mod


def load_domain(data_root: Path, domain: str, max_docs: int):
    folder = Path(data_root) / "track1_tempo" / domain
    ids, texts = [], []
    with (folder / "documents.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            ids.append(rec["id"])
            texts.append(rec["content"])
            if max_docs and len(ids) >= max_docs:
                break
    with (folder / "examples_dev.jsonl").open(encoding="utf-8") as f:
        query = json.loads(f.readline())["query"]
    return ids, texts, query


def main() -> None:
    ap = argparse.ArgumentParser(description="全 13 域公式一致性核对")
    ap.add_argument("--starter", type=Path,
                    default=HERE.parent / "RETECO_starter" / "starter_kit",
                    help="官方 starter_kit 目录（含 bm25.py），不入库")
    ap.add_argument("--data", type=Path, default=HERE.parent / "reteco_data",
                    help="RETECO release 根目录（含 track1_tempo/）")
    ap.add_argument("--max-docs", type=int, default=20000,
                    help="每域抽样文档数（0=全量，会很慢）")
    ap.add_argument("--json-out", type=Path,
                    default=HERE / "results" / "20261210_shirako_formula_check.json")
    args = ap.parse_args()

    official = load_official_bm25(args.starter)
    results = {}
    print(f"{'domain':12s} {'docs':>7s} {'avgdl':>10s} {'idf_err':>10s} "
          f"{'score_err':>12s}  verdict")
    for d in DOMAINS:
        ids, texts, query = load_domain(args.data, d, args.max_docs)
        off = official.BM25(ids, texts, k1=0.9, b=0.4)
        mine = BM25Scratch(ids, texts, k1=0.9, b=0.4, config=ALIGN_CONFIG)

        len_err = max(abs(a - b) for a, b in zip(off.doc_len, mine.doc_len))
        avgdl_err = abs(off.avgdl - mine.avgdl)
        idf_err = max(
            (abs(v - mine.idf.get(t, float("nan"))) for t, v in off.idf.items()),
            default=0.0,
        )
        q_terms = tokenize(query, ALIGN_CONFIG)
        score_err = 0.0
        for i in range(len(ids)):
            score_err = max(
                score_err, abs(off._score(q_terms, i) - mine._score_terms(q_terms, i))
            )
        ok = (len_err == 0 and avgdl_err == 0 and idf_err == 0
              and score_err < 1e-12 and off.N == mine.N)
        results[d] = {
            "docs": off.N,
            "avgdl": off.avgdl,
            "doc_len_max_abs_err": len_err,
            "avgdl_abs_err": avgdl_err,
            "idf_max_abs_err": idf_err,
            "score_max_abs_err": score_err,
            "query_terms": len(q_terms),
            "pass": ok,
        }
        print(f"{d:12s} {off.N:7d} {off.avgdl:10.3f} {idf_err:10.2e} "
              f"{score_err:12.2e}  {'PASS' if ok else 'FAIL'}")
        del off, mine, ids, texts
        gc.collect()

    worst = max(r["score_max_abs_err"] for r in results.values())
    summary = {
        "method": "official starter_kit/bm25.py vs BM25Scratch, same tokenizer (ALIGN_CONFIG)",
        "caveat": "对照对象是官方纯 Python starter（教学简化实现），不是正式基线 official_baseline.py",
        "starter_dir": str(args.starter),
        "data_root": str(args.data),
        "max_docs_per_domain": args.max_docs,
        "worst_score_max_abs_err": worst,
        "all_pass": all(r["pass"] for r in results.values()),
        "per_domain": results,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    print(f"\nworst per-document score abs err = {worst:.2e}")
    print("VERDICT:", "PASS (formula identical to library implementation)"
          if summary["all_pass"] else "FAIL")
    print(f"wrote {args.json_out}")


if __name__ == "__main__":
    main()
