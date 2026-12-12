#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手写 BM25（Okapi）检索器 —— 组员 A 的"从零实现"核心。

合规声明
--------
* 不 import rank_bm25 / pyserini / gensim / sklearn / whoosh 等任何现成 IR 库。
* 倒排索引、文档频率、IDF、词频饱和、长度归一、打分与排序全部自己写，
  仅使用 Python 标准库（math / collections / json / pickle / ...）。
* 打分公式手写在 `_score_terms()`，并附 `self_test()` 用独立朴素实现逐文档核对。
* **完全不含时间模块**：没有年份抽取、日期解析、时间过滤或时间加权。
  年份 token 与任何其他 token 走完全相同的统计路径（对照组定位）。

公式
----
    IDF(t) = ln( 1 + (N - df(t) + 0.5) / (df(t) + 0.5) )       # 非负，Okapi/Lucene 常用式
    score(q,d) = Σ_{t∈q} IDF(t) * tf(t,d)*(k1+1) / ( tf(t,d) + k1*(1-b+b*|d|/avgdl) )

    k1=0.9, b=0.4 —— 与官方 RETECO baseline（gensim LuceneBM25Model）一致。
    N / df / |d| / avgdl 的分母语料 = 该领域的完整 documents.jsonl（train/dev 共用同一语料）。

与官方实现的三层区分（必须记录在实验报告里）
--------------------------------------------
1) 官方正式基线 official_baseline.py（基线组的复现对象）：pyserini 的
   Lucene analyzer（英文停用词 + Porter 词干）+ gensim LuceneBM25Model，
   k1=0.9, b=0.4，IDF(t)=log(N+1)-log(df+0.5)，且**查询侧也带 IDF 权重**，
   用未归一化稀疏内积打分。它与"仅文档侧采用 BM25 权重"的课内公式
   并不等价（基线复现报告 §2.3 已明确这一点），不能拿总分接近证明实现一致。
2) 官方纯 Python starter starter_kit/bm25.py：教学用简化实现，文档侧
   BM25 权重，与本模块的公式一致。ALIGN_CONFIG + verify_formula.py 可在
   **同一份 token 输入**下逐文档核对 N / avgdl / doc_len / idf / score
   （13 域误差 0），这是"与库实现误差 <= 0.01"验收的落点。
3) 本模块（课内组对照组）：小写 + 标点切分 + 去停用词，**无词干**，
   文档长度在去停用词之后统计，年份 token 只是普通 token，无任何时间特征。

因此 (3) 的 nDCG 与 (1) 的官方 0.1147 存在系统性偏差，来源是分词器与
查询侧权重，不是公式写错，也不能解读为"课内方法更强"。正式分数一律以
组内 file_rank 公共评分口径 / 官方 score_runs.py 对 run 文件的结果为准。
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from preprocess import DEFAULT_CONFIG, ALIGN_CONFIG, PreprocessConfig, tokenize


class BM25Scratch:
    def __init__(
        self,
        doc_ids: Sequence[str],
        doc_texts: Sequence[str],
        *,
        k1: float = 0.9,
        b: float = 0.4,
        config: PreprocessConfig = DEFAULT_CONFIG,
        verbose: bool = False,
    ) -> None:
        if len(doc_ids) != len(doc_texts):
            raise ValueError("doc_ids and doc_texts must have the same length")
        if k1 <= 0 or not (0.0 <= b <= 1.0):
            raise ValueError("require k1 > 0 and 0 <= b <= 1")

        self.k1, self.b, self.config = k1, b, config
        self.doc_ids: List[str] = [str(x) for x in doc_ids]
        self.N: int = len(self.doc_ids)
        self.doc_len: List[int] = []
        self.avgdl: float = 0.0

        # 倒排索引：term -> {doc_index: tf}
        self.postings: Dict[str, Dict[int, int]] = {}
        self.df: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}

        t0 = time.time()
        for i, text in enumerate(doc_texts):
            toks = tokenize(text, config)
            self.doc_len.append(len(toks))
            tf = Counter(toks)
            for term, freq in tf.items():
                bucket = self.postings.get(term)
                if bucket is None:
                    self.postings[term] = {i: freq}
                else:
                    bucket[i] = freq
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0
        for term, bucket in self.postings.items():
            n = len(bucket)
            self.df[term] = n
            self.idf[term] = math.log(1.0 + (self.N - n + 0.5) / (n + 0.5))
        if verbose:
            print(
                f"[BM25Scratch] indexed {self.N} docs, vocab={len(self.postings)}, "
                f"avgdl={self.avgdl:.2f}, {time.time() - t0:.1f}s",
                file=sys.stderr,
            )

    # ---- 打分公式（从零手写） -------------------------------------------
    def _score_terms(self, q_terms: Sequence[str], doc_index: int) -> float:
        """对单篇文档累加 query 中每个 term 的 BM25 贡献。"""
        dl = self.doc_len[doc_index]
        norm = self.k1 * (1.0 - self.b + self.b * dl / (self.avgdl or 1.0))
        score = 0.0
        for term in q_terms:
            bucket = self.postings.get(term)
            if not bucket:
                continue
            f = bucket.get(doc_index)
            if not f:
                continue
            score += self.idf[term] * (f * (self.k1 + 1.0)) / (f + norm)
        return score

    def search(self, query: str, top_k: int = 1000) -> List[Tuple[str, float]]:
        """返回 [(doc_id, score)]，score 降序；平局按 doc_id 降序（trec_eval 规则）。"""
        q_terms = tokenize(query, self.config)
        if not q_terms or self.N == 0:
            return []
        accumulator: Dict[int, float] = {}
        for term in q_terms:
            bucket = self.postings.get(term)
            if not bucket:
                continue
            for doc_index, f in bucket.items():
                dl = self.doc_len[doc_index]
                norm = self.k1 * (1.0 - self.b + self.b * dl / (self.avgdl or 1.0))
                accumulator[doc_index] = accumulator.get(doc_index, 0.0) + (
                    self.idf[term] * (f * (self.k1 + 1.0)) / (f + norm)
                )
        scored = [(self.doc_ids[i], s) for i, s in accumulator.items()]
        # 稳定排序：先按 doc_id 降序，再按 score 降序 -> 平局保持 doc_id 降序
        scored.sort(key=lambda x: x[0], reverse=True)
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k] if top_k > 0 else scored

    def explain(self, query: str, doc_id: str) -> List[dict]:
        """逐词拆解打分，用于实验分析（为什么年份词权重低）。"""
        try:
            i = self.doc_ids.index(doc_id)
        except ValueError:
            return []
        rows = []
        for term in tokenize(query, self.config):
            bucket = self.postings.get(term, {})
            f = bucket.get(i, 0)
            if not f:
                continue
            dl = self.doc_len[i]
            norm = self.k1 * (1.0 - self.b + self.b * dl / (self.avgdl or 1.0))
            contrib = self.idf[term] * (f * (self.k1 + 1.0)) / (f + norm)
            rows.append(
                {
                    "term": term,
                    "df": self.df.get(term, 0),
                    "idf": round(self.idf[term], 6),
                    "tf": f,
                    "contribution": round(contrib, 6),
                }
            )
        return rows

    # ---- 索引持久化（可选，1.16M 文档重建很慢） -------------------------
    def save_index(self, path: str | Path) -> None:
        payload = {
            "format": "bm25_scratch_index_v1",
            "k1": self.k1,
            "b": self.b,
            "config": self.config.to_dict(),
            "config_fingerprint": self.config.fingerprint(),
            "doc_ids": self.doc_ids,
            "doc_len": self.doc_len,
            "avgdl": self.avgdl,
            "postings": self.postings,
            "df": self.df,
            "idf": self.idf,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load_index(cls, path: str | Path) -> "BM25Scratch":
        with open(path, "rb") as f:
            p = pickle.load(f)
        if p.get("format") != "bm25_scratch_index_v1":
            raise ValueError("unsupported index format")
        obj = cls.__new__(cls)
        obj.k1, obj.b = p["k1"], p["b"]
        obj.config = PreprocessConfig(**p["config"])
        obj.doc_ids = p["doc_ids"]
        obj.N = len(obj.doc_ids)
        obj.doc_len = p["doc_len"]
        obj.avgdl = p["avgdl"]
        obj.postings = p["postings"]
        obj.df = p["df"]
        obj.idf = p["idf"]
        return obj

    # ---- 从 RETECO 官方 documents.jsonl 构建 -----------------------------
    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        *,
        id_key: str = "id",
        text_key: str = "content",
        k1: float = 0.9,
        b: float = 0.4,
        config: PreprocessConfig = DEFAULT_CONFIG,
        verbose: bool = False,
    ) -> "BM25Scratch":
        ids, texts = [], []
        with open(path, encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                rec = json.loads(line)
                if id_key not in rec or text_key not in rec:
                    raise ValueError(
                        f"{path}:{line_no}: expected keys {id_key!r}/{text_key!r}, "
                        f"got {sorted(rec)}"
                    )
                ids.append(rec[id_key])
                texts.append(rec[text_key])
        return cls(ids, texts, k1=k1, b=b, config=config, verbose=verbose)


# ---------------------------------------------------------------------------
# 独立朴素实现：不查倒排索引，直接按定义算。用于验证优化版公式没有被写错。
# ---------------------------------------------------------------------------
def _naive_score(
    q_terms: Sequence[str],
    doc_tokens: Sequence[str],
    idf: Dict[str, float],
    avgdl: float,
    k1: float,
    b: float,
) -> float:
    tf = Counter(doc_tokens)
    dl = len(doc_tokens)
    norm = k1 * (1.0 - b + b * dl / (avgdl or 1.0))
    total = 0.0
    for term in q_terms:
        f = tf.get(term, 0)
        if f:
            total += idf.get(term, 0.0) * (f * (k1 + 1.0)) / (f + norm)
    return total


def self_test(verbose: bool = True) -> bool:
    """公式 + 倒排索引的一致性自检，不依赖任何第三方库。"""
    texts = [
        "In 2023 BRC-20 ordinals caused a jump in transactions per block on bitcoin",
        "In 2017 segwit changed bitcoin transactions per block and block size",
        "Gardening tips for spring planting in a small backyard",
        "bitcoin 2023 2023 2023 transactions per block",
    ]
    ids = [f"doc_{i}" for i in range(len(texts))]
    cfg = ALIGN_CONFIG  # 自检时不去停用词，便于数字精确核对
    model = BM25Scratch(ids, texts, config=cfg)
    queries = [
        "why was there a jump in transactions per block in 2023",
        "bitcoin 2023",
        "segwit 2017 block size",
    ]
    max_err = 0.0
    for q in queries:
        q_terms = tokenize(q, cfg)
        for i, text in enumerate(texts):
            expected = _naive_score(q_terms, tokenize(text, cfg), model.idf,
                                    model.avgdl, model.k1, model.b)
            got = model._score_terms(q_terms, i)
            max_err = max(max_err, abs(expected - got))
    ok = max_err < 1e-12

    # 手工可核的硬断言：IDF 非负、同词重复出现在 query 会累加、年份只是普通 token
    assert all(v >= 0 for v in model.idf.values()), "IDF must be non-negative"
    assert "2023" in model.idf, "year token must be kept as an ordinary token"
    assert model.search("2023 2023", top_k=1)[0][0] == "doc_3", \
        "repeated query term should accumulate and rank doc_3 first"
    assert all(s >= 0 for _, s in model.search(queries[0], top_k=10))

    if verbose:
        print(f"[self_test] inverted-index vs naive formula max_abs_err = {max_err:.3e}")
        print(f"[self_test] N={model.N} vocab={len(model.idf)} avgdl={model.avgdl:.3f}")
        print("[self_test] sample ranking for query '... in 2023':")
        for doc_id, score in model.search(queries[0], top_k=4):
            print(f"    {doc_id:8s} {score:.6f}")
        print("[self_test] PASS" if ok else "[self_test] FAIL")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description="手写 BM25 自检 / 单文件检索 demo")
    ap.add_argument("--corpus", help="RETECO documents.jsonl（{id, content}）")
    ap.add_argument("--query", help="单条查询")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--k1", type=float, default=0.9)
    ap.add_argument("--b", type=float, default=0.4)
    ap.add_argument("--no-stopwords", action="store_true")
    ap.add_argument("--explain", help="对指定 doc_id 打印逐词打分分解")
    args = ap.parse_args()

    if not self_test():
        sys.exit(1)
    if not args.corpus:
        return
    cfg = ALIGN_CONFIG if args.no_stopwords else DEFAULT_CONFIG
    model = BM25Scratch.from_jsonl(args.corpus, k1=args.k1, b=args.b,
                                   config=cfg, verbose=True)
    if args.query:
        for rank, (doc_id, score) in enumerate(model.search(args.query, args.top_k), 1):
            print(f"{rank:3d}  {score:.6f}  {doc_id}")
    if args.explain:
        print(json.dumps(model.explain(args.query or "", args.explain),
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
