#!/usr/bin/env python3
"""GloVe 100d + 平均池化 + 余弦相似度的 Track 1a 全库检索。

只读取 query 与 document content；qrels 仅由 score.py 在检索结束后读取。
输出 TREC 六列 run，score 使用严格递减的 rank 派生值，避免同分截断。
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np

from preprocess import load_stopwords, tokenize

DOMAINS = [
    "bitcoin", "cardano", "economics", "genealogy", "history", "hsm", "iota",
    "law", "monero", "politics", "quant", "travel", "workplace",
]
SPLITS = ("train", "dev")


def load_glove(path: str | Path, dim: int) -> dict[str, np.ndarray]:
    opener = gzip.open if str(path).endswith(".gz") else open
    vectors: dict[str, np.ndarray] = {}
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            parts = line.rstrip().split(" ")
            if len(parts) != dim + 1:
                raise ValueError(f"GloVe line {line_no}: expected {dim + 1} fields, got {len(parts)}")
            vectors[parts[0]] = np.asarray(parts[1:], dtype=np.float32)
    if not vectors:
        raise ValueError("empty GloVe vocabulary")
    return vectors


def read_examples(path: Path) -> list[tuple[str, str]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                obj = json.loads(line)
                rows.append((str(obj["id"]), str(obj["query"])))
    return rows


def encode_query(text: str, stopwords: frozenset[str], glove: dict[str, np.ndarray]) -> np.ndarray:
    tokens = [tok for tok in tokenize(text, stopwords) if tok in glove]
    if not tokens:
        return np.zeros(100, dtype=np.float32)
    return np.mean(np.stack([glove[tok] for tok in tokens]), axis=0).astype(np.float32)


def encode_queries(path: Path, stopwords: frozenset[str], glove: dict[str, np.ndarray]):
    examples = read_examples(path)
    qids = [qid for qid, _ in examples]
    matrix = np.stack([encode_query(query, stopwords, glove) for _, query in examples])
    return qids, matrix


def document_pass(documents_path: Path, stopwords: frozenset[str], glove: dict[str, np.ndarray]):
    """第一遍：原文顺序的 docid、平均池化向量、文档频率。"""
    ids: list[str] = []
    vectors: list[np.ndarray] = []
    df: Counter[str] = Counter()
    token_count = 0
    oov_token_count = 0
    empty_docs = 0
    with documents_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            obj = json.loads(line)
            doc_id = str(obj["id"])
            tokens = tokenize(str(obj["content"]), stopwords)
            ids.append(doc_id)
            token_count += len(tokens)
            df.update(set(tokens))
            known = [tok for tok in tokens if tok in glove]
            oov_token_count += len(tokens) - len(known)
            if known:
                vectors.append(np.mean(np.stack([glove[tok] for tok in known]), axis=0).astype(np.float32))
            else:
                empty_docs += 1
                vectors.append(np.zeros(100, dtype=np.float32))
    return ids, np.stack(vectors), df, {
        "token_count_after_preprocessing": token_count,
        "oov_token_count": oov_token_count,
        "oov_token_rate": oov_token_count / max(token_count, 1),
        "zero_vector_documents": empty_docs,
    }


def idf_weighted_document_pass(
    documents_path: Path,
    stopwords: frozenset[str],
    glove: dict[str, np.ndarray],
    expected_ids: list[str],
    df: Counter[str],
):
    """第二遍：仅用于受控消融，其他设置与主实验完全一致。"""
    n_docs = len(expected_ids)
    idf = {tok: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0 for tok, freq in df.items()}
    matrix = np.zeros((n_docs, 100), dtype=np.float32)
    with documents_path.open(encoding="utf-8") as handle:
        idx = 0
        for line in handle:
            if not line.strip():
                continue
            obj = json.loads(line)
            if str(obj["id"]) != expected_ids[idx]:
                raise ValueError("document order changed between passes")
            counts = Counter(tok for tok in tokenize(str(obj["content"]), stopwords) if tok in glove)
            if counts:
                toks = list(counts)
                weights = np.asarray([counts[tok] * idf[tok] for tok in toks], dtype=np.float32)
                emb = np.stack([glove[tok] for tok in toks])
                matrix[idx] = (emb * weights[:, None]).sum(axis=0) / weights.sum()
            idx += 1
    if idx != n_docs:
        raise ValueError("document count changed between passes")
    return matrix


def normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def write_run(
    path: Path,
    qids: list[str],
    doc_ids: list[str],
    query_vectors: np.ndarray,
    document_vectors: np.ndarray,
    topk: int,
    tag: str,
    raw_path: Path,
):
    query_vectors = normalize(query_vectors)
    document_vectors = normalize(document_vectors)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as out, raw_path.open("w", encoding="utf-8", newline="\n") as raw:
        for qid, qvec in zip(qids, query_vectors):
            scores = document_vectors @ qvec
            # 稳定排序：同分时保持官方语料原顺序，规则固定且可复现。
            order = np.argsort(-scores, kind="stable")[:topk]
            for rank, doc_idx in enumerate(order, 1):
                doc_id = doc_ids[int(doc_idx)]
                rank_score = float(topk - rank + 1)
                out.write(f"{qid} Q0 {doc_id} {rank} {rank_score:.10f} {tag}\n")
                raw.write(f"{qid}\t{rank}\t{doc_id}\t{float(scores[doc_idx]):.10f}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--glove", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pooling", choices=("mean", "idf_weighted"), default="mean")
    parser.add_argument("--topk", type=int, default=100)
    parser.add_argument("--domains", nargs="*", default=DOMAINS)
    args = parser.parse_args()

    started = time.time()
    stopwords = load_stopwords(Path(__file__).with_name("stopwords_en.txt"))
    glove = load_glove(args.glove, 100)
    args.output.mkdir(parents=True, exist_ok=True)
    tag = f"memberB_glove100_{args.pooling}"
    summary = {
        "method": tag,
        "data_root": str(args.data_root.resolve()),
        "glove": str(args.glove.resolve()),
        "dim": 100,
        "pooling": args.pooling,
        "similarity": "cosine",
        "topk": args.topk,
        "tie_break": "stable original corpus order",
        "run_score": "rank-derived strictly decreasing integer",
        "preprocessing": "html_unescape+strip_tags+lowercase+[a-z0-9]+ + fixed NLTK English stopwords; no stemming; no temporal features",
        "stopwords_sha256": __import__("hashlib").sha256(Path(__file__).with_name("stopwords_en.txt").read_bytes()).hexdigest(),
        "deterministic": True,
        "seed": 0,
        "domains": {},
    }
    for domain in args.domains:
        domain_started = time.time()
        domain_dir = args.data_root / "track1_tempo" / domain
        doc_ids, mean_vectors, df, doc_stats = document_pass(domain_dir / "documents.jsonl", stopwords, glove)
        if args.pooling == "idf_weighted":
            doc_vectors = idf_weighted_document_pass(domain_dir / "documents.jsonl", stopwords, glove, doc_ids, df)
        else:
            doc_vectors = mean_vectors
        domain_summary = {"documents": len(doc_ids), **doc_stats, "splits": {}}
        for split in SPLITS:
            qids, query_vectors = encode_queries(domain_dir / f"examples_{split}.jsonl", stopwords, glove)
            run_dir = args.output / "trec" / domain
            run_dir.mkdir(parents=True, exist_ok=True)
            write_run(
                run_dir / f"run_1a_{split}.trec", qids, doc_ids, query_vectors, doc_vectors,
                args.topk, tag, args.output / "diagnostics" / domain / f"raw_top100_{split}.tsv",
            )
            domain_summary["splits"][split] = {"queries": len(qids)}
        domain_summary["wall_seconds"] = time.time() - domain_started
        summary["domains"][domain] = domain_summary
        print(json.dumps({"domain": domain, **domain_summary}, ensure_ascii=False), flush=True)
    summary["wall_seconds"] = time.time() - started
    (args.output / "retrieval_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE {args.output} wall_seconds={summary['wall_seconds']:.3f}", flush=True)


if __name__ == "__main__":
    main()
