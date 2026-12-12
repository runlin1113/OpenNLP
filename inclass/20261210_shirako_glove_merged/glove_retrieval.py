#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""组员 B：GloVe 平均池化稠密检索（课内扩展对照组）

定位
----
与组员 A 的「从零 BM25」构成对照：两者使用**逐字节同源**的 preprocess.tokenize
与同一评测/输出口径，唯一差别是「词频打分」vs「预训练词向量平均池化」。
本模块**不含任何时间抽取、时间过滤、年份加权或重排序逻辑**——年份数字只是
被 tokenize 保留下来、随后因不在 GloVe 词表中而按普通 OOV 词丢弃。
这正好用来说明：两类基础检索都无法区分「主题词匹配但事件时间不符」的文档。

方法（课内 NLP 基础，不使用大模型 Embedding）
--------------------------------------------
1. 加载基础预训练词向量 GloVe（6B tokens, 400K vocab, 100d）。
2. 文档 / query 经统一 tokenize 后，每个 in-vocab 词取向量，做平均池化；
   全 OOV 文本得到零向量（余弦相似度恒为 0，自然排到末尾）。
3. 向量做 L2 归一化，余弦相似度 = 点积，按分数降序排序。
4. 输出官方 TREC 六列 run；tie-break 与 A 完全一致：
   先按 doc_id 降序、再按 score 降序做稳定排序。

工程实现
--------
文档向量用 scipy 稀疏矩阵分批计算（词频 CSR × 词向量矩阵 = 文档向量矩阵），
避免一次性为 4 亿 token 建 COO；每域的文档向量缓存到 --cache-dir，
dev / train 共用同一份，消融档另存，保证「同配置只算一次」。

依赖：numpy + scipy（venv 环境）；预处理与评测脚本与 A 目录逐字节同源。
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.metadata
import json
import pickle
import platform
import sys
import time
from array import array
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse

from preprocess import PreprocessConfig, tokenize

TRACK1_DOMAINS = [
    "bitcoin", "cardano", "economics", "genealogy", "history", "hsm",
    "iota", "law", "monero", "politics", "quant", "travel", "workplace",
]

HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path, limit: int = 0) -> List[dict]:
    out: List[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            out.append(json.loads(line))
            if limit and len(out) >= limit:
                break
    return out


def write_trec_run(path: Path,
                   rows: List[Tuple[str, List[Tuple[str, float]]]],
                   tag: str) -> int:
    """六列：qid Q0 docid rank score tag（与 A 的 run_bm25.py 逐行一致）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for qid, ranked in rows:
            for rank, (docid, score) in enumerate(ranked, 1):
                f.write(f"{qid}\tQ0\t{docid}\t{rank}\t{score:.6f}\t{tag}\n")
                n += 1
    return n


def dependency_versions() -> Dict[str, str]:
    out: Dict[str, str] = {}
    for dist in ("numpy", "scipy", "pytrec_eval-terrier", "pytrec_eval"):
        try:
            out[dist] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


# --------------------------------------------------------------------------- #
# GloVe 词向量
# --------------------------------------------------------------------------- #
def load_glove(path: Path, cache_dir: Optional[Path] = None
               ) -> Tuple[Dict[str, int], np.ndarray, dict]:
    """读 word2vec text 格式（.txt 或 .gz），返回 (小写词表, 向量矩阵, 元信息)。

    GloVe 6B 词表基本为小写；为与统一 tokenize 的小写输出严格对齐，
    这里额外建立「小写 -> 首次出现的向量行号」映射（不改动任何向量值）。
    """
    cache_file = None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"glove_{path.name}_{path.stat().st_size}.pkl"
        if cache_file.is_file():
            with cache_file.open("rb") as f:
                vocab, E, meta = pickle.load(f)
            meta["loaded_from_cache"] = True
            return vocab, E, meta

    opener = gzip.open if path.suffix == ".gz" else open
    t0 = time.time()
    vectors: List[np.ndarray] = []
    raw_vocab: Dict[str, int] = {}
    dim: Optional[int] = None
    n_header = 0
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        first = f.readline()
        parts = first.rstrip("\r\n").split()
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            n_header = 1
            dim = int(parts[1])
        else:
            # 无 header：把首行当作数据行
            f = _prepend_line(first, f)
        for line in f:
            word, _, vec_str = line.rstrip("\r\n").partition(" ")
            if not word or not vec_str:
                continue
            vec = np.fromstring(vec_str, sep=" ", dtype=np.float32)
            if dim is None:
                dim = int(vec.size)
            if vec.size != dim:
                continue
            raw_vocab.setdefault(word, len(vectors))
            vectors.append(vec)

    E = np.vstack(vectors).astype(np.float32)
    # 小写映射：保留首次出现的行号，绝不平均/合并，保证可复现
    vocab: Dict[str, int] = {}
    n_collisions = 0
    for w, i in raw_vocab.items():
        lw = w.lower()
        if lw in vocab:
            n_collisions += 1
            continue
        vocab[lw] = i

    meta = {
        "glove_file": str(path),
        "glove_sha256": sha256_file(path),
        "glove_bytes": path.stat().st_size,
        "header_lines": n_header,
        "raw_vocab": len(raw_vocab),
        "lowercase_vocab": len(vocab),
        "lowercase_collisions_skipped": n_collisions,
        "dim": int(E.shape[1]),
        "load_seconds": round(time.time() - t0, 2),
        "loaded_from_cache": False,
    }
    if cache_file:
        with cache_file.open("wb") as f:
            pickle.dump((vocab, E, meta), f, protocol=4)
    return vocab, E, meta


def _prepend_line(first: str, f: Iterable[str]):
    yield first
    for line in f:
        yield line


# --------------------------------------------------------------------------- #
# 平均池化
# --------------------------------------------------------------------------- #
def _domain_idf(corpus_path: Path,
                vocab: Dict[str, int],
                E: np.ndarray,
                config: PreprocessConfig,
                max_docs: int = 0) -> np.ndarray:
    """全域文档频率 -> IDF 向量（消融档专用；与组员 B 的公式一致）。

    只统计出现在词表里的 token，且每篇文档对同一个词只计一次。
    不引入时间特征：年份数字仍是普通 OOV / 普通 token。
    """
    df = np.zeros(E.shape[0], dtype=np.float64)
    n_docs = 0
    with corpus_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            js = {vocab[t] for t in tokenize(rec.get("content", ""), config) if t in vocab}
            for j in js:
                df[j] += 1.0
            n_docs += 1
            if max_docs and n_docs >= max_docs:
                break
    return (np.log((n_docs + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)


def vectorize_docs(corpus_path: Path,
                   vocab: Dict[str, int],
                   E: np.ndarray,
                   config: PreprocessConfig,
                   batch_docs: int = 10000,
                   max_docs: int = 0,
                   cache_dir: Optional[Path] = None,
                   pooling: str = "mean",
                   cache_tag: str = "",
                   verbose: bool = True) -> Tuple[np.ndarray, List[str], dict]:
    """把整个语料变成 (N, dim) 的 L2 归一化文档向量，并缓存。

    稀疏 CSR 的每一行为「文档 × 词表」的词频；X @ E 即所有词向量之和。
    再除以 in-vocab 词数 = 平均池化。全 OOV 文档保持零向量。
    """
    cache_file = None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = (f"{corpus_path.parent.name}_{config.fingerprint()}_"
               f"{pooling}_{E.shape[0]}x{E.shape[1]}_{max_docs}_{cache_tag}")
        cache_file = cache_dir / f"docs_{key}.pkl"
        if cache_file.is_file():
            with cache_file.open("rb") as f:
                D, doc_ids, meta = pickle.load(f)
            meta["loaded_from_cache"] = True
            return D, doc_ids, meta

    idf_vec = _domain_idf(corpus_path, vocab, E, config, max_docs) \
        if pooling == "idf" else None

    t0 = time.time()
    dim = E.shape[1]
    n_vocab = E.shape[0]
    chunks: List[np.ndarray] = []
    all_ids: List[str] = []
    rows_buf = array("i")
    cols_buf = array("i")
    n_total_docs = 0
    n_tokens = 0
    n_oov = 0
    n_all_oov_docs = 0

    def pool_batch(rows_buf: array, cols_buf: array, n_batch: int) -> np.ndarray:
        """一批文档的稀疏词频矩阵 -> 归一化文档向量。

        np.array(...) 生成可写副本：scipy 的 sum_duplicates 需要对索引排序，
        只读的 frombuffer 视图在部分版本上会报错。
        """
        rows = np.array(rows_buf, dtype=np.int32)
        cols = np.array(cols_buf, dtype=np.int32)
        X = sparse.coo_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)),
            shape=(n_batch, n_vocab)).tocsr()
        if pooling == "mean":
            counts = np.asarray(X.sum(axis=1)).ravel()
            D_chunk = (X @ E) / np.maximum(counts, 1.0)[:, None]
        elif pooling == "max":
            # max 池化需逐文档取逐维最大值（仅在消融档启用，速度较慢）
            D_chunk = np.zeros((n_batch, dim), dtype=np.float32)
            for r in range(n_batch):
                lo, hi = X.indptr[r], X.indptr[r + 1]
                if lo < hi:
                    D_chunk[r] = E[X.indices[lo:hi]].max(axis=0)
        elif pooling == "idf":
            # IDF 加权平均池化：X.data 是词频，X.indices 是词表行号
            w = (X.data * idf_vec[X.indices]).astype(np.float32)
            Xw = sparse.csr_matrix((w, X.indices.copy(), X.indptr.copy()),
                                   shape=X.shape)
            wsum = np.asarray(Xw.sum(axis=1)).ravel()
            D_chunk = (Xw @ E) / np.maximum(wsum, 1.0)[:, None]
        else:
            raise ValueError(f"unknown pooling: {pooling}")
        norms = np.linalg.norm(D_chunk, axis=1, keepdims=True)
        D_chunk /= np.maximum(norms, 1e-12)
        return D_chunk.astype(np.float32)

    # 逐文档读取；批内行号 r 单独维护
    batch_ids: List[str] = []
    with corpus_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            toks = tokenize(rec.get("content", ""), config)
            r = len(batch_ids)
            hit = 0
            for t in toks:
                j = vocab.get(t)
                if j is None:
                    n_oov += 1
                    continue
                rows_buf.append(r)
                cols_buf.append(j)
                n_tokens += 1
                hit += 1
            if hit == 0:
                n_all_oov_docs += 1
            batch_ids.append(rec["id"])
            n_total_docs += 1
            if len(batch_ids) >= batch_docs:
                chunks.append(pool_batch(rows_buf, cols_buf, len(batch_ids)))
                all_ids.extend(batch_ids)
                batch_ids = []
                rows_buf = array("i")
                cols_buf = array("i")
                if verbose and n_total_docs % 50000 == 0:
                    print(f"  ... vectorized {n_total_docs} docs", file=sys.stderr)
            if max_docs and n_total_docs >= max_docs:
                break

    if batch_ids:
        chunks.append(pool_batch(rows_buf, cols_buf, len(batch_ids)))
        all_ids.extend(batch_ids)

    D = np.vstack(chunks).astype(np.float32) if chunks else np.zeros((0, dim), np.float32)
    meta = {
        "n_docs": len(all_ids),
        "n_in_vocab_tokens": n_tokens,
        "n_oov_tokens": n_oov,
        "oov_rate": round(n_oov / max(n_tokens + n_oov, 1), 6),
        "n_all_oov_docs": n_all_oov_docs,
        "pooling": pooling,
        "config_fingerprint": config.fingerprint(),
        "elapsed_sec": round(time.time() - t0, 2),
        "loaded_from_cache": False,
        "batch_docs": batch_docs,
    }
    if cache_file:
        with cache_file.open("wb") as f:
            pickle.dump((D, all_ids, meta), f, protocol=4)
    return D, all_ids, meta


def vectorize_queries(queries: Sequence[dict],
                      vocab: Dict[str, int],
                      E: np.ndarray,
                      config: PreprocessConfig,
                      pooling: str = "mean") -> Tuple[np.ndarray, dict]:
    dim = E.shape[1]
    Q = np.zeros((len(queries), dim), dtype=np.float32)
    n_tok, n_oov, n_all_oov = 0, 0, 0
    for i, rec in enumerate(queries):
        toks = tokenize(rec.get("query", ""), config)
        idxs = []
        for t in toks:
            j = vocab.get(t)
            if j is None:
                n_oov += 1
            else:
                idxs.append(j)
                n_tok += 1
        if not idxs:
            n_all_oov += 1
            continue
        V = E[idxs]
        v = V.mean(axis=0) if pooling in ("mean", "idf") else V.max(axis=0)
        Q[i] = v / max(float(np.linalg.norm(v)), 1e-12)
    return Q, {
        "n_queries": len(queries),
        "n_in_vocab_tokens": n_tok,
        "n_oov_tokens": n_oov,
        "oov_rate": round(n_oov / max(n_tok + n_oov, 1), 6),
        "n_all_oov_queries": n_all_oov,
    }


# --------------------------------------------------------------------------- #
# 检索
# --------------------------------------------------------------------------- #
def search(Q: np.ndarray, D: np.ndarray, doc_ids: List[str],
           qids: List[str], top_k: int = 1000,
           batch_queries: int = 64) -> List[Tuple[str, List[Tuple[str, float]]]]:
    """余弦相似度 = 归一化向量点积；score 降序、平局 doc_id 降序（与 A 一致）。"""
    n_docs = len(doc_ids)
    rows: List[Tuple[str, List[Tuple[str, float]]]] = []
    ids_desc = sorted(doc_ids, reverse=True)
    k = min(top_k, n_docs)
    for start in range(0, Q.shape[0], batch_queries):
        qb = Q[start:start + batch_queries]
        S = qb @ D.T                      # (bq, N) float32，余弦相似度
        for bi in range(S.shape[0]):
            scores = S[bi]
            if k >= n_docs:
                cand = np.arange(n_docs)
            else:
                cand = np.argpartition(scores, n_docs - k)[-k:]
            pairs = [(doc_ids[j], float(scores[j])) for j in cand]
            if len(pairs) < top_k:
                seen = {d for d, _ in pairs}
                extras = [(d, -2.0) for d in ids_desc if d not in seen]
                pairs.extend(extras[:top_k - len(pairs)])
            # 稳定排序：先 doc_id 降序，再 score 降序 -> 同分保持 doc_id 降序
            pairs.sort(key=lambda x: x[0], reverse=True)
            pairs.sort(key=lambda x: x[1], reverse=True)
            rows.append((qids[start + bi], pairs[:top_k]))
    return rows


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def process_domain(data_root: Path, out_root: Path, domain: str, split: str,
                   args: argparse.Namespace, config: PreprocessConfig,
                   vocab: Dict[str, int], E: np.ndarray,
                   glove_tag: str = "") -> dict:
    folder = data_root / "track1_tempo" / domain
    corpus_path = folder / "documents.jsonl"
    queries_path = folder / f"examples_{split}.jsonl"
    for p in (corpus_path, queries_path):
        if not p.is_file():
            raise FileNotFoundError(f"missing required file: {p}")

    t0 = time.time()
    D, doc_ids, dmeta = vectorize_docs(
        corpus_path, vocab, E, config,
        batch_docs=args.batch_docs, max_docs=args.max_docs,
        cache_dir=args.cache_dir, pooling=args.pooling,
        cache_tag=glove_tag, verbose=True)
    queries = read_jsonl(queries_path)
    Q, qmeta = vectorize_queries(queries, vocab, E, config, pooling=args.pooling)
    qids = [str(rec["id"]) for rec in queries]
    rows = search(Q, D, doc_ids, qids, top_k=args.top_k,
                  batch_queries=args.batch_queries)

    run_path = out_root / "track1_tempo" / domain / f"run_1a_{split}.trec"
    lines = write_trec_run(run_path, rows, args.tag)
    return {
        "domain": domain,
        "split": split,
        "corpus": str(corpus_path),
        "corpus_sha256": None if args.no_hash else sha256_file(corpus_path),
        "queries_file": str(queries_path),
        "n_docs": dmeta["n_docs"],
        "n_queries": qmeta["n_queries"],
        "doc_oov_rate": dmeta["oov_rate"],
        "query_oov_rate": qmeta["oov_rate"],
        "n_all_oov_docs": dmeta["n_all_oov_docs"],
        "n_all_oov_queries": qmeta["n_all_oov_queries"],
        "docs_vectorized_sec": dmeta["elapsed_sec"],
        "docs_from_cache": dmeta["loaded_from_cache"],
        "run": str(run_path),
        "run_lines": lines,
        "top_k": args.top_k,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="GloVe 平均池化稠密检索 -> RETECO Track 1a TREC run")
    ap.add_argument("--glove", required=True, type=Path,
                    help="GloVe word2vec text 文件（.txt 或 .gz）")
    ap.add_argument("--data", required=True, type=Path, help="RETECO release 根目录")
    ap.add_argument("--out", required=True, type=Path, help="run 输出根目录")
    ap.add_argument("--split", default="dev", choices=("train", "dev"))
    ap.add_argument("--domains", nargs="+", default=None,
                    help=f"默认全 13 域；可选：{' '.join(TRACK1_DOMAINS)}")
    ap.add_argument("--top-k", type=int, default=1000, help="官方 cut=1000")
    ap.add_argument("--tag", default="glove_meanpool")
    ap.add_argument("--pooling", default="mean", choices=("mean", "max", "idf"),
                    help="消融用：平均池化 / 最大池化 / IDF 加权平均池化（组件级）")
    ap.add_argument("--no-stopwords", action="store_true",
                    help="消融档：关掉停用词过滤（与组员 A 的消融同一控制变量）")
    ap.add_argument("--whitespace", action="store_true", help="使用空格+标点切分档")
    ap.add_argument("--config", type=Path, help="从 json 读入预处理配置")
    ap.add_argument("--cache-dir", type=Path,
                    help="缓存 GloVe 词表与每域文档向量（强烈建议，dev/train 复用）")
    ap.add_argument("--batch-docs", type=int, default=10000)
    ap.add_argument("--batch-queries", type=int, default=64)
    ap.add_argument("--max-docs", type=int, default=0, help="只索引前 N 篇（冒烟测试）")
    ap.add_argument("--no-hash", action="store_true", help="跳过 corpus sha256")
    ap.add_argument("--manifest", type=Path, help="manifest 输出路径")
    args = ap.parse_args()

    if not args.glove.is_file():
        ap.error(f"--glove file not found: {args.glove}")
    if not args.data.is_dir():
        ap.error(f"--data directory not found: {args.data}")

    if args.config:
        config = PreprocessConfig(**json.loads(args.config.read_text(encoding="utf-8")))
    else:
        config = PreprocessConfig(
            remove_stopwords=not args.no_stopwords,
            token_pattern="whitespace" if args.whitespace else "alnum",
        )
    domains = args.domains or TRACK1_DOMAINS
    unknown = [d for d in domains if d not in TRACK1_DOMAINS]
    if unknown:
        ap.error(f"unknown Track 1 domains: {unknown}")

    vocab, E, gmeta = load_glove(args.glove, args.cache_dir)
    print(f"[config] {json.dumps(config.to_dict(), ensure_ascii=False)} "
          f"fingerprint={config.fingerprint()}", file=sys.stderr)
    print(f"[glove] dim={gmeta['dim']} vocab={gmeta['lowercase_vocab']} "
          f"sha256={gmeta['glove_sha256'][:16]} cache={gmeta['loaded_from_cache']}",
          file=sys.stderr)
    print(f"[run] split={args.split} domains={len(domains)} pooling={args.pooling} "
          f"top_k={args.top_k}", file=sys.stderr)

    per_domain = []
    for domain in domains:
        info = process_domain(args.data, args.out, domain, args.split,
                              args, config, vocab, E,
                              glove_tag=gmeta["glove_sha256"][:12])
        per_domain.append(info)
        print(f"[done] {domain:12s} docs={info['n_docs']:>8} "
              f"queries={info['n_queries']:>4} lines={info['run_lines']:>7} "
              f"docOOV={info['doc_oov_rate']:.3f} qOOV={info['query_oov_rate']:.3f} "
              f"cache={info['docs_from_cache']} {info['elapsed_sec']}s",
              file=sys.stderr)

    manifest = {
        "method": "glove_mean_pool_cosine",
        "task": "RETECO SemEval-2027 Track 1a (TEMPO)",
        "group_member": "B (shirako)",
        "split": args.split,
        "tag": args.tag,
        "pooling": args.pooling,
        "top_k": args.top_k,
        "preprocessing": {
            "module": "preprocess.py (逐字节同源于 inclass A 目录)",
            "preprocess_sha256": sha256_file(HERE / "preprocess.py"),
            "config": config.to_dict(),
            "fingerprint": config.fingerprint(),
        },
        "glove": gmeta,
        "temporal_logic": "NONE: 无任何时间抽取/过滤/年份加权/时序重排；"
                          "年份数字按普通 OOV 词处理",
        "randomness": "无随机性（确定性平均池化 + 稠密矩阵乘法），无需随机种子",
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "dependencies": dependency_versions(),
        },
        "per_domain": per_domain,
        "total_elapsed_sec": round(sum(x["elapsed_sec"] for x in per_domain), 2),
    }
    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")
        print(f"[manifest] {args.manifest}", file=sys.stderr)
    print(json.dumps({"split": args.split, "domains": len(per_domain),
                      "total_elapsed_sec": manifest["total_elapsed_sec"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
