#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
组员 A 主程序：从零 BM25 -> 官方格式 TREC run 文件（Track 1a）

输入（RETECO 数据 v1.1 官方布局，hf download 后的目录）：
    <data>/track1_tempo/<domain>/documents.jsonl        {"id": ..., "content": ...}
    <data>/track1_tempo/<domain>/examples_<split>.jsonl {"id": ..., "query": ...}

输出（与官方 score_runs.py --runs 完全兼容）：
    <out>/track1_tempo/<domain>/run_1a_<split>.trec
    六列：qid  Q0  docid  rank  score  tag     （tab 分隔）

    qid 直接取 examples 的 `id`；docid 直接取 documents 的 `id`。
    score 为 BM25 原始分数（保留 6 位小数，与官方 bm25_baseline.py 一致）；
    rank 从 1 递增且 topic 内唯一；排序 score 降序、平局 docid 降序。
    **不使用 doc_id 作为特征**（官方红线），doc_id 只作输出标识符。

示例：
    # 单域冒烟测试
    python run_bm25.py --data ../../reteco_data --out ../../my_runs \
        --domains iota --split dev --max-docs 5000 --score
    # 全 13 域正式跑
    python run_bm25.py --data ../../reteco_data --out ../../my_runs \
        --split dev --score --md-out results/score_dev.md
    # 交给基线组 / 官方 scorer 出权威分数
    python score_runs.py --data ../../reteco_data --runs ../../my_runs \
        --subtrack 1a --split dev

注意：本程序**不含任何时间逻辑**，输出的是纯词袋对照组。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Dict, List, Tuple

from bm25_scratch import BM25Scratch
from preprocess import ALIGN_CONFIG, DEFAULT_CONFIG, PreprocessConfig, save_config

TRACK1_DOMAINS = [
    "bitcoin", "cardano", "economics", "genealogy", "history", "hsm",
    "iota", "law", "monero", "politics", "quant", "travel", "workplace",
]
OFFICIAL_SPLIT_SEED = 20270101  # 官方 split_manifest.json 的种子；BM25 本身无随机性


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> List[dict]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            out.append(rec)
            if line_no % 100000 == 0:
                print(f"  ... read {line_no} lines", file=sys.stderr)
    return out


def write_trec_run(path: Path, rows: List[Tuple[str, List[Tuple[str, float]]]],
                   tag: str) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for qid, ranked in rows:
            for rank, (docid, score) in enumerate(ranked, 1):
                f.write(f"{qid}\tQ0\t{docid}\t{rank}\t{score:.6f}\t{tag}\n")
                n += 1
    return n


def dependency_versions() -> Dict[str, str]:
    out = {}
    for dist, label in (
        ("numpy", "numpy"),
        ("pytrec_eval-terrier", "pytrec_eval"),
        ("pytrec_eval", "pytrec_eval"),
        ("rank_bm25", "rank_bm25"),
        ("datasets", "datasets"),
    ):
        try:
            out[label] = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def process_domain(data_root: Path, out_root: Path, domain: str, split: str,
                   args: argparse.Namespace, config: PreprocessConfig) -> dict:
    folder = data_root / "track1_tempo" / domain
    corpus_path = folder / "documents.jsonl"
    queries_path = folder / f"examples_{split}.jsonl"
    for p in (corpus_path, queries_path):
        if not p.is_file():
            raise FileNotFoundError(f"missing required file: {p}")

    t0 = time.time()
    if args.max_docs and args.max_docs > 0:
        # 冒烟测试：只读前 N 篇文档（会改变 N/IDF，仅用于验证链路，不产出正式分数）
        ids, texts = [], []
        with corpus_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                ids.append(rec["id"])
                texts.append(rec["content"])
                if len(ids) >= args.max_docs:
                    break
        model = BM25Scratch(ids, texts, k1=args.k1, b=args.b,
                            config=config, verbose=True)
    else:
        model = BM25Scratch.from_jsonl(corpus_path, k1=args.k1, b=args.b,
                                       config=config, verbose=True)

    queries = read_jsonl(queries_path)
    ids_desc = sorted(model.doc_ids, reverse=True)   # 0 分补齐时按 docid 降序
    rows: List[Tuple[str, List[Tuple[str, float]]]] = []
    for rec in queries:
        qid, query = rec["id"], rec.get("query", "")
        ranked = model.search(query, args.top_k)
        if len(ranked) < args.top_k:
            # 与官方纯 Python starter 对齐：不足 top_k 时用 0 分文档补齐，
            # 避免"该 topic 完全无结果"被 scorer 记 0。
            seen = {d for d, _ in ranked}
            need = args.top_k - len(ranked)
            extras = (d for d in ids_desc if d not in seen)
            ranked = ranked + [(d, 0.0) for d in islice(extras, need)]
        rows.append((qid, ranked))

    run_path = out_root / "track1_tempo" / domain / f"run_1a_{split}.trec"
    lines = write_trec_run(run_path, rows, args.tag)

    if args.cache_dir:
        cache = Path(args.cache_dir) / f"{domain}_{split}_bm25.idx"
        cache.parent.mkdir(parents=True, exist_ok=True)
        model.save_index(cache)

    return {
        "domain": domain,
        "corpus": str(corpus_path),
        "corpus_sha256": None if args.no_hash else sha256_file(corpus_path),
        "queries": str(queries_path),
        "n_docs": model.N,
        "n_queries": len(queries),
        "avgdl": round(model.avgdl, 4),
        "vocab": len(model.idf),
        "run": str(run_path),
        "run_lines": lines,
        "top_k": args.top_k,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="从零 BM25 -> RETECO Track 1a TREC run")
    ap.add_argument("--data", required=True, type=Path, help="RETECO release 根目录")
    ap.add_argument("--out", required=True, type=Path, help="run 输出根目录")
    ap.add_argument("--split", default="dev", choices=("train", "dev"))
    ap.add_argument("--domains", nargs="+", default=None,
                    help=f"默认全 13 域；可选：{' '.join(TRACK1_DOMAINS)}")
    ap.add_argument("--top-k", type=int, default=1000, help="官方 cut=1000")
    ap.add_argument("--k1", type=float, default=0.9)
    ap.add_argument("--b", type=float, default=0.4)
    ap.add_argument("--tag", default="bm25_scratch")
    ap.add_argument("--no-stopwords", action="store_true",
                    help="对齐档：关掉停用词过滤，用于与库实现核对公式")
    ap.add_argument("--whitespace", action="store_true", help="使用空格+标点切分档")
    ap.add_argument("--config", type=Path, help="从 json 读入预处理配置（覆盖上面两个开关）")
    ap.add_argument("--max-docs", type=int, default=0, help="只索引前 N 篇（冒烟测试）")
    ap.add_argument("--cache-dir", help="可选：把倒排索引 pickle 缓存到该目录")
    ap.add_argument("--no-hash", action="store_true", help="跳过 corpus sha256（大文件可省时间）")
    ap.add_argument("--manifest", type=Path, help="manifest 输出路径")
    ap.add_argument("--score", action="store_true", help="跑完直接调用内置评测算 nDCG@10")
    ap.add_argument("--md-out", type=Path, help="--score 时把结果表写成 markdown")
    ap.add_argument("--official-score-runs", help="官方 score_runs.py 路径（作为权威分数）")
    args = ap.parse_args()

    if not args.data.is_dir():
        ap.error(f"--data directory not found: {args.data}\n"
                 f"请先 `hf download DataScience-UIBK/RETECO-SemEval2027 "
                 f"--repo-type dataset --local-dir reteco_data`；"
                 f"仅想验证链路请运行 python demo.py")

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

    print(f"[config] {json.dumps(config.to_dict(), ensure_ascii=False)} "
          f"fingerprint={config.fingerprint()}", file=sys.stderr)
    print(f"[run] split={args.split} domains={len(domains)} k1={args.k1} b={args.b} "
          f"top_k={args.top_k}", file=sys.stderr)

    per_domain = []
    for domain in domains:
        info = process_domain(args.data, args.out, domain, args.split, args, config)
        per_domain.append(info)
        print(f"[done] {domain:12s} docs={info['n_docs']:>8} "
              f"queries={info['n_queries']:>4} lines={info['run_lines']:>7} "
              f"{info['elapsed_sec']}s", file=sys.stderr)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "author": "组员A / inclass",
        "method": "BM25 from scratch (no IR library, no temporal features)",
        "command": " ".join(sys.argv),
        "seed": OFFICIAL_SPLIT_SEED,
        "seed_note": "官方 split_manifest.json 种子；BM25 为确定性算法，无随机性",
        "python": sys.version,
        "platform": platform.platform(),
        "dependencies": dependency_versions(),
        "preprocess": config.to_dict(),
        "preprocess_fingerprint": config.fingerprint(),
        "bm25": {"k1": args.k1, "b": args.b, "top_k": args.top_k,
                 "idf": "ln(1 + (N-df+0.5)/(df+0.5))"},
        "run_tag": args.tag,
        "split": args.split,
        "per_domain": per_domain,
    }
    manifest_path = args.manifest or (args.out / f"manifest_1a_{args.split}.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    save_config(config, manifest_path.with_name(f"config_1a_{args.split}.json"))
    print(f"[manifest] {manifest_path}", file=sys.stderr)

    if args.score:
        import evaluate
        result = evaluate.score_release(args.data, args.out, "1a", args.split,
                                        domains=None if not args.domains else domains)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        if args.md_out:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(evaluate.to_markdown(result), encoding="utf-8")
            print(f"[score] wrote {args.md_out}", file=sys.stderr)
        if args.official_score_runs:
            print("[note] 正式分数请用官方 scorer 复核：", file=sys.stderr)
            print(f"       python {args.official_score_runs} --data {args.data} "
                  f"--runs {args.out} --subtrack 1a --split {args.split}", file=sys.stderr)


if __name__ == "__main__":
    main()
