#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""成员 B｜无标签首阶段召回入口（unlabeled retrieval entry point）。

对应 docs/member_guides/member_B_retrieval.md 交付物「无标签召回入口」。

设计约束（对应文档 §4.1 / §8 与 A 的 fallback.md）
--------------------------------------------------
* 正式推理路径只接受 query file、corpus documents、model checkpoint、
  index/embedding cache、runtime configuration 五类输入。
* **不读取** qrels、answer labels、guidance、steps 或 gold document names。
  本文件所有输入读取都经过 ``read_jsonl`` 且受 ``ALLOWED_INPUT_BASENAMES``
  白名单约束；不存在任何按 qrels 文件名拼路径的代码。
* 训练/开发阶段可以用 qrels 评分，但那是 D 的评分脚本，与本入口物理分离。
* 不把文档 ID 字符串当特征；ID 只用于连接、去重和合法性校验。
* 每域输出 ``run_1a_<split>.trec``，每题恰好 top_k=100 行，六列 TREC。

后端
----
``--backend bm25``     独立 BM25 备用召回（已验证的课内从零实现，
                       ``bm25_scratch.py`` + ``preprocess.py``），零 GPU 依赖，
                       可在首阶段神经模型/索引不可用时按 A 的切换条件启用。
``--backend reasonir`` 正式 ReasonIR q512/d512 首阶段。需要 ``--model`` 与
                       ``--index``；本环境没有 8B 模型与向量索引时不猜测、
                       不伪造结果，而是清晰报错并写入运行日志的未运行项。

用法
----
    python retrieve.py --data <.../track1_tempo> --split dev \
        --output <.../candidates> --backend bm25 --top-k 100 \
        --config retrieve_config.json --domains iota

    python retrieve.py --data <.../track1_tempo> --split dev \
        --output <.../candidates> --backend bm25 --config retrieve_config.json

恢复：已产出且通过审计的域默认跳过；``--force`` 才重算，并在 recovery.log
记录原因。每域独立落盘，失败只影响该域，重跑只补未完成域。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DOMAINS = "bitcoin cardano economics genealogy history hsm iota law monero politics quant travel workplace".split()
# 推理路径允许读取的文件名模板。qrels/answer/guidance/steps/gold 一律不在其中。
ALLOWED_INPUT_BASENAMES = ("documents.jsonl", "examples_{split}.jsonl")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path, key: str):
    """受白名单约束的 jsonl 读取；只取 id 与指定字段。"""
    if path.name not in {t.format(split=os.environ.get("RETECO_SPLIT", "dev")) for t in ALLOWED_INPUT_BASENAMES}:
        raise ValueError(f"input not allowed in unlabeled inference path: {path.name}")
    out, seen = {}, set()
    with path.open(encoding="utf8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            o = json.loads(line)
            did = str(o["id"])
            if did in seen:
                raise ValueError(f"duplicate id {did} at {path}:{lineno}")
            seen.add(did)
            out[did] = o[key]
    return out


def load_inputs(folder: Path, split: str, backend: str):
    """返回 (queries, doc_ids, doc_texts)。只读两类白名单文件。"""
    docs_path = folder / "documents.jsonl"
    q_path = folder / f"examples_{split}.jsonl"
    for p in (docs_path, q_path):
        if not p.is_file():
            raise FileNotFoundError(f"missing required input: {p}")
    queries = read_jsonl(q_path, "query")
    docs = read_jsonl(docs_path, "content")
    if not queries:
        raise ValueError(f"no queries in {q_path}")
    if not docs:
        raise ValueError(f"no documents in {docs_path}")
    return queries, list(docs), [docs[d] for d in docs]


def ranked_candidates(queries, doc_ids, doc_texts, cfg: dict, log: dict):
    """按后端生成每查询 top_k 个 (doc_id, score)，score 降序、同分 doc_id 降序。"""
    backend = cfg["backend"]
    top_k = int(cfg["top_k"])
    if backend == "bm25":
        from bm25_scratch import BM25Scratch
        from preprocess import DEFAULT_CONFIG
        t0 = time.perf_counter()
        engine = BM25Scratch(doc_ids, doc_texts, k1=cfg.get("k1", 0.9), b=cfg.get("b", 0.4),
                             config=DEFAULT_CONFIG)
        log["index_seconds"] = round(time.perf_counter() - t0, 3)
        log["indexed_documents"] = engine.N
        log["avgdl"] = round(engine.avgdl, 3)
        log["vocab"] = len(engine.postings)
        result = {q: engine.search(text, top_k) for q, text in queries.items()}
    elif backend == "reasonir":
        raise RuntimeError(
            "reasonir backend requires --model and --index (ReasonIR q512/d512 "
            "checkpoint + document embedding cache). They are not available in this "
            "environment; no candidates are fabricated. See B_HANDOFF.md §未运行项."
        )
    else:
        raise ValueError(f"unknown backend: {backend}")

    # 补齐到恰好 top_k：按 doc_id 降序取未入选文档，score=0.0。
    # 保证「100 个唯一合法 ID」「ID 存在于当前域语料」，且不引入标签信息。
    all_ids = sorted(doc_ids, reverse=True)
    padded, padded_count = {}, 0
    for q, rows in result.items():
        have = [d for d, _ in rows]
        scores = dict(rows)
        extra = [d for d in all_ids if d not in scores][: max(0, top_k - len(have))]
        padded_count += len(extra)
        for d in extra:
            scores[d] = 0.0
        merged = sorted(scores.items(), key=lambda x: x[0], reverse=True)
        merged.sort(key=lambda x: x[1], reverse=True)
        padded[q] = merged[:top_k]
    log["padded_candidates"] = padded_count
    return padded


def write_trec(path: Path, queries, candidates, split: str, tag: str, top_k: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = 0
    with path.open("w", encoding="utf8", newline="\n") as f:
        for q in queries:  # 保留查询文件顺序，顺序可恢复
            rows = candidates[q]
            if len(rows) != top_k:
                raise ValueError(f"{path}: query {q} has {len(rows)} rows")
            for rank, (doc_id, score) in enumerate(rows, 1):
                if not math.isfinite(float(score)):
                    raise ValueError(f"non-finite score for {q}/{doc_id}")
                f.write(f"{q} Q0 {doc_id} {rank} {score:.10f} {tag}\n")
                lines += 1
    return lines


def audit_domain(domain: str, split: str, path: Path, queries, doc_ids, top_k: int, tag: str):
    """逐域候选审计：题数、行数、重复、缺失、非法 ID、rank、score 方向。"""
    doc_set = set(doc_ids)
    per_query = {}
    with path.open(encoding="utf8") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 6:
                raise ValueError(f"{path}: malformed TREC line: {line!r}")
            q, marker, doc, rank, score, _ = parts
            if marker != "Q0":
                raise ValueError(f"{path}: bad Q0 marker")
            per_query.setdefault(q, []).append((int(rank), doc, float(score)))
    errs = []
    if set(per_query) != set(queries):
        errs.append(f"query coverage mismatch: {len(per_query)} vs {len(queries)}")
    rows = duplicates = unknown = bad_rank = nonfinite = nonmonotonic = 0
    for q, items in per_query.items():
        rows += len(items)
        ids = [d for _, d, _ in items]
        duplicates += len(ids) - len(set(ids))
        unknown += sum(1 for d in ids if d not in doc_set)
        ranks = [r for r, _, _ in items]
        if ranks != list(range(1, top_k + 1)):
            bad_rank += 1
        scores = [s for _, _, s in items]
        nonfinite += sum(1 for s in scores if not math.isfinite(s))
        if any(scores[i] < scores[i + 1] for i in range(len(scores) - 1)):
            nonmonotonic += 1
    rec = dict(domain=domain, split=split, expected_queries=len(queries),
               actual_queries=len(per_query), expected_rows=len(queries) * top_k,
               actual_rows=rows, duplicate_docs=duplicates, unknown_ids=unknown,
               bad_rank_queries=bad_rank, nonfinite_scores=nonfinite,
               nonmonotonic_queries=nonmonotonic,
               status="OK" if not errs and not any(
                   [duplicates, unknown, bad_rank, nonfinite, nonmonotonic,
                    abs(rows - len(queries) * top_k)]) else "FAIL",
               file=path.name, sha256=sha256(path))
    if rec["status"] != "OK":
        errs.append(f"audit counters: {rec}")
    return rec, errs


def main(argv=None):
    ap = argparse.ArgumentParser(description="unlabeled first-stage retrieval (member B)")
    ap.add_argument("--data", required=True, help=".../track1_tempo directory")
    ap.add_argument("--split", required=True, help="any split name, e.g. dev / test")
    ap.add_argument("--output", required=True, help="output directory for candidates")
    ap.add_argument("--backend", default="bm25", choices=["bm25", "reasonir"])
    ap.add_argument("--model", default=None, help="ReasonIR checkpoint (reasonir backend only)")
    ap.add_argument("--index", default=None, help="document embedding cache (reasonir backend only)")
    ap.add_argument("--top-k", type=int, default=100)
    ap.add_argument("--domains", default=None, help="space-separated subset, default all 13")
    ap.add_argument("--config", default=str(HERE / "retrieve_config.json"))
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--force", action="store_true", help="recompute completed domains")
    ap.add_argument("--report-dir", default=str(HERE))
    args = ap.parse_args(argv)

    os.environ["RETECO_SPLIT"] = args.split
    cfg = json.loads(Path(args.config).read_text(encoding="utf8"))
    cfg.update(dict(backend=args.backend, split=args.split, top_k=args.top_k))
    if args.model:
        cfg["model"] = args.model
    if args.index:
        cfg["index"] = args.index
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.device is not None:
        cfg["device"] = args.device
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.backend == "reasonir" and not (args.model and args.index):
        raise SystemExit("reasonir backend requires both --model and --index")

    data = Path(args.data)
    out = Path(args.output)
    report = Path(args.report_dir)
    out.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    domains = args.domains.split() if args.domains else DOMAINS
    tag = cfg.get("tag", "B_retrieval")

    recovery = report / "recovery.log"
    runtime_path = report / "runtime.json"
    audit_path = report / "candidate_audit.csv"
    runtime = json.loads(runtime_path.read_text(encoding="utf8")) if runtime_path.exists() else {}
    runtime.setdefault("runs", [])
    prior = {}
    if audit_path.exists() and args.resume:
        with audit_path.open(encoding="utf8") as f:
            prior = {r["domain"]: r for r in csv.DictReader(f)}

    def note(msg):
        with recovery.open("a", encoding="utf8") as f:
            f.write(f"[{utcnow()}] {msg}\n")
        print(msg, flush=True)

    note(f"START split={args.split} backend={args.backend} domains={' '.join(domains)} "
         f"data={data} output={out} config_sha256={sha256(Path(args.config))}")
    if args.force:
        note("FORCE recompute requested: completed domains will be overwritten")
    records, failures = [], []
    t_start = time.perf_counter()
    for domain in domains:
        folder = data / domain
        trec = out / domain / f"run_1a_{args.split}.trec"
        if args.resume and not args.force and domain in prior and prior[domain]["status"] == "OK" and trec.is_file():
            records.append(prior[domain])
            note(f"SKIP {domain}: already OK (resume), sha256={sha256(trec)[:16]}")
            continue
        dlog = dict(domain=domain, split=args.split, backend=args.backend,
                    started=utcnow(), retries=0, failed_queries=[], status="running")
        t0 = time.perf_counter()
        try:
            queries, doc_ids, doc_texts = load_inputs(folder, args.split, args.backend)
            dlog["queries"] = len(queries)
            dlog["documents"] = len(doc_ids)
            dlog["input_hashes"] = {
                "documents.jsonl": sha256(folder / "documents.jsonl"),
                f"examples_{args.split}.jsonl": sha256(folder / f"examples_{args.split}.jsonl"),
            }
            candidates = ranked_candidates(queries, doc_ids, doc_texts, cfg, dlog)
            dlog["rows"] = write_trec(trec, queries, candidates, args.split, tag, args.top_k)
            rec, errs = audit_domain(domain, args.split, trec, queries, doc_ids, args.top_k, tag)
            if errs:
                raise ValueError("; ".join(errs))
            records.append(rec)
            dlog.update(status="OK", seconds=round(time.perf_counter() - t0, 3),
                        output_sha256=sha256(trec), finished=utcnow())
            note(f"OK {domain}: {rec['actual_queries']} queries, {rec['actual_rows']} rows, "
                 f"{dlog['seconds']}s, sha256={dlog['output_sha256'][:16]}")
        except Exception as e:
            dlog.update(status="FAILED", seconds=round(time.perf_counter() - t0, 3),
                        error=f"{type(e).__name__}: {e}", finished=utcnow())
            failures.append(domain)
            note(f"FAILED {domain}: {dlog['error']} | recovery: rerun with --domains {domain}")
            if os.environ.get("RETECO_TRACE"):
                traceback.print_exc()
        runtime["runs"].append(dlog)
        # 每域即时落盘，中断后可从下一域恢复
        runtime_path.write_text(json.dumps(runtime, indent=2, ensure_ascii=False), encoding="utf8")
        with audit_path.open("w", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)

    ok = [r for r in records if r["status"] == "OK"]
    summary = dict(generated_at=utcnow(), split=args.split, backend=args.backend,
                   config=cfg, python=platform.python_version(), platform=platform.platform(),
                   cpu_count=os.cpu_count(), gpu=cfg.get("device", "none (CPU)"),
                   vram_mb=None, total_seconds=round(time.perf_counter() - t_start, 3),
                   domains_ok=len(ok), domains_failed=failures,
                   total_queries=sum(int(r["actual_queries"]) for r in ok),
                   total_rows=sum(int(r["actual_rows"]) for r in ok),
                   retries=sum(r.get("retries", 0) for r in runtime["runs"]),
                   note="GPU/VRAM are None because this run used the CPU BM25 fallback backend; "
                        "the reasonir backend requires --model/--index and is recorded as not-run.")
    runtime["summary"] = summary
    runtime_path.write_text(json.dumps(runtime, indent=2, ensure_ascii=False), encoding="utf8")
    with (report / "SHA256SUMS.txt").open("w", encoding="utf8") as f:
        for r in sorted(ok, key=lambda x: x["domain"]):
            f.write(f"{r['sha256']}  {r['domain']}/run_1a_{args.split}.trec\n")
    note(f"DONE ok={len(ok)} failed={failures} queries={summary['total_queries']} "
         f"rows={summary['total_rows']} seconds={summary['total_seconds']}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
