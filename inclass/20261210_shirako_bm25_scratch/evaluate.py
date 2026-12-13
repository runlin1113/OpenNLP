#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
评测接入层：nDCG@10（官方 / 基线组口径）

对齐说明
--------
本文件的 run 读取规则逐条复刻官方 `starter_kit/score_runs.py`（leaderboard 规则）：
  * 六列 TREC run；缺列 / score 非有限数 -> 跳过并计数
  * qrels 之外的 topic -> 忽略；qrels 中缺失的 topic -> 记 0 分
  * 同一 topic 内 docid 只算第一次出现；不在 corpus 里的 docid -> 丢弃
  * 排序按 **score 降序，平局按 docid 降序**（pytrec_eval / trec_eval 行为），rank 列不参与排序
  * 域内对 qrels 全部 topic 求平均，域间等权宏平均

内置零依赖的 nDCG@10 实现，并用 `pytrec_eval.RelevanceEvaluator(..., {"ndcg_cut.10"})`
逐 topic 校验；若环境里装了 pytrec_eval，会输出 max_abs_err（应为 0）。
正式上报分数一律以基线组 / 官方 scorer 跑出来的数字为准（--official-score-runs）。

命令行
------
    python evaluate.py --data ../../reteco_data --runs ../../my_runs \
        --subtrack 1a --split dev --md-out results/score.md
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

K = 10
COUNT_KEYS = (
    "malformed_lines",
    "unknown_topics",
    "duplicate_documents",
    "unknown_documents",
    "duplicate_ranks",
    "rank_score_disagreements",
)
TRACKS = {
    "1a": ("track1_tempo", "id", "qrels"),
    "1b": ("track1_tempo", "id", "qrels_steps"),
    "2a": ("track2_recor", "doc_id", "qrels"),
    "2c": ("track2_recor", "doc_id", "qrels"),
}


def read_qrels(path: Path) -> Dict[str, Dict[str, int]]:
    qrels: Dict[str, Dict[str, int]] = {}
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 4:
                raise ValueError(f"{path}:{line_no}: expected four qrels columns")
            qid, _, docid, grade = parts
            try:
                grade_i = int(grade)
            except ValueError:
                raise ValueError(f"{path}:{line_no}: invalid relevance grade") from None
            if grade_i < 0:
                raise ValueError(f"{path}:{line_no}: negative relevance grade")
            docs = qrels.setdefault(qid, {})
            if docid in docs and docs[docid] != grade_i:
                raise ValueError(f"{path}:{line_no}: conflicting qrels for {qid}/{docid}")
            docs[docid] = grade_i
    if not qrels:
        raise ValueError(f"{path}: no judged topics")
    return qrels


def read_corpus_ids(path: Path, key: str) -> set:
    ids = set()
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                docid = json.loads(line)[key]
            except (ValueError, KeyError, TypeError) as e:
                raise ValueError(f"{path}:{line_no}: invalid corpus record: {e}") from e
            if not isinstance(docid, str):
                raise ValueError(f"{path}:{line_no}: document ID must be a string")
            ids.add(docid)
    return ids


def read_run(path: Path, topics: Dict, corpus: set):
    """复刻官方 score_runs.py 的 read_run（含全部计数口径）。"""
    run: Dict[str, Dict[str, float]] = {}
    seen: Dict[str, set] = {}
    ranked: Dict[str, list] = {}
    counts = dict.fromkeys(COUNT_KEYS, 0)
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 6:
                counts["malformed_lines"] += 1
                continue
            qid, _, docid, rank, score, _ = parts
            try:
                score_f = float(score)
                if not math.isfinite(score_f):
                    raise ValueError
            except ValueError:
                counts["malformed_lines"] += 1
                continue
            if qid not in topics:
                counts["unknown_topics"] += 1
                continue
            try:
                ranked.setdefault(qid, []).append((int(rank), score_f))
            except ValueError:
                pass
            docs = seen.setdefault(qid, set())
            if docid in docs:
                counts["duplicate_documents"] += 1
                continue
            docs.add(docid)
            if docid not in corpus:
                counts["unknown_documents"] += 1
                continue
            run.setdefault(qid, {})[docid] = score_f
    for entries in ranked.values():
        counts["duplicate_ranks"] += len(entries) - len({r for r, _ in entries})
        entries.sort()
        counts["rank_score_disagreements"] += sum(
            1 for (_, a), (_, b) in zip(entries, entries[1:]) if b > a
        )
    return run, counts


def ordered_docids(scores: Dict[str, float]) -> List[str]:
    """score 降序；平局 docid 降序。两次稳定排序等价于 trec_eval。"""
    items = list(scores.items())
    items.sort(key=lambda kv: kv[0], reverse=True)
    items.sort(key=lambda kv: kv[1], reverse=True)
    return [docid for docid, _ in items]


def ndcg_at_10(ordered: List[str], grades: Dict[str, int]) -> float:
    """二值/graded qrels 下的 nDCG@10，线性增益，与 pytrec_eval ndcg_cut_10 一致。"""
    dcg = 0.0
    for i, docid in enumerate(ordered[:K], start=1):
        rel = grades.get(docid, 0)
        if rel > 0:
            dcg += rel / math.log2(i + 1)
    positives = sorted((g for g in grades.values() if g > 0), reverse=True)[:K]
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(positives, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def score_domain(qrels: Dict[str, Dict[str, int]],
                 run: Dict[str, Dict[str, float]]) -> float:
    total = 0.0
    for qid, grades in qrels.items():
        scores = run.get(qid)
        if not scores:                      # 缺失 topic 记 0（官方规则）
            continue
        total += ndcg_at_10(ordered_docids(scores), grades)
    return total / len(qrels)


def verify_against_pytrec_eval(qrels, run) -> Optional[dict]:
    """若装了 pytrec_eval，逐 topic 比对内置实现，返回最大绝对误差。"""
    try:
        import pytrec_eval
    except ImportError:
        return {"available": False, "reason": "pytrec_eval not installed"}
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
    official = evaluator.evaluate(run) if run else {}
    max_err = 0.0
    for qid, grades in qrels.items():
        ref = official.get(qid, {}).get("ndcg_cut_10", 0.0)
        mine = ndcg_at_10(ordered_docids(run.get(qid, {})), grades) if run.get(qid) else 0.0
        max_err = max(max_err, abs(ref - mine))
    return {"available": True, "max_abs_err": max_err, "topics": len(qrels)}


def score_release(
    data: Path,
    runs: Path,
    subtrack: str = "1a",
    split: str = "dev",
    domains: Optional[List[str]] = None,
    verify: bool = True,
) -> dict:
    track, doc_key, qrels_name = TRACKS[subtrack]
    root = data / track
    if not root.is_dir():
        raise ValueError(f"release directory not found: {root}")
    available = sorted(p.name for p in root.iterdir() if p.is_dir())
    selected = sorted(domains) if domains else available
    if len(selected) != len(set(selected)) or any(d not in available for d in selected):
        raise ValueError("domains must be unique and exist in the release")

    result = {
        "subtrack": subtrack,
        "split": split,
        "partial_domains": bool(domains),
        "scoring_policy": {
            "ranking": "score descending, ties by document id descending; rank column not used",
            "topic_universe": "all topics in each domain qrels (missing topic = 0)",
            "domain_universe": "selected domains, else all domain directories",
            "duplicate_documents": "keep first occurrence",
            "unknown_documents_and_topics": "discard",
            "aggregation": "per-topic mean within domain, equal-weight macro mean across domains",
        },
        "per_domain": {},
        "pytrec_eval_check": {},
    }
    found_run = False
    for domain in selected:
        folder = root / domain
        qrels = read_qrels(folder / f"{qrels_name}_{split}.txt")
        corpus = read_corpus_ids(folder / "documents.jsonl", doc_key)
        path = runs / track / domain / f"run_{subtrack}_{split}.trec"
        if path.is_file():
            found_run = True
            run, counts = read_run(path, qrels, corpus)
        else:
            run, counts = {}, dict.fromkeys(COUNT_KEYS, 0)
        entry = {
            "ndcg_cut_10": score_domain(qrels, run),
            "topics": len(qrels),
            "topics_with_results": len(run),
            "run_present": path.is_file(),
            **counts,
        }
        if verify:
            entry["pytrec_eval_check"] = verify_against_pytrec_eval(qrels, run)
        result["per_domain"][domain] = entry
    if not found_run:
        raise ValueError("no run files found for the selected sub-track and domains")
    result["macro_ndcg_cut_10"] = sum(
        d["ndcg_cut_10"] for d in result["per_domain"].values()
    ) / len(selected)
    return result


def to_markdown(result: dict, title: str = "nDCG@10",
                heading_prefix: str = "#") -> str:
    lines = [
        f"{heading_prefix} {title} · subtrack {result['subtrack']} / {result['split']}",
        "",
        f"聚合口径：域内按 qrels 全部 topic 平均（缺失 topic 记 0），域间**等权宏平均**。",
        f"排序口径：score 降序，平局 docid 降序；rank 列不参与排序。",
        "",
        "| Domain | nDCG@10 | topics | run 存在 | 备注 |",
        "|---|---:|---:|:---:|---|",
    ]
    for domain, d in sorted(result["per_domain"].items()):
        note = ""
        if not d["run_present"]:
            note = "run 缺失（记 0）"
        elif d["unknown_documents"] or d["duplicate_documents"]:
            note = f"丢弃 {d['unknown_documents']} 未知 id / {d['duplicate_documents']} 重复 id"
        lines.append(
            f"| {domain} | {d['ndcg_cut_10']:.4f} | {d['topics']} | "
            f"{'是' if d['run_present'] else '否'} | {note} |"
        )
    lines.append(f"| **macro 平均** | **{result['macro_ndcg_cut_10']:.4f}** | — | — | "
                 f"{'（partial：仅部分领域）' if result['partial_domains'] else ''} |")
    lines.append("")
    checks = [d.get("pytrec_eval_check", {}) for d in result["per_domain"].values()]
    if checks and checks[0].get("available"):
        worst = max(c.get("max_abs_err", 0.0) for c in checks)
        lines.append(f"> 与 pytrec_eval `ndcg_cut.10` 逐 topic 校验：最大绝对误差 = {worst:.2e}")
    elif checks:
        lines.append("> 本环境未安装 pytrec_eval，未做交叉校验；正式分数请用基线组 / 官方 scorer 复核。")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="按官方/基线组口径计算 nDCG@10")
    ap.add_argument("--data", required=True, type=Path, help="RETECO release 根目录")
    ap.add_argument("--runs", required=True, type=Path, help="run 根目录（其下 track1_tempo/<domain>/）")
    ap.add_argument("--subtrack", default="1a", choices=sorted(TRACKS))
    ap.add_argument("--split", default="dev", choices=("train", "dev"))
    ap.add_argument("--domains", nargs="+", help="只算部分领域（partial 分数，不可上报）")
    ap.add_argument("--official-score-runs", help="官方 score_runs.py 路径；提供则同时调用它作为权威分数")
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--md-out", type=Path)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    result = score_release(args.data, args.runs, args.subtrack, args.split,
                           args.domains, verify=not args.no_verify)

    if args.official_score_runs:
        scorer = Path(args.official_score_runs)
        if scorer.is_file():
            cmd = [sys.executable, str(scorer), "--data", str(args.data),
                   "--runs", str(args.runs), "--subtrack", args.subtrack,
                   "--split", args.split]
            if args.domains:
                cmd += ["--domains"] + list(args.domains)
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0:
                official = json.loads(proc.stdout)
                result["official_scorer"] = official
                result["official_vs_local_macro_diff"] = abs(
                    official["macro_ndcg_cut_10"] - result["macro_ndcg_cut_10"]
                )
                print(f"[authoritative] official macro = {official['macro_ndcg_cut_10']:.6f} "
                      f"| local = {result['macro_ndcg_cut_10']:.6f} "
                      f"| diff = {result['official_vs_local_macro_diff']:.2e}", file=sys.stderr)
            else:
                print(f"[warn] official scorer failed: {proc.stderr.strip()}", file=sys.stderr)
        else:
            print(f"[warn] official scorer not found: {scorer}", file=sys.stderr)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                 encoding="utf-8")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(to_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
