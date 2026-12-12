#!/usr/bin/env python3
"""组内「文件 rank 口径」公共评分（零依赖，标准库实现）。

组员阅读/README.md 与 实验登记模板.json 约定：
  protocol = "file_rank_then_strict_decreasing_scores; equal_mean_of_domain_query_means"
即按 run 文件里的 rank 列顺序取文档（不按 score 重排），先按全部官方查询算各域
nDCG@10，再对 13 域等权平均；缺失查询计零。

本脚本同时给出两种口径以便对照：
  * file_rank    : 按 rank 列顺序（组内口径）
  * score_order  : score 降序、平局 docid 降序（官方 score_runs.py / pytrec_eval 口径）

输出总体、分领域、逐查询三级结果，可直接作为评分产物入库。

用法：
  python score_file_rank.py --data ../reteco_data --runs ../my_runs_dev_top100 \
      --split dev --json-out results/20261210_shirako_file_rank_dev.json
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

TRACK1_DOMAINS = (
    "bitcoin", "cardano", "economics", "genealogy", "history", "hsm",
    "iota", "law", "monero", "politics", "quant", "travel", "workplace",
)
K = 10


def read_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            qid, _, docid, rel = parts[:4]
            qrels[qid][docid] = int(rel)
    return dict(qrels)


def read_run(path: Path) -> dict[str, list[tuple[int, str, float]]]:
    """返回 qid -> [(rank, docid, score)]，保留文件里的 rank 列。"""
    run: dict[str, list[tuple[int, str, float]]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            cols = line.split()
            if len(cols) != 6:
                raise ValueError(f"{path}:L{line_no}: expected 6 columns, got {len(cols)}")
            qid, _, docid, rank, score, _ = cols
            s = float(score)
            if not math.isfinite(s):
                raise ValueError(f"{path}:L{line_no}: non-finite score")
            run[qid].append((int(rank), docid, s))
    return dict(run)


def ndcg_at_k(ordered_docids: list[str], grades: dict[str, int], k: int = K) -> float:
    """二值/graded qrels、线性增益的 nDCG@k，与 pytrec_eval ndcg_cut.10 一致。"""
    dcg = 0.0
    for i, docid in enumerate(ordered_docids[:k], 1):
        rel = grades.get(docid, 0)
        if rel > 0:
            dcg += rel / math.log2(i + 1)
    ideal = sorted((g for g in grades.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal, 1))
    return dcg / idcg if idcg > 0 else 0.0


def order_file_rank(entries: list[tuple[int, str, float]]) -> list[str]:
    """组内口径：严格按 run 文件的 rank 列顺序；rank 相同按 docid 降序兜底。"""
    return [docid for _, docid, _ in sorted(entries, key=lambda e: (e[0], ))]


def order_score(entries: list[tuple[int, str, float]]) -> list[str]:
    """官方/pytrec_eval 口径：score 降序，平局 docid 降序。"""
    items = sorted(entries, key=lambda e: e[1], reverse=True)
    items.sort(key=lambda e: e[2], reverse=True)
    return [docid for _, docid, _ in items]


def score_domain(data_root: Path, runs_root: Path, domain: str, split: str) -> dict:
    qrels_path = data_root / "track1_tempo" / domain / f"qrels_{split}.txt"
    run_path = runs_root / "track1_tempo" / domain / f"run_1a_{split}.trec"
    qrels = read_qrels(qrels_path)
    run = read_run(run_path)

    per_query: dict[str, dict] = {}
    for qid in sorted(qrels):
        entries = run.get(qid, [])
        fr = ndcg_at_k(order_file_rank(entries), qrels[qid])
        so = ndcg_at_k(order_score(entries), qrels[qid])
        per_query[qid] = {
            "file_rank_ndcg_cut_10": fr,
            "score_order_ndcg_cut_10": so,
            "abs_diff": abs(fr - so),
            "retrieved": len(entries),
            "missing_in_run": not entries,
        }

    n = len(qrels)
    return {
        "domain": domain,
        "topics": n,
        "missing_topics_counted_as_zero": sum(1 for v in per_query.values() if v["missing_in_run"]),
        "ndcg_cut_10_file_rank": sum(v["file_rank_ndcg_cut_10"] for v in per_query.values()) / n,
        "ndcg_cut_10_score_order": sum(v["score_order_ndcg_cut_10"] for v in per_query.values()) / n,
        "per_query": per_query,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="file_rank 口径 nDCG@10 公共评分")
    ap.add_argument("--data", required=True, type=Path, help="RETECO release 根目录")
    ap.add_argument("--runs", required=True, type=Path, help="run 根目录")
    ap.add_argument("--split", default="dev", choices=("train", "dev"))
    ap.add_argument("--domains", nargs="+", default=list(TRACK1_DOMAINS))
    ap.add_argument("--json-out", type=Path, help="完整结果 JSON（含逐查询）")
    ap.add_argument("--md-out", type=Path, help="分领域结果 Markdown")
    args = ap.parse_args()

    result = {
        "tool": "score_file_rank.py",
        "subtrack": "1a",
        "split": args.split,
        "cutoff": K,
        "protocol": "file_rank_then_strict_decreasing_scores; equal_mean_of_domain_query_means",
        "ranking_note": "file_rank 按 run 文件 rank 列顺序取文档；score_order 为官方 scorer / pytrec_eval 口径",
        "per_domain": {},
    }
    for d in args.domains:
        r = score_domain(args.data, args.runs, d, args.split)
        result["per_domain"][d] = r
        print(f"  {d:<12} topics={r['topics']:<4} file_rank={r['ndcg_cut_10_file_rank']:.6f} "
              f"score_order={r['ndcg_cut_10_score_order']:.6f}")

    doms = result["per_domain"]
    result["macro_ndcg_cut_10_file_rank"] = sum(
        v["ndcg_cut_10_file_rank"] for v in doms.values()) / len(doms)
    result["macro_ndcg_cut_10_score_order"] = sum(
        v["ndcg_cut_10_score_order"] for v in doms.values()) / len(doms)
    result["macro_abs_diff"] = abs(
        result["macro_ndcg_cut_10_file_rank"] - result["macro_ndcg_cut_10_score_order"])
    result["max_per_query_abs_diff"] = max(
        q["abs_diff"] for v in doms.values() for q in v["per_query"].values())
    print(f"[macro] file_rank={result['macro_ndcg_cut_10_file_rank']:.10f} "
          f"score_order={result['macro_ndcg_cut_10_score_order']:.10f} "
          f"diff={result['macro_abs_diff']:.3e}")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n",
                                 encoding="utf-8")
        print(f"[json] {args.json_out}")
    if args.md_out:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# nDCG@10 · subtrack 1a / {args.split} · file_rank 口径",
            "",
            f"协议：`{result['protocol']}`；缺失查询计零；13 域等权宏平均。",
            "",
            "| 领域 | topics | file_rank | score_order | Δ |",
            "|---|---:|---:|---:|---:|",
        ]
        for d, v in sorted(doms.items()):
            lines.append(f"| {d} | {v['topics']} | {v['ndcg_cut_10_file_rank']:.6f} | "
                         f"{v['ndcg_cut_10_score_order']:.6f} | "
                         f"{v['ndcg_cut_10_file_rank'] - v['ndcg_cut_10_score_order']:+.2e} |")
        lines += [
            f"| **macro 平均** | — | **{result['macro_ndcg_cut_10_file_rank']:.6f}** | "
            f"**{result['macro_ndcg_cut_10_score_order']:.6f}** | "
            f"**{result['macro_abs_diff']:.2e}** |",
            "",
            f"> 与官方 `score_runs.py` / `pytrec_eval` 口径的 macro 差 = "
            f"{result['macro_abs_diff']:.2e}；逐查询最大差 = {result['max_per_query_abs_diff']:.2e}。",
        ]
        args.md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"[md] {args.md_out}")


if __name__ == "__main__":
    main()
