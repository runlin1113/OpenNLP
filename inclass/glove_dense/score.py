#!/usr/bin/env python3
"""按团队文件排名口径评分：pytrec_eval + 领域等权宏平均。

run 的 score 已由 retrieve.py 写成严格递减的 rank 派生值。
缺失官方查询计零；未知 docid 剔除并计数；不删除失败查询。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import pytrec_eval

from retrieve import DOMAINS, SPLITS


def read_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            qid, _, docid, rel = line.split()
            qrels.setdefault(qid, {})[docid] = int(rel)
    return qrels


def read_run(path: Path, valid_docids: set[str] | None = None):
    run: dict[str, dict[str, float]] = {}
    ranks: dict[str, list[int]] = {}
    unknown = 0
    seen_pairs: set[tuple[str, str]] = set()
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 6:
                raise ValueError(f"{path}:{line_no}: expected 6 columns")
            qid, q0, docid, rank_s, score_s, _tag = parts
            rank, score = int(rank_s), float(score_s)
            if q0 != "Q0" or rank < 1 or not math.isfinite(score):
                raise ValueError(f"{path}:{line_no}: invalid Q0/rank/score")
            if (qid, docid) in seen_pairs:
                raise ValueError(f"{path}:{line_no}: duplicate (qid, docid)")
            seen_pairs.add((qid, docid))
            if valid_docids is not None and docid not in valid_docids:
                unknown += 1
                continue
            run.setdefault(qid, {})[docid] = score
            ranks.setdefault(qid, []).append(rank)
    for qid, docs in run.items():
        ordered = sorted(docs.items(), key=lambda item: item[1], reverse=True)
        if sorted(ranks[qid]) != list(range(1, len(docs) + 1)):
            raise ValueError(f"{path}: {qid} ranks are not contiguous from 1")
        for expected_rank, (_docid, score) in enumerate(ordered, 1):
            if expected_rank > 1 and score >= ordered[expected_rank - 2][1]:
                raise ValueError(f"{path}: {qid} scores are not strictly decreasing at rank {expected_rank}")
    return run, unknown


def independent_ndcg(ranked_docids: list[str], gold: set[str], k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 2) for i, docid in enumerate(ranked_docids[:k]) if docid in gold)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(gold))))
    return dcg / ideal if ideal else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--domains", nargs="*", default=DOMAINS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    overall = {}
    for split in SPLITS:
        domain_rows = []
        query_rows = []
        for domain in args.domains:
            domain_dir = args.data_root / "track1_tempo" / domain
            qrels = read_qrels(domain_dir / f"qrels_{split}.txt")
            examples_ids = []
            with (domain_dir / f"examples_{split}.jsonl").open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        examples_ids.append(str(json.loads(line)["id"]))
            if set(examples_ids) != set(qrels):
                raise ValueError(f"{domain}/{split}: examples and qrels query IDs differ")
            valid_docids = set()
            with (domain_dir / "documents.jsonl").open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        valid_docids.add(str(json.loads(line)["id"]))
            run, unknown = read_run(args.run_root / "trec" / domain / f"run_1a_{split}.trec", valid_docids)
            unknown_qids = set(run) - set(qrels)
            if unknown_qids:
                raise ValueError(f"{domain}/{split}: unknown qids {sorted(unknown_qids)[:3]}")
            evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut": 10}, relevance_level=3)
            measures = evaluator.evaluate({qid: run.get(qid, {}) for qid in qrels})
            values = []
            for qid in examples_ids:
                value = float(measures.get(qid, {}).get("ndcg_cut_10", 0.0))
                values.append(value)
                ranked = [docid for docid, _ in sorted(run.get(qid, {}).items(), key=lambda item: item[1], reverse=True)]
                gold = {docid for docid, rel in qrels[qid].items() if rel > 0}
                check = independent_ndcg(ranked, gold)
                if abs(check - value) > 1e-9:
                    raise ValueError(f"independent nDCG mismatch: {domain}/{split}/{qid}: {check} vs {value}")
                query_rows.append({
                    "domain": domain, "split": split, "qid": qid, "ndcg@10": value,
                    "gold_count": len(gold), "retrieved_count": len(run.get(qid, {})),
                    "unknown_docids_removed": unknown,
                })
            domain_mean = sum(values) / len(values)
            domain_rows.append({"domain": domain, "split": split, "queries": len(values), "macro_ndcg@10": domain_mean})
        macro = sum(row["macro_ndcg@10"] for row in domain_rows) / len(domain_rows)
        overall[split] = {
            "macro_ndcg@10": macro,
            "query_count": sum(row["queries"] for row in domain_rows),
            "domain_count": len(domain_rows),
            "protocol": "file_rank_then_strict_decreasing_scores; equal_mean_of_domain_query_means",
            "scorer": f"pytrec_eval {pytrec_eval.__file__}",
        }
        with (args.output / f"per_domain_{split}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(domain_rows[0]))
            writer.writeheader(); writer.writerows(domain_rows)
        with (args.output / f"per_query_{split}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(query_rows[0]))
            writer.writeheader(); writer.writerows(query_rows)
        print(split, json.dumps(overall[split], ensure_ascii=False))
    (args.output / "score_summary.json").write_text(json.dumps(overall, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
