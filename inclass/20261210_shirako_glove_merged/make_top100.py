#!/usr/bin/env python3
"""把深候选 run（top-1000）裁成组内规范要求的 top-100 主 run。

组员阅读/README.md 要求：
  * 各领域保存 run_1a_train.trec / run_1a_dev.trec，每行六列 qid Q0 docid rank score tag
  * rank 从 1 开始；同 query 的 rank 与 docid 不重复；score 有限且随 rank 不增加
  * 保存 top-100，深候选另存

本脚本只做「按 query 截断前 N 行 + 重新编号」，不做任何重排序、不改动分数，
因此 top-100 主 run 是深候选的确定性前缀，评分可一一对应。

用法：
  python make_top100.py --src ../my_runs_dev --dst ../my_runs_dev_top100 --split dev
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


def process(src: Path, dst: Path, domain: str, split: str, top: int) -> dict:
    run = src / "track1_tempo" / domain / f"run_1a_{split}.trec"
    if not run.is_file():
        raise FileNotFoundError(run)

    kept: dict[str, list[tuple[str, float, str]]] = defaultdict(list)
    total_lines = 0
    with run.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            cols = line.rstrip("\n").split()
            total_lines += 1
            if len(cols) != 6:
                raise ValueError(f"{run}:L{line_no}: expected 6 columns, got {len(cols)}")
            qid, q0, docid, rank, score, tag = cols
            if q0 != "Q0":
                raise ValueError(f"{run}:L{line_no}: Q0 column is {q0!r}")
            if len(kept[qid]) < top:
                kept[qid].append((docid, float(score), tag))

    out = dst / "track1_tempo" / domain / f"run_1a_{split}.trec"
    out.parent.mkdir(parents=True, exist_ok=True)
    issues: list[str] = []
    written = 0
    with out.open("w", encoding="utf-8") as f:
        for qid in sorted(kept):
            entries = kept[qid]
            seen_docids: set[str] = set()
            prev_score = math.inf
            for rank, (docid, score, tag) in enumerate(entries, 1):
                if not math.isfinite(score):
                    issues.append(f"{domain}/{qid}: non-finite score {score}")
                if score > prev_score + 1e-12:
                    issues.append(f"{domain}/{qid}: score increases at rank {rank}")
                prev_score = score
                if docid in seen_docids:
                    issues.append(f"{domain}/{qid}: duplicate docid {docid}")
                seen_docids.add(docid)
                f.write(f"{qid}\tQ0\t{docid}\t{rank}\t{score:.6f}\t{tag}\n")
                written += 1

    return {
        "domain": domain,
        "source_lines": total_lines,
        "topics": len(kept),
        "written_lines": written,
        "max_lines_per_topic": max(len(v) for v in kept.values()) if kept else 0,
        "issues": issues[:20],
        "valid": not issues,
        "output": str(out),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="top-1000 深候选 -> top-N 主 run")
    ap.add_argument("--src", required=True, type=Path, help="深候选 run 根目录")
    ap.add_argument("--dst", required=True, type=Path, help="主 run 输出根目录")
    ap.add_argument("--split", default="dev", choices=("train", "dev"))
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--domains", nargs="+", default=list(TRACK1_DOMAINS))
    ap.add_argument("--report", type=Path, help="校验报告 JSON 输出路径")
    args = ap.parse_args()

    report = {
        "tool": "make_top100.py",
        "split": args.split,
        "top": args.top,
        "note": "主 run 是深候选按 query 的前 N 行，未重排序、未改动分数；rank 重新编号从 1 开始。",
        "domains": {},
    }
    for d in args.domains:
        report["domains"][d] = process(args.src, args.dst, d, args.split, args.top)
        r = report["domains"][d]
        print(f"  {d:<12} topics={r['topics']:<4} lines={r['written_lines']:<7} "
              f"valid={r['valid']}")
    report["all_valid"] = all(v["valid"] for v in report["domains"].values())
    report["total_written_lines"] = sum(v["written_lines"] for v in report["domains"].values())

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                               encoding="utf-8")
        print(f"[report] {args.report}")
    print(f"[done] all_valid={report['all_valid']} total_lines={report['total_written_lines']}")
    if not report["all_valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
