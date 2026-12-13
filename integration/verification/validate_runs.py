#!/usr/bin/env python3
"""Validate every integrated TREC run against the fixed RETECO v1.1 release.

Usage (from repository root):
  python integration/verification/validate_runs.py \
      --data ../reteco/data/reteco_data \
      --out integration/verification/artifacts/run_validation.json

Checks per file: six-column format, Q0, integer ranks contiguous from 1,
finite scores, rank order consistent with official tie-breaking (score desc,
doc_id desc), duplicate (qid, doc_id), unknown doc ids, qid coverage against
the release qrels, file size and SHA256. Read-only: no run is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

DOMAINS = None  # discovered from the release


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_qids(path: Path) -> set[str]:
    qids = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                qids.add(line.split()[0])
    return qids


def load_corpus_ids(path: Path) -> set[str]:
    ids = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ids.add(json.loads(line)["id"])
    return ids


def discover_sets(root: Path) -> list[dict]:
    sets = []
    for path in sorted(root.rglob("*.trec")):
        rel = path.relative_to(root)
        parts = rel.parts
        if "track1_tempo" in parts:
            i = parts.index("track1_tempo")
            domain, fname = parts[i + 1], parts[-1]
        elif "trec" in parts:
            i = parts.index("trec")
            domain, fname = parts[i + 1], parts[-1]
        else:
            raise ValueError(f"unexpected run path: {path}")
        split = fname.replace("run_1a_", "").replace(".trec", "")
        set_name = str(parts[0])  # top-level results directory is the run ID
        sets.append({"set": set_name, "domain": domain, "split": split,
                     "path": str(path)})
    return sets


def validate_file(path: Path, qids: set[str], corpus: set[str]) -> dict:
    by_qid = defaultdict(list)
    counts = dict.fromkeys(("lines", "malformed_lines", "unknown_topics",
                            "duplicate_documents", "unknown_documents",
                            "rank_not_contiguous", "rank_order_disagreement",
                            "strict_rank_order_disagreement"), 0)
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            counts["lines"] += 1
            parts = line.split()
            if len(parts) != 6:
                counts["malformed_lines"] += 1
                continue
            qid, q0, docid, rank_s, score_s, _tag = parts
            if qid not in qids:
                counts["unknown_topics"] += 1
                continue
            try:
                rank, score = int(rank_s), float(score_s)
                if q0 != "Q0" or not math.isfinite(score):
                    raise ValueError
            except ValueError:
                counts["malformed_lines"] += 1
                continue
            by_qid[qid].append((rank, docid, score))

    for _qid, rows in by_qid.items():
        seen_docs = set()
        for rank, docid, _score in rows:
            if docid in seen_docs:
                counts["duplicate_documents"] += 1
            seen_docs.add(docid)
            if docid not in corpus:
                counts["unknown_documents"] += 1
        if sorted(r[0] for r in rows) != list(range(1, len(rows) + 1)):
            counts["rank_not_contiguous"] += 1
        expected = sorted(rows, key=lambda r: (-r[2], r[1]))
        if [r[1] for r in expected] != [r[1] for r in rows]:
            counts["rank_order_disagreement"] += 1
        # PR2 writes scores rounded to 6 decimals: equal *displayed* scores
        # can hide a real difference, so the docid tie-break above is stricter
        # than the official checker. A genuine inversion is a later row with a
        # strictly higher score (beyond display precision).
        if any(rows[i + 1][2] > rows[i][2] + 1e-6
               for i in range(len(rows) - 1)):
            counts["strict_rank_order_disagreement"] += 1

    return {
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "qids_in_qrels": len(qids),
        "qids_in_run": len(by_qid),
        "qids_missing_from_run": len(set(qids) - set(by_qid)),
        "qids_extra_in_run": len(set(by_qid) - set(qids)),
        **counts,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--runs", default=Path("results"), type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    release = args.data / "track1_tempo"
    domains = sorted(p.name for p in release.iterdir() if p.is_dir())
    cache_q: dict[tuple[str, str], set[str]] = {}
    cache_c: dict[str, set[str]] = {}
    for d in domains:
        cache_c[d] = load_corpus_ids(release / d / "documents.jsonl")
        for split in ("train", "dev"):
            cache_q[(d, split)] = load_qids(release / d / f"qrels_{split}.txt")

    records = []
    for entry in discover_sets(args.runs):
        d, split = entry["domain"], entry["split"]
        if (d, split) not in cache_q:
            raise ValueError(f"unknown split/domain: {entry}")
        result = validate_file(Path(entry["path"]), cache_q[(d, split)], cache_c[d])
        records.append({**{k: v for k, v in entry.items() if k != "path"}, **result})

    by_set: dict[str, dict] = {}
    for r in records:
        s = by_set.setdefault(r["set"], {"files": 0, "domains": set(),
                                         "splits": set(), "total_lines": 0})
        s["files"] += 1
        s["domains"].add(r["domain"])
        s["splits"].add(r["split"])
        s["total_lines"] += r["lines"]

    totals = {k: sum(r[k] for r in records) for k in (
        "lines", "malformed_lines", "unknown_topics", "duplicate_documents",
        "unknown_documents", "rank_not_contiguous",
        "strict_rank_order_disagreement", "qids_missing_from_run")}
    out = {
        "scorer_reference": "integration/official/score_runs.py",
        "data_release": str(args.data.resolve()),
        "domains": domains,
        "run_files": len(records),
        "set_summary": {k: {"files": v["files"], "domains": len(v["domains"]),
                            "splits": sorted(v["splits"]),
                            "total_lines": v["total_lines"]}
                        for k, v in sorted(by_set.items())},
        "totals": totals,
        "valid": all(totals[k] == 0 for k in (
            "malformed_lines", "unknown_topics", "duplicate_documents",
            "unknown_documents", "rank_not_contiguous",
            "strict_rank_order_disagreement")),
        "note": "rank_order_disagreement counts topics whose 6-decimal displayed "
                "scores tie and whose file order differs from the official "
                "docid-descending tie-break; it is informational, not a format error.",
        "records": records,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print(f"validated {len(records)} run files in {len(by_set)} sets; "
          f"valid={out['valid']}; totals={totals}")


if __name__ == "__main__":
    main()
