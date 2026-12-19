#!/usr/bin/env python3
"""Sparse (official BM25) + ReasonIR-8B run-level fusion on RETECO Track 1a dev.

Fusion is done at the RUN level: both systems already produced TREC runs over
the same RETECO v1.1 revision, the same qrels and the same document-id space.
No model re-inference is performed (ReasonIR-8B ran on DGX Spark / vLLM; that
hardware is not available here). We fuse the saved runs, which is the standard
late-fusion / score-fusion setting.

Methods
-------
  rrf        Reciprocal Rank Fusion: sum 1/(k+rank), k=60. Parameter-free,
             no tuning, no dev leakage -- this is the PRIMARY fusion result.
  wsum       Weighted score fusion with per-run min-max normalisation.
             alpha weights the sparse (BM25) side. The alpha sweep is POST-HOC
             (selected/reported on dev) and must not be read as a pre-registered
             result; it is included only to guide the group's next step.

Outputs one TREC run per method per domain under --out, then scores everything
with the official scorer in a separate step. Random seed is fixed for
reproducibility although fusion itself is deterministic.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random

SEED = 20261217

TRACK = "track1_tempo"
SUB = "1a"
SPLIT = "dev"


def read_run(path: str):
    """Return {qid: [(docid, score), ...]} in file order, plus stats."""
    rows = collections.defaultdict(list)
    seen = collections.defaultdict(set)
    nlines = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) != 6:
                continue
            qid, _Q0, docid, _rank, score, _tag = p
            nlines += 1
            if docid in seen[qid]:
                continue
            seen[qid].add(docid)
            rows[qid].append((docid, float(score)))
    return rows, nlines


def rrf_fuse(sparse, dense, k: int = 60, topk: int = 1000):
    """RRF over rank positions. Rank starts at 1, as in the TREC file."""
    out = {}
    for qid in sorted(set(sparse) | set(dense)):
        score = collections.defaultdict(float)
        for lst, in ((sparse.get(qid, []),), (dense.get(qid, []),)):
            for r, (doc, _) in enumerate(lst, start=1):
                score[doc] += 1.0 / (k + r)
        ranked = sorted(score.items(), key=lambda x: (-x[1], x[0]))
        out[qid] = ranked[:topk]
    return out


def normalise(lst):
    """Min-max to [0,1]; constant lists collapse to 0 (no signal)."""
    if not lst:
        return []
    vals = [s for _, s in lst]
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-12:
        return [(d, 0.0) for d, _ in lst]
    return [(d, (s - lo) / (hi - lo)) for d, s in lst]


def wsum_fuse(sparse, dense, alpha: float, topk: int = 1000):
    """alpha on sparse side, (1-alpha) on dense side."""
    out = {}
    for qid in sorted(set(sparse) | set(dense)):
        score = collections.defaultdict(float)
        for d, s in normalise(sparse.get(qid, [])):
            score[d] += alpha * s
        for d, s in normalise(dense.get(qid, [])):
            score[d] += (1.0 - alpha) * s
        ranked = sorted(score.items(), key=lambda x: (-x[1], x[0]))
        out[qid] = ranked[:topk]
    return out


def write_trec(path: str, fused, tag: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for qid in sorted(fused):
            for r, (doc, sc) in enumerate(fused[qid], start=1):
                f.write(f"{qid} Q0 {doc} {r} {sc:.10f} {tag}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bm25-runs", required=True, help="dir with <domain>/run_1a_dev.trec")
    ap.add_argument("--reasonir-runs", required=True, help="dir with <domain>/run_1a_dev.trec")
    ap.add_argument("--domains", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--topk", type=int, default=1000)
    args = ap.parse_args()

    random.seed(SEED)
    manifest = {
        "method": "run-level late fusion of BM25 + ReasonIR-8B",
        "seed": SEED, "split": SPLIT, "subtrack": SUB,
        "rrf_k": args.rrf_k, "alphas": args.alphas, "topk": args.topk,
        "note": "RRF is primary (parameter-free). alpha sweep is post-hoc on dev.",
        "domains": {},
    }
    for dom in args.domains:
        bp = os.path.join(args.bm25_runs, TRACK, dom, f"run_{SUB}_{SPLIT}.trec")
        rp = os.path.join(args.reasonir_runs, TRACK, dom, f"run_{SUB}_{SPLIT}.trec")
        sparse, nl_b = read_run(bp)
        dense, nl_r = read_run(rp)
        common = sorted(set(sparse) & set(dense))
        only_b = sorted(set(sparse) - set(dense))
        only_r = sorted(set(dense) - set(sparse))
        manifest["domains"][dom] = {
            "bm25_lines": nl_b, "reasonir_lines": nl_r,
            "bm25_qids": len(sparse), "reasonir_qids": len(dense),
            "common_qids": len(common), "only_bm25": only_b, "only_reasonir": only_r,
        }
        # fuse only over common qids so both sides contribute for every topic
        sp = {q: sparse[q] for q in common}
        dn = {q: dense[q] for q in common}
        write_trec(os.path.join(args.out, "rrf", TRACK, dom, f"run_{SUB}_{SPLIT}.trec"),
                   rrf_fuse(sp, dn, k=args.rrf_k, topk=args.topk), "fusion_rrf")
        for a in args.alphas:
            tag = f"wsum_a{int(round(a*100)):03d}"
            write_trec(os.path.join(args.out, tag, TRACK, dom, f"run_{SUB}_{SPLIT}.trec"),
                       wsum_fuse(sp, dn, alpha=a, topk=args.topk), tag)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "fusion_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"fusion done: {len(args.domains)} domains, methods=rrf+{len(args.alphas)} alphas -> {args.out}")


if __name__ == "__main__":
    main()
