#!/usr/bin/env python3
"""Re-score every integrated run set with the fixed official scorer.

Usage (from repository root):
  python integration/verification/rescore_all.py \
      --data ../reteco/data/reteco_data \
      --out integration/verification/artifacts/rescoring.json

The scorer is imported from integration/official/score_runs.py (SHA256
30d8c28e...); only qrels/corpus reads are memoised so 16 run sets can be
scored in one process. No scoring logic is reimplemented here. PR #3 run
files use a `trec/<domain>/` layout and are hard-linked into a temporary
`track1_tempo/<domain>/` layout expected by the scorer; the originals stay
untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import tempfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

SCORER = Path("integration/official/score_runs.py")

LABELS = {
    "20261210_shirako_bm25_scratch_dev_top100": "PR2-A / scratch BM25 (historical)",
    "20261210_shirako_bm25_scratch_train_top100": "PR2-A / scratch BM25 (historical)",
    "20261210_shirako_bm25_scratch_dev_no_stopwords_ablation": "PR2-A / scratch BM25 stopword ablation (historical)",
    "20261210_shirako_bm25_merged_dev_top100": "PR2-A / BM25 merged (current)",
    "20261210_shirako_bm25_merged_train_top100": "PR2-A / BM25 merged (current)",
    "20261210_shirako_bm25_merged_dev_no_stopwords_ablation": "PR2-A / BM25 merged stopword ablation",
    "20261210_shirako_glove_meanpool_dev_top100": "PR2-B / GloVe meanpool (historical)",
    "20261210_shirako_glove_meanpool_train_top100": "PR2-B / GloVe meanpool (historical)",
    "20261210_shirako_glove_meanpool_dev_no_stopwords_ablation": "PR2-B / GloVe meanpool stopword ablation (historical)",
    "20261210_shirako_glove_merged_dev_top100": "PR2-B / GloVe merged (current)",
    "20261210_shirako_glove_merged_train_top100": "PR2-B / GloVe merged (current)",
    "20261210_shirako_glove_merged_dev_no_stopwords_ablation": "PR2-B / GloVe merged stopword ablation",
    "20261210_shirako_glove_merged_dev_idf_ablation": "PR2-B / GloVe merged IDF-pooling ablation",
    "20261205_memberB_glove100_mean": "PR3 / jiangqianhua GloVe mean pooling (independent)",
    "20261205_memberB_glove100_idf_weighted": "PR3 / jiangqianhua GloVe IDF pooling (independent)",
    "20261205_memberB_glove100_mean_iota_smoke": "PR3 / jiangqianhua IOTA smoke (independent)",
}


def load_scorer():
    spec = importlib.util.spec_from_file_location("official_score_runs", SCORER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.read_qrels = lru_cache(maxsize=None)(mod.read_qrels)
    mod.read_corpus_ids = lru_cache(maxsize=None)(mod.read_corpus_ids)
    return mod


def reported_pr2(set_dir: Path, split: str):
    files = sorted(p for p in set_dir.glob("*official*.json")
                   if f"_{split}" in p.name or p.stem.startswith("official"))
    files = [p for p in files if json.load(open(p, encoding="utf-8")).get("split") == split] or files
    if not files:
        return None, None, None
    d = json.load(open(files[0], encoding="utf-8"))
    return d.get("macro_ndcg_cut_10"), d.get("per_domain", {}), str(files[0])


def reported_pr3(set_dir: Path):
    p = set_dir / "score/score_summary.json"
    if not p.is_file():
        return None, None, None
    d = json.load(open(p, encoding="utf-8"))
    return d, None, str(p)


def stage_pr3(set_dir: Path, tmp_root: Path) -> Path:
    stage = tmp_root / set_dir.name
    for trec in (set_dir / "trec").glob("*/*.trec"):
        domain = trec.parent.name
        dest = stage / "track1_tempo" / domain
        dest.mkdir(parents=True, exist_ok=True)
        target = dest / trec.name
        if not target.exists():
            os.link(trec, target)
    return stage


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--validation", default=Path("integration/verification/artifacts/run_validation.json"), type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    import pytrec_eval
    scorer = load_scorer()
    scorer_sha = hashlib.sha256(SCORER.read_bytes()).hexdigest()
    val = json.load(open(args.validation, encoding="utf-8"))

    groups = defaultdict(lambda: defaultdict(list))
    for r in val["records"]:
        groups[r["set"]][r["split"]].append(r)

    results = []
    with tempfile.TemporaryDirectory(prefix="reteco_official_layout_") as td:
        tmp_root = Path(td)
        for set_name, splits in sorted(groups.items()):
            set_dir = Path("results") / set_name
            pr3 = (set_dir / "trec").is_dir()
            runs_root = stage_pr3(set_dir, tmp_root) if pr3 else set_dir
            for split, rows in sorted(splits.items()):
                domains = sorted({r["domain"] for r in rows})
                fresh = scorer.score_release(args.data, runs_root, "1a", split,
                                             domains, pytrec_eval.RelevanceEvaluator)
                new_macro = fresh["macro_ndcg_cut_10"]
                new_pd = {k: v["ndcg_cut_10"] for k, v in fresh["per_domain"].items()}
                reported_macro_split, reported_pd, source = (None, None, None)
                if not pr3:
                    reported_macro_split, reported_pd, source = reported_pr2(set_dir, split)
                else:
                    summary, _, source = reported_pr3(set_dir)
                    reported_macro_split = summary.get(split, {}).get("macro_ndcg@10") if summary else None
                delta = (new_macro - reported_macro_split) if reported_macro_split is not None else None
                pd_deltas = None
                if reported_pd:
                    pd_deltas = {d: round(new_pd[d] - reported_pd[d]["ndcg_cut_10"], 12)
                                 for d in sorted(set(new_pd) & set(reported_pd))}
                results.append({
                    "run_id": set_name,
                    "implementation": LABELS.get(set_name, "unlabelled"),
                    "origin": "PR #3" if pr3 else "PR #2",
                    "split": split,
                    "domains": domains,
                    "scorer_sha256": scorer_sha,
                    "new_macro": new_macro,
                    "reported_macro": reported_macro_split,
                    "macro_delta": delta,
                    "per_domain_new": new_pd,
                    "per_domain_delta": pd_deltas,
                    "reported_source": source,
                    "format_counts": {k: sum(v[k] for v in fresh["per_domain"].values())
                                      for k in ("malformed_lines", "unknown_topics",
                                                "duplicate_documents", "unknown_documents",
                                                "duplicate_ranks",
                                                "rank_score_disagreements")},
                })
                print(f"{set_name:<58} {split:<5} new={new_macro:.12f} "
                      f"reported={reported_macro_split} delta={delta}")

    out = {
        "official_scorer": str(SCORER),
        "official_scorer_sha256": scorer_sha,
        "data": str(args.data.resolve()),
        "dataset_revision": "c21e10ba8aa60eaa201f60fc4604364469c5ec17",
        "run_sets": len(groups),
        "results": results,
        "max_abs_macro_delta": max(abs(r["macro_delta"]) for r in results
                                   if r["macro_delta"] is not None),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print("max |macro delta| =", out["max_abs_macro_delta"])


if __name__ == "__main__":
    main()
