"""Score Track 1a TREC runs with the RETECO query and domain protocol."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path
from typing import Iterable

from baseline.artifacts import sha256_file


OFFICIAL_SCORER_PATH = Path(__file__).resolve().parent / "vendor" / "score_runs.py"
OFFICIAL_SCORER_SHA256 = "30d8c28e9fd1377011c3b886c1faefc409c8cfc07db8b39d81eb5f8291671e54"
MRR_CUTOFF = 100


def _load_official_scorer():
    if not OFFICIAL_SCORER_PATH.is_file():
        raise FileNotFoundError(f"pinned official scorer is missing: {OFFICIAL_SCORER_PATH}")
    actual_hash = sha256_file(OFFICIAL_SCORER_PATH)
    if actual_hash != OFFICIAL_SCORER_SHA256:
        raise RuntimeError(
            f"pinned official scorer hash mismatch: expected {OFFICIAL_SCORER_SHA256}, got {actual_hash}"
        )
    spec = importlib.util.spec_from_file_location("reteco_pinned_score_runs", OFFICIAL_SCORER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load pinned official scorer: {OFFICIAL_SCORER_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    seen: set[tuple[str, str]] = set()
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, start=1):
            if not raw.strip():
                continue
            fields = raw.split()
            if len(fields) != 4:
                raise ValueError(f"{path}:{line_number}: expected 4 qrels columns")
            qid, iteration, docid, raw_rel = fields
            try:
                relevance = int(raw_rel)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: relevance must be integer") from exc
            if iteration != "0" or relevance not in (0, 1):
                raise ValueError(f"{path}:{line_number}: expected iteration 0 and binary relevance")
            if (qid, docid) in seen:
                raise ValueError(f"{path}:{line_number}: duplicate qrels document {docid!r}")
            seen.add((qid, docid))
            qrels.setdefault(qid, {})
            if relevance:
                qrels[qid][docid] = relevance
    return qrels


def parse_run(path: str | Path) -> dict[str, list[str]]:
    rows: dict[str, list[tuple[int, float, str]]] = {}
    seen_docs: dict[str, set[str]] = {}
    seen_ranks: dict[str, set[int]] = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, start=1):
            if not raw.strip():
                continue
            fields = raw.split()
            if len(fields) != 6:
                raise ValueError(f"{path}:{line_number}: expected 6 TREC columns")
            qid, marker, docid, raw_rank, raw_score, _tag = fields
            if marker != "Q0":
                raise ValueError(f"{path}:{line_number}: expected Q0 marker")
            try:
                rank, score = int(raw_rank), float(raw_score)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: invalid rank or score") from exc
            if rank < 1 or not math.isfinite(score):
                raise ValueError(f"{path}:{line_number}: rank must be positive and score finite")
            if docid in seen_docs.setdefault(qid, set()):
                raise ValueError(f"{path}:{line_number}: duplicate document {docid!r} for {qid!r}")
            if rank in seen_ranks.setdefault(qid, set()):
                raise ValueError(f"{path}:{line_number}: duplicate rank {rank} for {qid!r}")
            seen_docs[qid].add(docid)
            seen_ranks[qid].add(rank)
            rows.setdefault(qid, []).append((rank, score, docid))

    result: dict[str, list[str]] = {}
    for qid, entries in rows.items():
        entries.sort(key=lambda item: item[0])
        scores = [entry[1] for entry in entries]
        if any(left < right for left, right in zip(scores, scores[1:])):
            raise ValueError(f"{path}: scores increase with rank for {qid!r}")
        result[qid] = [docid for _, _, docid in entries]
    return result


def ndcg_at_k(ranked_docids: Iterable[str], relevant_docids: set[str], k: int = 10) -> float:
    if k < 1:
        raise ValueError("k must be positive")
    ranked = list(ranked_docids)[:k]
    dcg = sum(1.0 / math.log2(index + 2) for index, docid in enumerate(ranked) if docid in relevant_docids)
    ideal_count = min(len(relevant_docids), k)
    idcg = sum(1.0 / math.log2(index + 2) for index in range(ideal_count))
    return dcg / idcg if idcg else 0.0


def recall_at_k(ranked_docids: Iterable[str], relevant_docids: set[str], k: int = 100) -> float:
    if not relevant_docids:
        return 0.0
    return len(set(list(ranked_docids)[:k]) & relevant_docids) / len(relevant_docids)


def mean_reciprocal_rank(
    ranked_docids: Iterable[str], relevant_docids: set[str], k: int = MRR_CUTOFF
) -> float:
    if k < 1:
        raise ValueError("k must be positive")
    for index, docid in enumerate(ranked_docids, start=1):
        if index > k:
            break
        if docid in relevant_docids:
            return 1.0 / index
    return 0.0


def aggregate_domains(
    domain_scores: dict[str, list[float]], expected_domains: Iterable[str] | None = None
) -> dict[str, float | int]:
    domains = list(expected_domains) if expected_domains is not None else sorted(domain_scores)
    if not domains:
        raise ValueError("no domains to aggregate")
    means: list[float] = []
    query_values: list[float] = []
    for domain in domains:
        values = domain_scores.get(domain, [])
        if not values:
            raise ValueError(f"domain {domain!r} has no scored topics")
        means.append(sum(values) / len(values))
        query_values.extend(values)
    return {
        "macro_ndcg@10": sum(means) / len(means),
        "query_mean_ndcg@10": sum(query_values) / len(query_values),
        "num_domains": len(domains),
        "num_topics": len(query_values),
    }


def _file_rank_ndcg(qrels: dict[str, dict[str, int]], run: dict[str, list[str]], qids: list[str]) -> dict[str, float]:
    try:
        import pytrec_eval
    except ImportError as exc:
        raise RuntimeError("pytrec_eval is required for official scoring; install requirements-baseline.txt") from exc
    trec_run = {qid: {docid: float(-rank) for rank, docid in enumerate(run.get(qid, []), 1)} for qid in qids}
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.100", "recip_rank"})
    scored = evaluator.evaluate(trec_run)
    return {qid: scored.get(qid, {}).get("ndcg_cut_10", 0.0) for qid in qids}


def score_domain(
    run_path: str | Path,
    qrels_path: str | Path,
    topic_ids: Iterable[str],
    valid_docids: set[str] | None = None,
) -> tuple[list[dict[str, object]], dict[str, float]]:
    qrels = parse_qrels(qrels_path)
    run = parse_run(run_path)
    qids = [str(qid) for qid in topic_ids]
    if len(qids) != len(set(qids)):
        raise ValueError("duplicate expected topic ids")
    if not qids:
        raise ValueError("topic list is empty")
    unknown_topics = set(run) - set(qids)
    if unknown_topics:
        raise ValueError(f"run contains unknown topic ids: {sorted(unknown_topics)[:5]}")
    no_qrels = set(qids) - set(qrels)
    if no_qrels:
        raise ValueError(f"topics missing from qrels: {sorted(no_qrels)[:5]}")
    extra_qrels = set(qrels) - set(qids)
    if extra_qrels:
        raise ValueError(f"unexpected qrels topic ids: {sorted(extra_qrels)[:5]}")
    if valid_docids is not None:
        unknown_gold = {docid for docs in qrels.values() for docid in docs} - valid_docids
        if unknown_gold:
            raise ValueError(f"qrels document ids missing from corpus: {sorted(unknown_gold)[:5]}")
    present_qids = set(run)
    dropped = {qid: 0 for qid in qids}
    if valid_docids is not None:
        for qid in qids:
            original = run.get(qid, [])
            run[qid] = [docid for docid in original if docid in valid_docids]
            dropped[qid] = len(original) - len(run[qid])

    official_scorer = _load_official_scorer()
    try:
        import pytrec_eval
    except ImportError as exc:
        raise RuntimeError("pytrec_eval is required for official scoring; install requirements-baseline.txt") from exc
    corpus = valid_docids if valid_docids is not None else {docid for docs in run.values() for docid in docs}
    official_run, official_counts = official_scorer.read_run(run_path, set(qids), corpus)
    official_per_query = (
        pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"}).evaluate(official_run)
        if official_run else {}
    )
    official = {qid: official_per_query.get(qid, {}).get("ndcg_cut_10", 0.0) for qid in qids}
    file_rank = _file_rank_ndcg(qrels, run, qids)
    records = []
    for qid in qids:
        relevant = set(qrels[qid])
        ranked = run.get(qid, [])
        records.append({
            "qid": qid,
            "ndcg@10": official[qid],
            "ndcg_file_rank@10": file_rank[qid],
            "recall@100": recall_at_k(ranked, relevant, 100),
            "mrr@100": mean_reciprocal_rank(ranked, relevant),
            "num_relevant": len(relevant),
            "num_returned": len(ranked),
            "missing_from_run": int(qid not in present_qids),
            "unknown_docids_dropped": dropped[qid],
        })
    metrics = {
        "ndcg@10": sum(float(row["ndcg@10"]) for row in records) / len(records),
        "recall@100": sum(float(row["recall@100"]) for row in records) / len(records),
        "mrr@100": sum(float(row["mrr@100"]) for row in records) / len(records),
    }
    metrics["file_rank_ndcg@10"] = sum(float(row["ndcg_file_rank@10"]) for row in records) / len(records)
    differences = [abs(float(row["ndcg@10"]) - float(row["ndcg_file_rank@10"])) for row in records]
    metrics["max_official_file_rank_abs_diff"] = max(differences, default=0.0)
    metrics["official_scorer_diagnostics"] = official_counts
    metrics["num_topics"] = len(qids)
    metrics["unknown_docids_dropped"] = sum(dropped.values())
    metrics["run_coverage"] = len(present_qids) / len(qids)
    return records, metrics


def _topic_ids(path: Path) -> list[str]:
    return [str(json.loads(line)["id"]) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _corpus_docids(path: Path) -> set[str]:
    docids = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                docids.add(str(json.loads(line)["id"]))
    return docids


def score_experiment(data_dir: Path, run_dir: Path, split: str, domains: list[str] | None = None):
    from baseline.data_check import DOMAINS

    track_dir = data_dir / "track1_tempo"
    selected = list(DOMAINS) if domains is None else domains
    if not selected or len(selected) != len(set(selected)) or set(selected) - set(DOMAINS):
        raise ValueError("domains must be a nonempty unique subset of the 13 official domains")
    domain_scores: dict[str, list[float]] = {}
    domain_metrics: dict[str, dict[str, float]] = {}
    query_rows: list[dict[str, object]] = []
    for domain in selected:
        domain_dir = track_dir / domain
        topic_ids = _topic_ids(domain_dir / f"examples_{split}.jsonl")
        run_path = run_dir / domain / f"run_1a_{split}.trec"
        if not run_path.is_file():
            raise FileNotFoundError(f"missing run file: {run_path}")
        rows, metrics = score_domain(
            run_path,
            domain_dir / f"qrels_{split}.txt",
            topic_ids,
            _corpus_docids(domain_dir / "documents.jsonl"),
        )
        domain_scores[domain] = [float(row["ndcg@10"]) for row in rows]
        domain_metrics[domain] = metrics
        for row in rows:
            row["domain"] = domain
        query_rows.extend(rows)

    macro = aggregate_domains(domain_scores, expected_domains=selected)
    macro["file_rank_macro_ndcg@10"] = sum(
        domain_metrics[domain]["file_rank_ndcg@10"] for domain in selected
    ) / len(selected)
    return selected, domain_metrics, query_rows, macro


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="RETECO v1.1 data root")
    parser.add_argument("--runs", type=Path, required=True, help="directory containing <domain>/run_1a_<split>.trec")
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    parser.add_argument("--domains", nargs="+", help="optional domain subset for smoke tests")
    parser.add_argument("--out", type=Path, required=True, help="directory for metrics and CSV outputs")
    args = parser.parse_args()
    domains, domain_metrics, query_rows, macro = score_experiment(args.data, args.runs, args.split, args.domains)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"per_domain_{args.split}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["domain", "ndcg@10", "file_rank_ndcg@10", "recall@100", "mrr@100", "num_topics", "run_coverage", "max_official_file_rank_abs_diff", "unknown_docids_dropped", "official_scorer_diagnostics"])
        writer.writeheader()
        for domain in domains:
            metrics = domain_metrics[domain]
            writer.writerow({
                "domain": domain,
                **{key: value for key, value in metrics.items() if key != "official_scorer_diagnostics"},
                "official_scorer_diagnostics": json.dumps(metrics["official_scorer_diagnostics"], sort_keys=True),
            })
    with (args.out / f"per_query_{args.split}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(query_rows[0]))
        writer.writeheader()
        writer.writerows(query_rows)
    result = {"split": args.split, "domains": domains, "per_domain": domain_metrics, "macro": macro,
              "protocol": {"schema_version": 2, "ranking_policy": "official_score_descending_then_docid_descending",
                           "official_scorer_sha256": OFFICIAL_SCORER_SHA256,
                           "file_rank_policy": "cross_check_only",
                           "primary_metric": "ndcg@10", "auxiliary_mrr_depth": MRR_CUTOFF,
                           "aggregation": "equal_mean_of_domain_query_means", "missing_queries": "zero",
                           "unknown_docids": "drop_and_count", "duplicate_docids": "reject"}}
    (args.out / f"metrics_{args.split}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["macro"], indent=2))


if __name__ == "__main__":
    main()
