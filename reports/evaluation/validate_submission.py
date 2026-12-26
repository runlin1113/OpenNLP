"""Member D submission format validator for RETECO Track 1a runs.

Checks a complete submission directory laid out like the official scorer
expects::

    <runs>/<domain>/run_1a_<split>.trec      (13 domains)

against the RETECO release layout::

    <data>/track1_tempo/<domain>/examples_<split>.jsonl   (official query ids)
    <data>/track1_tempo/<domain>/documents.jsonl          (official document ids)

Rejected inputs (exit status 1):
  * MISSING_RUN_FILE / MALFORMED_LINE / UNKNOWN_QUERY
  * MISSING_QUERY        an official query has no line in its domain run
  * WRONG_DOMAIN_DOC     a document id is not in this domain's corpus
  * DUPLICATE_DOC        the same document id appears twice for one query
  * BAD_RANK             rank is not a positive integer, is duplicated, or is
                         not the contiguous sequence 1..n
  * BAD_SCORE            score is unparsable, NaN or infinite
  * SCORE_ORDER          scores increase with rank (official scoring reads the
                         score column, so this silently reverses the ranking)
  * BAD_DEPTH            (only with --expected-depth) wrong number of rows per query

Warnings (exit status stays 0):
  * SCORE_TIE            adjacent documents share a score; the official scorer
                         breaks ties by document id, which may reorder them

Only the Python standard library is used, so any teammate can run the checker
without the ranking virtual environment.

Usage::

    python reports/evaluation/validate_submission.py --runs results/replay_dev/runs/Main --data data/raw/reteco_v1.1 --split dev
    python reports/evaluation/validate_submission.py --runs runs/Main --data data/raw/reteco_v1.1 --split dev --expected-depth 100 --report validation_report.json

Exit status: 0 = accepted (warnings allowed), 1 = rejected, 2 = bad arguments
or missing data/run directory.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

DOMAINS: tuple[str, ...] = (
    "bitcoin",
    "cardano",
    "economics",
    "genealogy",
    "history",
    "hsm",
    "iota",
    "law",
    "monero",
    "politics",
    "quant",
    "travel",
    "workplace",
)
SPLIT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
TRACK_DIR = "track1_tempo"


class InputError(RuntimeError):
    """Raised when the validator cannot read its inputs at all."""


def run_filename(split: str) -> str:
    return f"run_1a_{split}.trec"


def load_expected_queries(data_root: Path, split: str, domain: str) -> list[str]:
    path = data_root / TRACK_DIR / domain / f"examples_{split}.jsonl"
    if not path.is_file():
        raise InputError(f"official query file not found: {path}")
    queries: list[str] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, start=1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
                qid = str(record["id"])
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise InputError(f"{path}:{line_number}: invalid query record: {exc}") from exc
            if qid in seen:
                raise InputError(f"{path}:{line_number}: duplicate query id {qid!r}")
            seen.add(qid)
            queries.append(qid)
    if not queries:
        raise InputError(f"{path}: no official queries")
    return queries


def load_corpus_ids(data_root: Path, domain: str) -> set[str]:
    path = data_root / TRACK_DIR / domain / "documents.jsonl"
    if not path.is_file():
        raise InputError(f"official corpus file not found: {path}")
    docids: set[str] = set()
    with path.open(encoding="utf-8") as stream:
        for line_number, raw in enumerate(stream, start=1):
            if not raw.strip():
                continue
            try:
                docids.add(str(json.loads(raw)["id"]))
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise InputError(f"{path}:{line_number}: invalid document record: {exc}") from exc
    if not docids:
        raise InputError(f"{path}: empty corpus")
    return docids


class Collector:
    """Collects bounded error/warning records while keeping exact counts."""

    def __init__(self, max_records: int) -> None:
        self.max_records = max_records
        self.errors: list[dict[str, object]] = []
        self.warnings: list[dict[str, object]] = []
        self.error_count = 0
        self.warning_count = 0

    def error(self, code: str, domain: str, file: str, line: int | None, qid: str | None, detail: str) -> None:
        self.error_count += 1
        if len(self.errors) < self.max_records:
            self.errors.append({"code": code, "domain": domain, "file": file, "line": line, "qid": qid, "detail": detail})

    def warn(self, code: str, domain: str, file: str, line: int | None, qid: str | None, detail: str) -> None:
        self.warning_count += 1
        if len(self.warnings) < self.max_records:
            self.warnings.append({"code": code, "domain": domain, "file": file, "line": line, "qid": qid, "detail": detail})


def validate_domain(
    domain: str,
    runs_dir: Path,
    split: str,
    expected_queries: list[str],
    corpus_ids: set[str],
    collector: Collector,
    expected_depth: int | None,
) -> dict[str, object]:
    """Validate one domain run file and return its statistics."""
    filename = run_filename(split)
    path = runs_dir / domain / filename
    rel = f"{domain}/{filename}"
    stats: dict[str, object] = {
        "file": rel,
        "expected_queries": len(expected_queries),
        "queries_present": 0,
        "missing_queries": 0,
        "unknown_queries": 0,
        "rows": 0,
        "malformed_lines": 0,
        "duplicate_docs": 0,
        "wrong_domain_docs": 0,
        "bad_ranks": 0,
        "bad_scores": 0,
        "score_order_violations": 0,
        "score_ties": 0,
    }
    if not path.is_file():
        collector.error("MISSING_RUN_FILE", domain, rel, None, None, f"expected run file not found: {path}")
        stats["missing_queries"] = len(expected_queries)
        return stats

    expected_set = set(expected_queries)
    entries: dict[str, list[tuple[int, float, str, int]]] = {}
    row_counts: dict[str, int] = {}
    seen_docs: dict[str, set[str]] = {}
    seen_ranks: dict[str, set[int]] = {}
    invalid_rank_qids: set[str] = set()
    duplicate_rank_qids: set[str] = set()
    unknown_reported: set[str] = set()

    try:
        stream = path.open(encoding="utf-8", errors="strict")
    except OSError as exc:
        raise InputError(f"cannot open run file {path}: {exc}") from exc

    with stream:
        for line_number, raw in enumerate(stream, start=1):
            if not raw.strip():
                continue
            stats["rows"] = int(stats["rows"]) + 1
            fields = raw.split()
            if len(fields) != 6:
                stats["malformed_lines"] = int(stats["malformed_lines"]) + 1
                collector.error("MALFORMED_LINE", domain, rel, line_number, None, f"expected 6 TREC columns, found {len(fields)}")
                continue
            qid, marker, docid, raw_rank, raw_score, _tag = fields
            if marker != "Q0":
                stats["malformed_lines"] = int(stats["malformed_lines"]) + 1
                collector.error("MALFORMED_LINE", domain, rel, line_number, qid, f"second column must be 'Q0', found {marker!r}")
                continue

            row_counts[qid] = row_counts.get(qid, 0) + 1

            if qid not in expected_set and qid not in unknown_reported:
                unknown_reported.add(qid)
                stats["unknown_queries"] = int(stats["unknown_queries"]) + 1
                collector.error("UNKNOWN_QUERY", domain, rel, line_number, qid, f"query id is not an official {domain!r} {split!r} query")

            rank: int | None
            try:
                rank = int(raw_rank)
                if rank < 1:
                    raise ValueError
            except ValueError:
                rank = None
                invalid_rank_qids.add(qid)
                stats["bad_ranks"] = int(stats["bad_ranks"]) + 1
                collector.error("BAD_RANK", domain, rel, line_number, qid, f"rank must be a positive integer, found {raw_rank!r}")

            score: float | None
            try:
                score = float(raw_score)
            except ValueError:
                score = None
            if score is None or not math.isfinite(score):
                score = None
                stats["bad_scores"] = int(stats["bad_scores"]) + 1
                collector.error("BAD_SCORE", domain, rel, line_number, qid, f"score must be a finite number, found {raw_score!r}")

            docs = seen_docs.setdefault(qid, set())
            if docid in docs:
                stats["duplicate_docs"] = int(stats["duplicate_docs"]) + 1
                collector.error("DUPLICATE_DOC", domain, rel, line_number, qid, f"document {docid!r} repeated for query {qid!r}")
            docs.add(docid)

            if docid not in corpus_ids:
                stats["wrong_domain_docs"] = int(stats["wrong_domain_docs"]) + 1
                collector.error("WRONG_DOMAIN_DOC", domain, rel, line_number, qid, f"document {docid!r} is not in the {domain!r} corpus")

            if rank is not None:
                ranks = seen_ranks.setdefault(qid, set())
                if rank in ranks:
                    duplicate_rank_qids.add(qid)
                    stats["bad_ranks"] = int(stats["bad_ranks"]) + 1
                    collector.error("BAD_RANK", domain, rel, line_number, qid, f"rank {rank} repeated for query {qid!r}")
                ranks.add(rank)

            if rank is not None and score is not None:
                entries.setdefault(qid, []).append((rank, score, docid, line_number))

    present = {qid for qid in row_counts if qid in expected_set}
    stats["queries_present"] = len(present)
    missing = [qid for qid in expected_queries if qid not in present]
    stats["missing_queries"] = len(missing)
    for qid in missing:
        collector.error("MISSING_QUERY", domain, rel, None, qid, f"official query {qid!r} has no line in {rel}")

    for qid in sorted(present):
        ranks = seen_ranks.get(qid, set())
        if qid not in duplicate_rank_qids and qid not in invalid_rank_qids:
            ordered_ranks = sorted(ranks)
            if ordered_ranks != list(range(1, len(ordered_ranks) + 1)):
                first_gap = next(rank for rank in range(1, len(ordered_ranks) + 1) if rank not in ranks)
                stats["bad_ranks"] = int(stats["bad_ranks"]) + 1
                collector.error(
                    "BAD_RANK",
                    domain,
                    rel,
                    None,
                    qid,
                    f"ranks for query {qid!r} are not the contiguous sequence 1..{len(ordered_ranks)} (first gap at {first_gap})",
                )
        if expected_depth is not None and row_counts[qid] != expected_depth:
            collector.error("BAD_DEPTH", domain, rel, None, qid, f"query {qid!r} has {row_counts[qid]} rows, expected {expected_depth}")
        ordered = sorted(entries.get(qid, []), key=lambda item: item[0])
        for (prev_rank, prev_score, _, _), (next_rank, next_score, _, next_line) in zip(ordered, ordered[1:]):
            if next_score > prev_score:
                stats["score_order_violations"] = int(stats["score_order_violations"]) + 1
                collector.error(
                    "SCORE_ORDER",
                    domain,
                    rel,
                    next_line,
                    qid,
                    f"score increases from rank {prev_rank} ({prev_score!r}) to rank {next_rank} ({next_score!r}); official scoring reads score descending",
                )
                break
            if next_score == prev_score:
                stats["score_ties"] = int(stats["score_ties"]) + 1
                collector.warn(
                    "SCORE_TIE",
                    domain,
                    rel,
                    next_line,
                    qid,
                    f"ranks {prev_rank} and {next_rank} share score {prev_score!r}; official tie-break uses document id",
                )
    return stats


def validate(
    runs_dir: Path,
    data_root: Path,
    split: str,
    domains: tuple[str, ...],
    expected_depth: int | None,
    max_records: int,
) -> dict[str, object]:
    if not runs_dir.is_dir():
        raise InputError(f"runs directory not found: {runs_dir}")
    if not data_root.is_dir():
        raise InputError(f"data root not found: {data_root}")
    collector = Collector(max_records)
    per_domain: dict[str, dict[str, object]] = {}
    expected_total = 0
    present_total = 0
    rows_total = 0
    for domain in domains:
        expected_queries = load_expected_queries(data_root, split, domain)
        corpus_ids = load_corpus_ids(data_root, domain)
        try:
            stats = validate_domain(domain, runs_dir, split, expected_queries, corpus_ids, collector, expected_depth)
        except UnicodeDecodeError as exc:
            raise InputError(f"run file for domain {domain!r} is not valid UTF-8: {exc}") from exc
        per_domain[domain] = stats
        expected_total += len(expected_queries)
        present_total += int(stats["queries_present"])
        rows_total += int(stats["rows"])
        print(
            f"[{domain:<9}] queries {stats['queries_present']:>4}/{stats['expected_queries']:<4} rows={stats['rows']:>6} "
            f"missing={stats['missing_queries']} unknown={stats['unknown_queries']} dup_doc={stats['duplicate_docs']} "
            f"wrong_doc={stats['wrong_domain_docs']} bad_rank={stats['bad_ranks']} bad_score={stats['bad_scores']} "
            f"order={stats['score_order_violations']} ties={stats['score_ties']}",
            flush=True,
        )
    return {
        "split": split,
        "runs_dir": str(runs_dir),
        "data_root": str(data_root),
        "domains_checked": list(domains),
        "expected_depth": expected_depth,
        "summary": {
            "domains": len(domains),
            "expected_queries": expected_total,
            "queries_present": present_total,
            "total_rows": rows_total,
            "errors": collector.error_count,
            "warnings": collector.warning_count,
        },
        "per_domain": per_domain,
        "errors": collector.errors,
        "warnings": collector.warnings,
        "errors_truncated": collector.error_count > len(collector.errors),
        "warnings_truncated": collector.warning_count > len(collector.warnings),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True, help="directory containing <domain>/run_1a_<split>.trec")
    parser.add_argument("--data", type=Path, required=True, help="RETECO v1.1 data root containing track1_tempo/")
    parser.add_argument("--split", default="dev", help="split name used in examples_<split>.jsonl and run_1a_<split>.trec (default dev)")
    parser.add_argument("--domains", nargs="+", default=list(DOMAINS), help="domains to check (default: all 13)")
    parser.add_argument("--expected-depth", type=int, default=None, help="optional required number of rows per query (e.g. 100)")
    parser.add_argument("--report", type=Path, default=None, help="optional path for a JSON validation report")
    parser.add_argument("--max-records", type=int, default=200, help="maximum error/warning records stored in the report (default 200)")
    args = parser.parse_args(argv)

    if not SPLIT_PATTERN.match(args.split):
        parser.error("--split must match [A-Za-z0-9][A-Za-z0-9_-]*")
    if args.expected_depth is not None and args.expected_depth < 1:
        parser.error("--expected-depth must be positive")
    if args.max_records < 1:
        parser.error("--max-records must be positive")
    selected = tuple(dict.fromkeys(args.domains))
    unknown_domains = [domain for domain in selected if domain not in DOMAINS]
    if unknown_domains:
        parser.error(f"unknown domains: {unknown_domains}; allowed: {list(DOMAINS)}")

    try:
        report = validate(args.runs, args.data, args.split, selected, args.expected_depth, args.max_records)
    except InputError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    summary = report["summary"]
    print()
    print(
        f"summary: domains={summary['domains']} queries={summary['queries_present']}/{summary['expected_queries']} "
        f"rows={summary['total_rows']} errors={summary['errors']} warnings={summary['warnings']}"
    )
    if report["errors"]:
        print("\nfirst errors:")
        for item in report["errors"][:20]:
            location = f"{item['file']}:{item['line']}" if item["line"] is not None else str(item["file"])
            print(f"  [{item['code']}] {location} qid={item['qid']} -- {item['detail']}")
        if report["errors_truncated"]:
            print(f"  ... {summary['errors'] - len(report['errors'])} more error(s) not stored")
    if report["warnings"]:
        print("\nfirst warnings:")
        for item in report["warnings"][:10]:
            location = f"{item['file']}:{item['line']}" if item["line"] is not None else str(item["file"])
            print(f"  [{item['code']}] {location} qid={item['qid']} -- {item['detail']}")

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nreport written to {args.report}")

    if report["errors"]:
        print(f"\nREJECTED: {summary['errors']} error(s) found", file=sys.stderr)
        return 1
    print("\nACCEPTED: no blocking format errors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
