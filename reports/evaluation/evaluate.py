"""Member D independent replay of the published RETECO Track 1a dev evidence.

Inputs (read-only, under rerank/evidence/20261223/ by default):
    dev_queries.csv, dev_domains.csv, dev_summary.csv, dev_pairs.csv,
    metrics_dev.json, audit.json

Outputs (under reports/evaluation/ by default):
    domains.csv         per-domain means, Main-minus-control deltas, recall and error counts
    paired.csv          per-(control, domain, qid) paired differences and outcomes
    error_analysis.csv  query-level error categories (recall / ranking / hit changes)
    error_cases.csv     positive and negative history cases selected by a fixed rule
    paired_tests.csv    recomputed primary comparisons (written by bootstrap.py)

The script never edits the published evidence.  Every check compares a
recomputed value with the published table and fails loudly with the field
name and both values when they disagree.  Exit status: 0 = all checks pass,
1 = at least one mismatch, 2 = invalid input or missing file.

Usage (from the repository root, inside the project virtual environment):

    python reports/evaluation/evaluate.py
    python reports/evaluation/evaluate.py --evidence rerank/evidence/20261223 --out reports/evaluation
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bootstrap  # noqa: E402  (local module next to this script)

DOMAINS = bootstrap.DOMAINS
PRIMARY_CONTROLS = bootstrap.PRIMARY_CONTROLS
METHODS: tuple[str, ...] = ("Source", "R3", "NoContext", "Main")
EXPECTED_QUERIES = 519
TOL = 1e-12
DIAGNOSTIC_KEYS: tuple[str, ...] = (
    "malformed_lines",
    "unknown_topics",
    "duplicate_documents",
    "unknown_documents",
    "duplicate_ranks",
    "rank_score_disagreements",
)
DEFAULT_EVIDENCE = bootstrap.DEFAULT_EVIDENCE


class ReplayError(ValueError):
    """Raised when evidence files are missing, malformed or inconsistent."""


# --------------------------------------------------------------------------- #
# Loading and validation
# --------------------------------------------------------------------------- #

def read_csv(path: Path, required: set[str], *, allow_empty: bool = False) -> list[dict[str, str]]:
    if not path.is_file():
        raise ReplayError(f"evidence file not found: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ReplayError(f"empty CSV: {path}")
        missing = required - set(reader.fieldnames)
        if missing:
            raise ReplayError(f"{path}: missing columns {sorted(missing)}")
        rows = list(reader)
    if not rows and not allow_empty:
        raise ReplayError(f"{path}: no data rows")
    return rows


def parse_float(value: str, context: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ReplayError(f"{context}: not a number: {value!r}") from exc
    if not math.isfinite(number):
        raise ReplayError(f"{context}: non-finite value {value!r}")
    return number


def parse_int(value: str, context: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ReplayError(f"{context}: not an integer: {value!r}") from exc
    return number


def load_dev_queries(path: Path) -> list[dict[str, str]]:
    required = {"domain", "qid", "pool_hits", *METHODS, "Source_recall", "Main_recall"}
    rows = read_csv(path, required)
    if len(rows) != EXPECTED_QUERIES:
        raise ReplayError(f"{path}: expected {EXPECTED_QUERIES} query rows, found {len(rows)}")
    seen: set[tuple[str, str]] = set()
    for index, row in enumerate(rows, start=2):
        context = f"{path}:{index}"
        if row["domain"] not in DOMAINS:
            raise ReplayError(f"{context}: unknown domain {row['domain']!r}")
        key = (row["domain"], row["qid"])
        if key in seen:
            raise ReplayError(f"{context}: duplicate (domain, qid) {key}")
        seen.add(key)
        if parse_int(row["pool_hits"], f"{context} pool_hits") < 0:
            raise ReplayError(f"{context}: pool_hits must be non-negative")
        for method in METHODS:
            value = parse_float(row[method], f"{context} {method}")
            if not 0.0 <= value <= 1.0:
                raise ReplayError(f"{context}: {method} outside [0, 1]: {value!r}")
        for column in ("Source_recall", "Main_recall"):
            value = parse_float(row[column], f"{context} {column}")
            if not 0.0 <= value <= 1.0:
                raise ReplayError(f"{context}: {column} outside [0, 1]: {value!r}")
    return rows


def load_summary(path: Path) -> dict[str, dict[str, str]]:
    rows = read_csv(path, {"method", "ndcg", "file_rank", "recall100", "mrr100", "micro", "hit10"})
    summary: dict[str, dict[str, str]] = {}
    for row in rows:
        method = row["method"]
        if method in summary:
            raise ReplayError(f"{path}: duplicate method {method!r}")
        summary[method] = row
    missing = set(METHODS) - set(summary)
    if missing:
        raise ReplayError(f"{path}: missing methods {sorted(missing)}")
    return summary


def load_domains(path: Path) -> dict[str, dict[str, str]]:
    rows = read_csv(path, {"domain", "queries", *METHODS})
    domains: dict[str, dict[str, str]] = {}
    for row in rows:
        domain = row["domain"]
        if domain not in DOMAINS:
            raise ReplayError(f"{path}: unknown domain {domain!r}")
        if domain in domains:
            raise ReplayError(f"{path}: duplicate domain {domain!r}")
        domains[domain] = row
    if set(domains) != set(DOMAINS):
        raise ReplayError(f"{path}: expected 13 domains, found {sorted(domains)}")
    return domains


def load_pairs(path: Path) -> dict[str, dict[str, str]]:
    rows = read_csv(path, set(bootstrap.PUBLISHED_COLUMNS))
    pairs: dict[str, dict[str, str]] = {}
    for row in rows:
        control = row["control"]
        if control in pairs:
            raise ReplayError(f"{path}: duplicate control {control!r}")
        pairs[control] = row
    missing = set(PRIMARY_CONTROLS) - set(pairs)
    if missing:
        raise ReplayError(f"{path}: missing primary controls {sorted(missing)}")
    return pairs


def load_metrics(path: Path) -> dict:
    if not path.is_file():
        raise ReplayError(f"evidence file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ReplayError(f"{path}: invalid JSON: {exc}") from exc
    for key in ("split", "domains", "per_domain", "macro"):
        if key not in data:
            raise ReplayError(f"{path}: missing top-level key {key!r}")
    if data["split"] != "dev":
        raise ReplayError(f"{path}: split is {data['split']!r}, expected 'dev'")
    if list(data["domains"]) != list(DOMAINS):
        raise ReplayError(f"{path}: domain list differs from canonical order: {data['domains']}")
    if set(data["per_domain"]) != set(DOMAINS):
        raise ReplayError(f"{path}: per_domain keys differ from the 13 domains")
    return data


def load_audit(path: Path) -> dict:
    if not path.is_file():
        raise ReplayError(f"evidence file not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ReplayError(f"{path}: invalid JSON: {exc}") from exc


# --------------------------------------------------------------------------- #
# Recompute helpers
# --------------------------------------------------------------------------- #

def domain_mean(rows: list[dict[str, str]], domain: str, column: str) -> float:
    values = [float(row[column]) for row in rows if row["domain"] == domain]
    if not values:
        raise ReplayError(f"no rows for domain {domain!r}")
    return math.fsum(values) / len(values)


def macro_mean(rows: list[dict[str, str]], column: str) -> float:
    """Equal mean of the 13 domain query means (canonical domain order)."""
    return math.fsum(domain_mean(rows, domain, column) for domain in DOMAINS) / len(DOMAINS)


def build_domain_rows(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    table: list[dict[str, object]] = []
    for domain in DOMAINS:
        subset = [row for row in rows if row["domain"] == domain]
        means = {method: math.fsum(float(row[method]) for row in subset) / len(subset) for method in METHODS}
        recall = math.fsum(float(row["Main_recall"]) for row in subset) / len(subset)
        pool_empty = sum(1 for row in subset if int(row["pool_hits"]) == 0)
        ranking_fail = sum(1 for row in subset if int(row["pool_hits"]) > 0 and float(row["Main"]) == 0.0)
        ranking_success = sum(1 for row in subset if float(row["Main"]) > 0.0)
        gained = sum(1 for row in subset if float(row["NoContext"]) == 0.0 and float(row["Main"]) > 0.0)
        lost = sum(1 for row in subset if float(row["NoContext"]) > 0.0 and float(row["Main"]) == 0.0)
        table.append({
            "domain": domain,
            "queries": len(subset),
            "Source": repr(means["Source"]),
            "R3": repr(means["R3"]),
            "NoContext": repr(means["NoContext"]),
            "Main": repr(means["Main"]),
            "delta_Source": repr(means["Main"] - means["Source"]),
            "delta_R3": repr(means["Main"] - means["R3"]),
            "delta_NoContext": repr(means["Main"] - means["NoContext"]),
            "recall100": repr(recall),
            "pool_empty": pool_empty,
            "ranking_fail": ranking_fail,
            "ranking_success": ranking_success,
            "gained_hit10_vs_NoContext": gained,
            "lost_hit10_vs_NoContext": lost,
        })
    return table


def build_paired_rows(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    order = {domain: index for index, domain in enumerate(DOMAINS)}
    ordered = sorted(rows, key=lambda row: (order[row["domain"]], row["qid"]))
    table: list[dict[str, object]] = []
    for control in PRIMARY_CONTROLS:
        for row in ordered:
            main = float(row["Main"])
            other = float(row[control])
            diff = main - other
            outcome = "win" if diff > TOL else "loss" if diff < -TOL else "tie"
            table.append({
                "control": control,
                "domain": row["domain"],
                "qid": row["qid"],
                "pool_hits": int(row["pool_hits"]),
                "main": repr(main),
                "control_ndcg": repr(other),
                "diff": repr(diff),
                "outcome": outcome,
            })
    return table


def build_error_rows(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    total = len(rows)
    recall_fail = [row for row in rows if int(row["pool_hits"]) == 0]
    ranking_fail = [row for row in rows if int(row["pool_hits"]) > 0 and float(row["Main"]) == 0.0]
    ranking_success = [row for row in rows if float(row["Main"]) > 0.0]
    gained = [row for row in rows if float(row["NoContext"]) == 0.0 and float(row["Main"]) > 0.0]
    lost = [row for row in rows if float(row["NoContext"]) > 0.0 and float(row["Main"]) == 0.0]
    definitions = [
        (
            "recall_fail",
            "召回失败",
            "recall failure",
            "Top-100 contains no labeled positive (pool_hits == 0)",
            len(recall_fail),
            "Cannot be fixed by reranking a fixed pool.",
        ),
        (
            "ranking_fail",
            "排序失败",
            "ranking failure",
            "Top-100 has a labeled positive but top-10 has none (pool_hits > 0 and Main == 0)",
            len(ranking_fail),
            "Relevant document is in the pool but ranked below 10.",
        ),
        (
            "ranking_success",
            "排序成功",
            "ranking success",
            "Top-10 contains at least one labeled positive (Main > 0)",
            len(ranking_success),
            "Recall-failure + ranking-failure + ranking-success = 519.",
        ),
        (
            "relation_over_demotion_proxy",
            "关系误降（前十命中丢失代理）",
            "relation over-demotion (proxy)",
            "NoContext has a top-10 hit but Main does not (NoContext > 0 and Main == 0)",
            len(lost),
            "Query-level proxy only; document-level duplicate audit needs full runs, which are not in the public evidence.",
        ),
        (
            "gained_hit10",
            "新增前十命中",
            "gained top-10 hit",
            "NoContext has no top-10 hit but Main does (NoContext == 0 and Main > 0)",
            len(gained),
            "Paired with relation_over_demotion_proxy; net gain is gained minus lost.",
        ),
        (
            "net_hit10_gain",
            "净增前十命中",
            "net top-10 hit gain",
            "gained_hit10 - relation_over_demotion_proxy",
            len(gained) - len(lost),
            "Must equal hit10(Main) - hit10(NoContext).",
        ),
    ]
    return [
        {
            "code": code,
            "category": category,
            "label_en": label_en,
            "definition": definition,
            "count": count,
            "share_of_queries": repr(count / total),
            "note": note,
        }
        for code, category, label_en, definition, count, note in definitions
    ]


def build_cases(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Apply the documented case-selection rule: history domain, max/min Main-R3."""
    history = [row for row in rows if row["domain"] == "history"]
    if not history:
        raise ReplayError("no history rows to select cases from")
    positive = max(history, key=lambda row: float(row["Main"]) - float(row["R3"]))
    negative = min(history, key=lambda row: float(row["Main"]) - float(row["R3"]))
    cases = []
    for row, case_type, rule in (
        (positive, "positive_gain", "history domain, maximum Main - R3 nDCG@10"),
        (negative, "negative_drop", "history domain, minimum Main - R3 nDCG@10"),
    ):
        cases.append({
            "case_type": case_type,
            "selection_rule": rule,
            "domain": row["domain"],
            "qid": row["qid"],
            "pool_hits": int(row["pool_hits"]),
            "Source": repr(float(row["Source"])),
            "R3": repr(float(row["R3"])),
            "NoContext": repr(float(row["NoContext"])),
            "Main": repr(float(row["Main"])),
            "delta_Main_minus_R3": repr(float(row["Main"]) - float(row["R3"])),
        })
    return cases


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #

class Checks:
    def __init__(self) -> None:
        self.items: list[dict[str, object]] = []

    def add(self, check_id: str, description: str, passed: bool, detail: str) -> None:
        self.items.append({"id": check_id, "description": description, "passed": bool(passed), "detail": detail})

    def ok(self, check_id: str, description: str, detail: str) -> None:
        self.add(check_id, description, True, detail)

    def require(self, check_id: str, description: str, condition: bool, detail: str) -> None:
        self.add(check_id, description, condition, detail)

    @property
    def failed(self) -> list[dict[str, object]]:
        return [item for item in self.items if not item["passed"]]


def run_checks(
    rows: list[dict[str, str]],
    summary: dict[str, dict[str, str]],
    domains: dict[str, dict[str, str]],
    pairs: dict[str, dict[str, str]],
    metrics: dict,
    audit: dict,
    recomputed: dict[str, dict[str, float | int | str]],
    mismatches: list[str],
    max_diff: dict[str, float],
) -> Checks:
    checks = Checks()

    # C01 structure of the per-query table
    keys = {(row["domain"], row["qid"]) for row in rows}
    counts = {domain: sum(1 for row in rows if row["domain"] == domain) for domain in DOMAINS}
    checks.require(
        "C01",
        "dev_queries.csv has 519 rows, unique (domain, qid) keys and 13 domains",
        len(rows) == EXPECTED_QUERIES and len(keys) == EXPECTED_QUERIES and all(counts[d] > 0 for d in DOMAINS),
        f"rows={len(rows)} unique_keys={len(keys)} domains={len(counts)}",
    )
    mismatched_counts = {d: (counts[d], int(domains[d]["queries"])) for d in DOMAINS if counts[d] != int(domains[d]["queries"])}
    checks.require(
        "C02",
        "per-domain query counts match dev_domains.csv",
        not mismatched_counts and sum(counts.values()) == EXPECTED_QUERIES,
        f"counts={counts}" if not mismatched_counts else f"mismatch={mismatched_counts}",
    )

    # C03-C06 macro and per-domain means
    macro = {method: macro_mean(rows, method) for method in METHODS}
    macro_diff = {method: abs(macro[method] - float(summary[method]["ndcg"])) for method in METHODS}
    checks.require(
        "C03",
        "13-domain macro nDCG@10 recomputed from dev_queries.csv matches dev_summary.csv (Source, R3, NoContext, Main)",
        all(value <= TOL for value in macro_diff.values()),
        ", ".join(f"{method}={macro[method]!r} (diff {macro_diff[method]:.1e})" for method in METHODS),
    )
    metrics_macro = metrics["macro"]
    query_mean = math.fsum(float(row["Main"]) for row in rows) / len(rows)
    c04 = (
        abs(macro["Main"] - float(metrics_macro["macro_ndcg@10"])) <= TOL
        and abs(query_mean - float(metrics_macro["query_mean_ndcg@10"])) <= TOL
        and int(metrics_macro["num_domains"]) == len(DOMAINS)
        and int(metrics_macro["num_topics"]) == EXPECTED_QUERIES
        and abs(macro["Main"] - float(metrics_macro["file_rank_macro_ndcg@10"])) <= TOL
    )
    checks.require(
        "C04",
        "metrics_dev.json macro block matches recomputation (macro, query mean, file-rank macro, 13 domains, 519 topics)",
        c04,
        f"macro={macro['Main']!r} metrics={metrics_macro['macro_ndcg@10']!r} query_mean={query_mean!r} "
        f"file_rank={metrics_macro['file_rank_macro_ndcg@10']!r}",
    )
    domain_diffs: dict[str, float] = {}
    for domain in DOMAINS:
        for method in METHODS:
            mine = domain_mean(rows, domain, method)
            domain_diffs[f"{domain}.{method}"] = abs(mine - float(domains[domain][method]))
    worst_domain = max(domain_diffs, key=domain_diffs.get)
    checks.require(
        "C05",
        "per-domain means (13 domains x 4 methods) match dev_domains.csv",
        domain_diffs[worst_domain] <= TOL,
        f"max diff {domain_diffs[worst_domain]:.1e} at {worst_domain}",
    )
    per_domain_metric_diff = {
        domain: abs(domain_mean(rows, domain, "Main") - float(metrics["per_domain"][domain]["ndcg@10"]))
        for domain in DOMAINS
    }
    worst_metric = max(per_domain_metric_diff, key=per_domain_metric_diff.get)
    checks.require(
        "C06",
        "per-domain Main nDCG@10 matches metrics_dev.json per_domain",
        per_domain_metric_diff[worst_metric] <= TOL,
        f"max diff {per_domain_metric_diff[worst_metric]:.1e} at {worst_metric}",
    )

    # C07 Recall@100
    recall_mismatch = [row for row in rows if row["Source_recall"] != row["Main_recall"]]
    recall_macro = macro_mean(rows, "Main_recall")
    recall_domain_diff = {
        domain: abs(domain_mean(rows, domain, "Main_recall") - float(metrics["per_domain"][domain]["recall@100"]))
        for domain in DOMAINS
    }
    worst_recall = max(recall_domain_diff, key=recall_domain_diff.get)
    c07 = (
        not recall_mismatch
        and abs(recall_macro - float(summary["Main"]["recall100"])) <= TOL
        and abs(recall_macro - float(summary["Source"]["recall100"])) <= TOL
        and recall_domain_diff[worst_recall] <= TOL
    )
    checks.require(
        "C07",
        "Source_recall == Main_recall on all 519 rows and macro Recall@100 matches dev_summary.csv and metrics_dev.json",
        c07,
        f"mismatched_rows={len(recall_mismatch)} macro={recall_macro!r} summary={summary['Main']['recall100']!r} "
        f"max_domain_diff={recall_domain_diff[worst_recall]:.1e}",
    )

    # C08 hit10 counts
    hit10 = {method: sum(1 for row in rows if float(row[method]) > 0.0) for method in METHODS}
    hit10_diff = {method: (hit10[method], int(summary[method]["hit10"])) for method in METHODS if hit10[method] != int(summary[method]["hit10"])}
    checks.require(
        "C08",
        "queries with a top-10 hit (nDCG@10 > 0) match dev_summary.csv hit10",
        not hit10_diff,
        ", ".join(f"{method}={hit10[method]}" for method in METHODS) + (f"; mismatch={hit10_diff}" if hit10_diff else ""),
    )

    # C09 error categories
    recall_fail = sum(1 for row in rows if int(row["pool_hits"]) == 0)
    ranking_fail = sum(1 for row in rows if int(row["pool_hits"]) > 0 and float(row["Main"]) == 0.0)
    ranking_success = sum(1 for row in rows if float(row["Main"]) > 0.0)
    gained = sum(1 for row in rows if float(row["NoContext"]) == 0.0 and float(row["Main"]) > 0.0)
    lost = sum(1 for row in rows if float(row["NoContext"]) > 0.0 and float(row["Main"]) == 0.0)
    c09 = (
        recall_fail == 45
        and ranking_fail == 79
        and ranking_success == 395
        and recall_fail + ranking_fail + ranking_success == EXPECTED_QUERIES
        and gained == 39
        and lost == 9
        and gained - lost == hit10["Main"] - hit10["NoContext"]
    )
    checks.require(
        "C09",
        "error categories are 45 recall failures / 79 ranking failures / 395 successes; +39 and -9 top-10 hits vs NoContext",
        c09,
        f"recall_fail={recall_fail} ranking_fail={ranking_fail} ranking_success={ranking_success} "
        f"gained={gained} lost={lost} net={gained - lost} hit10_delta={hit10['Main'] - hit10['NoContext']}",
    )

    # C10 official scorer diagnostics
    diagnostic_nonzero: list[str] = []
    coverage_bad: list[str] = []
    topics_bad: list[str] = []
    dropped_total = 0
    max_file_rank_diff = 0.0
    for domain in DOMAINS:
        info = metrics["per_domain"][domain]
        diagnostics = info.get("official_scorer_diagnostics", {})
        missing_diag = set(DIAGNOSTIC_KEYS) - set(diagnostics)
        if missing_diag:
            diagnostic_nonzero.append(f"{domain}:missing_keys={sorted(missing_diag)}")
        for key in DIAGNOSTIC_KEYS:
            if int(diagnostics.get(key, -1)) != 0:
                diagnostic_nonzero.append(f"{domain}.{key}={diagnostics.get(key)}")
        if float(info["run_coverage"]) != 1.0:
            coverage_bad.append(f"{domain}={info['run_coverage']}")
        if int(info["num_topics"]) != int(domains[domain]["queries"]):
            topics_bad.append(f"{domain}:{info['num_topics']}!={domains[domain]['queries']}")
        dropped_total += int(info.get("unknown_docids_dropped", 0))
        max_file_rank_diff = max(max_file_rank_diff, abs(float(info.get("max_official_file_rank_abs_diff", 0.0))))
    checks.require(
        "C10",
        "official scorer diagnostics are all zero in all 13 domains (6 counters), coverage 1.0, no dropped unknown docids, file-rank diff 0",
        not diagnostic_nonzero and not coverage_bad and not topics_bad and dropped_total == 0 and max_file_rank_diff == 0.0,
        f"nonzero={diagnostic_nonzero[:3]} bad_coverage={coverage_bad[:3]} bad_topics={topics_bad[:3]} "
        f"dropped={dropped_total} max_file_rank_diff={max_file_rank_diff!r}",
    )

    # C11 paired tests
    wtl_sum = {control: int(recomputed[control]["wins"]) + int(recomputed[control]["ties"]) + int(recomputed[control]["losses"]) for control in PRIMARY_CONTROLS}
    delta_from_macro = {control: abs((macro["Main"] - macro[control]) - float(recomputed[control]["delta"])) for control in PRIMARY_CONTROLS}
    published_holm_controls = [control for control, row in pairs.items() if row["holm"] != ""]
    c11 = (
        not mismatches
        and all(value == EXPECTED_QUERIES for value in wtl_sum.values())
        and all(value <= TOL for value in delta_from_macro.values())
        and set(published_holm_controls) == set(PRIMARY_CONTROLS)
    )
    diff_text = ", ".join(f"{control}: {max_diff.get(control, float('nan')):.1e}" for control in PRIMARY_CONTROLS)
    detail = f"max_abs_diff={{{diff_text}}}; wins+ties+losses={wtl_sum}; holm_family={published_holm_controls}"
    if mismatches:
        detail += f"; mismatches={mismatches[:4]}"
    checks.require(
        "C11",
        "recomputed paired bootstrap / sign-flip / Holm statistics match dev_pairs.csv on all 11 fields per control",
        c11,
        detail,
    )

    # C12 audit consistency
    audit_pairs = [
        ("none", int(audit.get("none", -1)), recall_fail),
        ("unique_dev_queries", int(audit.get("unique_dev_queries", -1)), EXPECTED_QUERIES),
        ("high + low", int(audit.get("high", -1)) + int(audit.get("low", -1)), 519 * 100),
    ]
    high_delta = int(audit.get("NoContext_high10", -1)) - int(audit.get("Main_high10", -1))
    gold_delta = int(audit.get("Main_gold10", -1)) - int(audit.get("NoContext_gold10", -1))
    high_gold_delta = int(audit.get("Main_gold_high10", -1)) - int(audit.get("NoContext_gold_high10", -1))
    other_delta = gold_delta - high_gold_delta
    c12 = (
        all(left == right for _, left, right in audit_pairs)
        and high_delta == 1305
        and gold_delta == 133
        and high_gold_delta == -7
        and other_delta == 140
        and int(audit.get("same_text_queries", -1)) == 0
    )
    checks.require(
        "C12",
        "audit.json agrees with README 4.1 counts (45 empty pools; -1305 high-overlap positions; -7 high-overlap gold; +140 other gold; net +133 gold)",
        c12,
        f"empty={audit.get('none')} high_delta={high_delta} gold_delta={gold_delta} high_gold_delta={high_gold_delta} "
        f"other_gold_delta={other_delta} same_text_queries={audit.get('same_text_queries')}",
    )

    return checks


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

def write_csv(path: Path, columns: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in columns})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE, help="published evidence directory")
    parser.add_argument("--out", type=Path, default=SCRIPT_DIR, help="output directory for D tables")
    parser.add_argument("--n-resamples", type=int, default=bootstrap.DEFAULT_N_RESAMPLES, help="bootstrap and sign-flip draws")
    parser.add_argument("--seed", type=int, default=bootstrap.DEFAULT_SEED, help="NumPy PCG64 seed")
    args = parser.parse_args(argv)

    if args.n_resamples < 1:
        parser.error("--n-resamples must be positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")

    evidence = args.evidence
    try:
        rows = load_dev_queries(evidence / "dev_queries.csv")
        summary = load_summary(evidence / "dev_summary.csv")
        domains = load_domains(evidence / "dev_domains.csv")
        pairs = load_pairs(evidence / "dev_pairs.csv")
        metrics = load_metrics(evidence / "metrics_dev.json")
        audit = load_audit(evidence / "audit.json")

        domain_rows = build_domain_rows(rows)
        paired_rows = build_paired_rows(rows)
        error_rows = build_error_rows(rows)
        case_rows = build_cases(rows)

        recomputed = bootstrap.recompute_primary(rows, n_resamples=args.n_resamples, seed=args.seed)
        mismatches, max_diff = bootstrap.compare_with_published(recomputed, pairs)
    except (ReplayError, bootstrap.BootstrapError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    checks = run_checks(rows, summary, domains, pairs, metrics, audit, recomputed, mismatches, max_diff)

    # Write D tables only after every input passed validation.
    write_csv(
        args.out / "domains.csv",
        [
            "domain", "queries", "Source", "R3", "NoContext", "Main",
            "delta_Source", "delta_R3", "delta_NoContext", "recall100",
            "pool_empty", "ranking_fail", "ranking_success",
            "gained_hit10_vs_NoContext", "lost_hit10_vs_NoContext",
        ],
        domain_rows,
    )
    write_csv(
        args.out / "paired.csv",
        ["control", "domain", "qid", "pool_hits", "main", "control_ndcg", "diff", "outcome"],
        paired_rows,
    )
    write_csv(
        args.out / "error_analysis.csv",
        ["code", "category", "label_en", "definition", "count", "share_of_queries", "note"],
        error_rows,
    )
    write_csv(
        args.out / "error_cases.csv",
        [
            "case_type", "selection_rule", "domain", "qid", "pool_hits",
            "Source", "R3", "NoContext", "Main", "delta_Main_minus_R3",
        ],
        case_rows,
    )
    bootstrap.write_paired_tests(args.out / "paired_tests.csv", recomputed, max_diff)

    print(f"evidence: {evidence}")
    print(f"queries={len(rows)} domains={len(DOMAINS)} n_resamples={args.n_resamples} seed={args.seed}")
    print()
    print(f"{'domain':<11} {'n':>4} {'Source':>9} {'R3':>9} {'NoCtx':>9} {'Main':>9} {'dR3_pp':>8} {'recall':>8} {'fail':>4} {'ok':>4}")
    print("-" * 86)
    for row in domain_rows:
        print(
            f"{row['domain']:<11} {int(row['queries']):>4} {float(row['Source']):>9.4f} {float(row['R3']):>9.4f} "
            f"{float(row['NoContext']):>9.4f} {float(row['Main']):>9.4f} {100 * float(row['delta_R3']):>+8.2f} "
            f"{float(row['recall100']):>8.4f} {int(row['pool_empty']) + int(row['ranking_fail']):>4} {int(row['ranking_success']):>4}"
        )
    print("-" * 86)
    macro = {method: macro_mean(rows, method) for method in METHODS}
    print(
        f"{'MACRO':<11} {len(rows):>4} {macro['Source']:>9.4f} {macro['R3']:>9.4f} {macro['NoContext']:>9.4f} "
        f"{macro['Main']:>9.4f} {100 * (macro['Main'] - macro['R3']):>+8.2f} {macro_mean(rows, 'Main_recall'):>8.4f}"
    )
    print()
    for item in checks.items:
        status = "PASS" if item["passed"] else "FAIL"
        print(f"[{status}] {item['id']} {item['description']} -- {item['detail']}")
    print()
    if checks.failed:
        print(f"RESULT: FAIL ({len(checks.failed)}/{len(checks.items)} checks failed)", file=sys.stderr)
        return 1
    print(f"RESULT: PASS ({len(checks.items)}/{len(checks.items)} checks passed); tables written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
