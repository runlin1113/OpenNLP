"""Generate the LaTeX tables of the D paper draft from the published CSV/JSON evidence.

Every cell is computed from the source tables; no result number is typed by
hand.  Output files are written to paper/tables/ and included by paper/main.tex
through \\input{tables/tab_*}.

Usage (from the repository root, standard library only):

    python reports/evaluation/make_tables.py
    python reports/evaluation/make_tables.py --out paper/tables
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_EVIDENCE = REPO_ROOT / "rerank" / "evidence" / "20261223"
DEFAULT_OUT = REPO_ROOT / "paper" / "tables"


class TableError(ValueError):
    """Raised when a source table is missing or lacks a required row."""


def read_csv(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise TableError(f"source table not found: {path}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise TableError(f"empty table: {path}")
        missing = required - set(reader.fieldnames)
        if missing:
            raise TableError(f"{path}: missing columns {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise TableError(f"{path}: no rows")
    return rows


def by_key(rows: list[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        value = row[key]
        if value in result:
            raise TableError(f"duplicate key {value!r}")
        result[value] = row
    return result


def tex(text: str) -> str:
    """Escape plain text for LaTeX."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
        ">": r"$>$",
        "<": r"$<$",
    }
    return "".join(replacements.get(char, char) for char in text)


def write_table(out_dir: Path, name: str, lines: list[str]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def require(rows: dict[str, dict[str, str]], keys: list[str], source: str) -> None:
    missing = [key for key in keys if key not in rows]
    if missing:
        raise TableError(f"{source}: missing rows {missing}")


def tab_main(out_dir: Path, evidence: Path) -> Path:
    rows = by_key(read_csv(evidence / "dev_summary.csv", {"method", "ndcg", "mrr100", "recall100", "hit10"}), "method")
    groups = [
        ("Full-corpus retrieval", [
            ("OfficialBM25", "Official BM25"),
            ("ClassBM25", "In-class BM25 (merged)"),
            ("GloVe", "In-class GloVe (merged)"),
            ("Original", "ReasonIR original submission"),
            ("Source", "ReasonIR q512/d512 source ranking"),
        ]),
        ("Fixed-pool reranking (same 100 candidates)", [
            ("B1", "B1 (old BM25 weight 0.4)"),
            ("R1", "R1 (old BM25 weight 0.8)"),
            ("R2", "R2 (MiniLM only)"),
            ("R3", "R3 (fixed-weight fusion)"),
            ("FixedLocal", "Fixed fusion, single-query BM25"),
            ("Main", "Main (ours)"),
        ]),
    ]
    require(rows, [key for _, members in groups for key, _ in members], "dev_summary.csv")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Official dev results (RETECO v1.1, 519 queries, 13 domains). nDCG@10, MRR@100 and Recall@100 are equal-weight means of domain query means; the last column counts queries with at least one labeled positive in the top 10. The first five rows retrieve from the full corpus; the remaining rows rerank the same frozen ReasonIR q512/d512 top-100 candidates.}",
        r"\label{tab:main}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"System & nDCG@10 & MRR@100 & Recall@100 & Top-10 hit queries \\",
        r"\midrule",
    ]
    for group_index, (group_name, members) in enumerate(groups):
        if group_index > 0:
            lines.append(r"\midrule")
        lines.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{tex(group_name)}}}}} \\")
        for key, display in members:
            row = rows[key]
            cells = [f"{float(row['ndcg']):.6f}", f"{float(row['mrr100']):.6f}", f"{float(row['recall100']):.6f}", f"{int(row['hit10'])}"]
            if key == "Main":
                lines.append(rf"\textbf{{{tex(display)}}} & " + " & ".join(rf"\textbf{{{cell}}}" for cell in cells) + r" \\")
            else:
                lines.append(rf"{tex(display)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return write_table(out_dir, "tab_main.tex", lines)


def tab_ablations(out_dir: Path, evidence: Path) -> Path:
    dev = by_key(read_csv(evidence / "dev_summary.csv", {"method", "ndcg"}), "method")
    val = by_key(read_csv(evidence / "train_val_summary.csv", {"method", "ndcg"}), "method")
    n_val = len(read_csv(evidence / "train_val_queries.csv", {"domain", "qid"}))
    n_dev = len(read_csv(evidence / "dev_queries.csv", {"domain", "qid"}))
    order = [
        ("Source", "Source ranking (no reranking)"),
        ("R3", "R3 (fixed-weight fusion)"),
        ("Core", "Core (semantic, neural, lexical)"),
        ("NoContext", "NoContext (no candidate relations)"),
        ("NoPeers", "NoPeers (no content links)"),
        ("NoReuse", "NoReuse (no directional overlap)"),
        ("NoForm", "NoForm (no length/style)"),
        ("AddYear", "AddYear (with shared-year count)"),
        ("Main", "Main (full system)"),
    ]
    require(dev, [key for key, _ in order], "dev_summary.csv")
    require(val, [key for key, _ in order], "train_val_summary.csv")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Internal validation and official dev nDCG@10 for the fixed-pool models. Learned ablations are retrained with the same seeds, rounds and candidate pool; internal validation and dev are reported separately.}",
        r"\label{tab:ablations}",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        rf"Model & Internal train\_val ({n_val}) & Official dev ({n_dev}) \\",
        r"\midrule",
    ]
    for key, display in order:
        a, b = float(val[key]["ndcg"]), float(dev[key]["ndcg"])
        if key == "Main":
            lines.append(rf"\textbf{{{tex(display)}}} & \textbf{{{a:.6f}}} & \textbf{{{b:.6f}}} \\")
        else:
            lines.append(rf"{tex(display)} & {a:.6f} & {b:.6f} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return write_table(out_dir, "tab_ablations.tex", lines)


def tab_pairs(out_dir: Path, evaluation: Path) -> Path:
    rows = by_key(read_csv(evaluation / "paired_tests.csv", {"control", "delta", "low", "high", "holm", "domains_up", "wins", "ties", "losses", "leave_one_min", "leave_one_max"}), "control")
    order = [("Source", "Source"), ("R3", "R3"), ("NoContext", "NoContext")]
    require(rows, [key for key, _ in order], "paired_tests.csv")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Pre-specified primary comparisons on official dev: Main minus control in nDCG@10 percentage points. Intervals are 95\% paired bootstrap intervals (10{,}000 query-level resamples within each domain, re-averaged over 13 domains); p-values come from 10{,}000 paired sign flips with the +1 correction and Holm adjustment across the three comparisons. Intervals are conditional on the fixed models.}",
        r"\label{tab:pairs}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Control & $\Delta$ (pp) & 95\% CI (pp) & Domains improved & W / T / L & Holm $p$ \\",
        r"\midrule",
    ]
    for key, display in order:
        row = rows[key]
        lines.append(
            rf"{tex(display)} & ${100 * float(row['delta']):+.2f}$ & $[{100 * float(row['low']):.2f}, {100 * float(row['high']):.2f}]$ & "
            rf"{int(row['domains_up'])} / 13 & {int(row['wins'])} / {int(row['ties'])} / {int(row['losses'])} & ${float(row['holm']):.5f}$ \\"
        )
    lines += [
        r"\midrule",
        r"\multicolumn{6}{l}{\footnotesize Leave-one-domain-out range of $\Delta$ (pp): "
        + "; ".join(
            f"{tex(display)} $[{100 * float(rows[key]['leave_one_min']):.2f}, {100 * float(rows[key]['leave_one_max']):.2f}]$"
            for key, display in order
        )
        + r"} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return write_table(out_dir, "tab_pairs.tex", lines)


def tab_domains(out_dir: Path, evaluation: Path) -> Path:
    rows = read_csv(evaluation / "domains.csv", {"domain", "queries", "Source", "R3", "NoContext", "Main", "delta_R3", "recall100"})
    total = sum(int(row["queries"]) for row in rows)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Per-domain official dev nDCG@10 and Recall@100. $\Delta$(Main$-$R3) is in percentage points; the macro row is the equal-weight mean of the 13 domain means.}",
        r"\label{tab:domains}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Domain & $n$ & Source & R3 & NoContext & Main & $\Delta$(Main$-$R3) & Recall@100 \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            rf"{tex(row['domain'])} & {int(row['queries'])} & {float(row['Source']):.4f} & {float(row['R3']):.4f} & "
            rf"{float(row['NoContext']):.4f} & \textbf{{{float(row['Main']):.4f}}} & ${100 * float(row['delta_R3']):+.2f}$ & {float(row['recall100']):.4f} \\"
        )
    macro = {
        column: sum(float(row[column]) for row in rows) / len(rows)
        for column in ("Source", "R3", "NoContext", "Main", "delta_R3", "recall100")
    }
    lines += [
        r"\midrule",
        rf"\textbf{{Macro}} & \textbf{{{total}}} & \textbf{{{macro['Source']:.4f}}} & \textbf{{{macro['R3']:.4f}}} & "
        rf"\textbf{{{macro['NoContext']:.4f}}} & \textbf{{{macro['Main']:.4f}}} & $\mathbf{{{100 * macro['delta_R3']:+.2f}}}$ & \textbf{{{macro['recall100']:.4f}}} \\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return write_table(out_dir, "tab_domains.tex", lines)


def tab_errors(out_dir: Path, evaluation: Path) -> Path:
    rows = read_csv(evaluation / "error_analysis.csv", {"code", "label_en", "definition", "count", "share_of_queries"})
    order = ["recall_fail", "ranking_fail", "ranking_success", "gained_hit10", "relation_over_demotion_proxy", "net_hit10_gain"]
    lookup = by_key(rows, "code")
    require(lookup, order, "error_analysis.csv")
    total = sum(int(lookup[code]["count"]) for code in ("recall_fail", "ranking_fail", "ranking_success"))
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Query-level error analysis under Main on official dev ($n=" + str(total) + r"$). The relation over-demotion row is a query-level proxy: document-level duplicate audits require the full runs, which are not part of the public evidence.}",
        r"\label{tab:errors}",
        r"\begin{tabular}{>{\raggedright\arraybackslash}p{3.3cm}>{\raggedright\arraybackslash}p{8.7cm}rr}",
        r"\toprule",
        r"Category & Operational definition & Queries & Share \\",
        r"\midrule",
    ]
    for code in order:
        row = lookup[code]
        if code == "net_hit10_gain":
            lines.append(r"\midrule")
        lines.append(rf"{tex(row['label_en'])} & {tex(row['definition'])} & {int(row['count'])} & {100 * float(row['share_of_queries']):.1f}\% \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return write_table(out_dir, "tab_errors.tex", lines)


def tab_high_overlap(out_dir: Path, evidence: Path, evaluation: Path) -> Path:
    audit = json.loads((evidence / "audit.json").read_text(encoding="utf-8"))
    n_dev = len(read_csv(evidence / "dev_queries.csv", {"domain", "qid"}))
    systems = [("R3", "R3"), ("NoContext", "NoContext"), ("Main", "Main")]
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Composition of the top-10 positions on official dev ($n=" + str(n_dev) + r"$ queries, " + str(n_dev * 10) + r" positions). A document is high-overlap when more than half of its four-token sequences also occur in another candidate of the same query.}",
        r"\label{tab:highoverlap}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"System & High-overlap positions & Gold among them & Other gold positives & Total gold positives \\",
        r"\midrule",
    ]
    for key, display in systems:
        high = int(audit[f"{key}_high10"])
        gold_high = int(audit[f"{key}_gold_high10"])
        gold = int(audit[f"{key}_gold10"])
        if key == "Main":
            lines.append(rf"\textbf{{{tex(display)}}} & \textbf{{{high}}} & \textbf{{{gold_high}}} & \textbf{{{gold - gold_high}}} & \textbf{{{gold}}} \\")
        else:
            lines.append(rf"{tex(display)} & {high} & {gold_high} & {gold - gold_high} & {gold} \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return write_table(out_dir, "tab_highoverlap.tex", lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE, help="published evidence directory")
    parser.add_argument("--evaluation", type=Path, default=SCRIPT_DIR, help="directory with D tables")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output directory for LaTeX tables")
    args = parser.parse_args(argv)
    try:
        written = [
            tab_main(args.out, args.evidence),
            tab_ablations(args.out, args.evidence),
            tab_pairs(args.out, args.evaluation),
            tab_domains(args.out, args.evaluation),
            tab_errors(args.out, args.evaluation),
            tab_high_overlap(args.out, args.evidence, args.evaluation),
        ]
    except (TableError, KeyError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
