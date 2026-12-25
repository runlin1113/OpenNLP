"""Generate D's report figures from the CSV tables written by evaluate.py.

Every number drawn in the figures is read from the CSV files next to this
script (paired_tests.csv, domains.csv, error_analysis.csv); nothing is typed
by hand.  Figures are written to reports/evaluation/figures/ as PNG (200 dpi)
and PDF.

Usage (from the repository root, inside the project virtual environment):

    python reports/evaluation/plot_results.py
    python reports/evaluation/plot_results.py --tables reports/evaluation --out reports/evaluation/figures
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
INK = "#112f43"
MUTED = "#506575"
TEAL = "#067568"
ORANGE = "#b34221"
RULE = "#d7e1e8"


class PlotError(ValueError):
    """Raised when an input table is missing or malformed."""


def read_table(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file():
        raise PlotError(f"table not found: {path} (run evaluate.py first)")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise PlotError(f"empty table: {path}")
        missing = required - set(reader.fieldnames)
        if missing:
            raise PlotError(f"{path}: missing columns {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise PlotError(f"{path}: no rows")
    return rows


def as_float(row: dict[str, str], column: str, context: str) -> float:
    try:
        return float(row[column])
    except (TypeError, ValueError) as exc:
        raise PlotError(f"{context}: column {column!r} is not a number: {row[column]!r}") from exc


def save(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    paths = [out_dir / f"{stem}.png", out_dir / f"{stem}.pdf"]
    fig.savefig(paths[0], dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(paths[1], bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return paths


def style_axis(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color=RULE, linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)


def plot_main_comparisons(rows: list[dict[str, str]], out_dir: Path) -> list[Path]:
    labels = [row["control"] for row in rows]
    deltas = [100.0 * as_float(row, "delta", "paired_tests.csv") for row in rows]
    lows = [100.0 * as_float(row, "low", "paired_tests.csv") for row in rows]
    highs = [100.0 * as_float(row, "high", "paired_tests.csv") for row in rows]
    positions = list(range(len(rows)))[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for y, delta, low, high, label in zip(positions, deltas, lows, highs, labels):
        ax.plot([low, high], [y, y], color=TEAL, linewidth=2.4, solid_capstyle="round", zorder=2)
        ax.plot([delta], [y], marker="o", markersize=8, color=TEAL, zorder=3)
        ax.text(high + 0.35, y, f"+{delta:.2f} pp  [{low:.2f}, {high:.2f}]", va="center", fontsize=9, color=INK)
    ax.set_yticks(positions)
    ax.set_yticklabels([f"Main vs {label}" for label in labels], fontsize=10, color=INK)
    upper = max(highs)
    ax.set_xlim(0, upper + 8.5)
    ax.set_xlabel("nDCG@10 difference in percentage points (95% paired bootstrap interval)", fontsize=9, color=MUTED)
    ax.set_title("Primary comparisons on RETECO dev (519 queries, 13 domains)", fontsize=11, color=INK, loc="left")
    style_axis(ax)
    return save(fig, out_dir, "fig_main_comparisons")


def plot_domain_delta(rows: list[dict[str, str]], out_dir: Path) -> list[Path]:
    ordered = sorted(rows, key=lambda row: as_float(row, "delta_R3", "domains.csv"))
    names = [row["domain"] for row in ordered]
    deltas = [100.0 * as_float(row, "delta_R3", "domains.csv") for row in ordered]
    counts = [int(row["queries"]) for row in ordered]
    colors = [TEAL if value >= 0 else ORANGE for value in deltas]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    positions = list(range(len(ordered)))
    ax.barh(positions, deltas, color=colors, height=0.68, zorder=2)
    ax.axvline(0.0, color=INK, linewidth=0.9, zorder=3)
    span = max(abs(min(deltas)), abs(max(deltas)))
    for y, value in zip(positions, deltas):
        offset = 0.35 if value >= 0 else -0.35
        ax.text(value + offset, y, f"{value:+.2f}", va="center", ha="left" if value >= 0 else "right", fontsize=8.5, color=INK)
    ax.set_yticks(positions)
    ax.set_yticklabels([f"{name} (n={count})" for name, count in zip(names, counts)], fontsize=9, color=INK)
    ax.set_xlim(-span - 4.0, span + 4.0)
    ax.set_xlabel("Main - R3 nDCG@10 in percentage points (per domain)", fontsize=9, color=MUTED)
    ax.set_title("Per-domain change of Main relative to R3 on dev", fontsize=11, color=INK, loc="left")
    style_axis(ax)
    return save(fig, out_dir, "fig_domain_delta")


def plot_error_breakdown(error_rows: list[dict[str, str]], out_dir: Path) -> list[Path]:
    by_code = {row["code"]: row for row in error_rows}
    required = ("recall_fail", "ranking_fail", "ranking_success", "gained_hit10", "relation_over_demotion_proxy", "net_hit10_gain")
    missing = [code for code in required if code not in by_code]
    if missing:
        raise PlotError(f"error_analysis.csv: missing rows {missing}")
    total = sum(int(by_code[code]["count"]) for code in ("recall_fail", "ranking_fail", "ranking_success"))
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.2, 3.2), gridspec_kw={"width_ratios": [1.35, 1.0]})

    codes = ("recall_fail", "ranking_fail", "ranking_success")
    labels = [by_code[code]["label_en"] for code in codes]
    values = [int(by_code[code]["count"]) for code in codes]
    colors = [ORANGE, "#c98a2b", TEAL]
    bars = left.bar(range(len(codes)), values, color=colors, width=0.62, zorder=2)
    for bar, value in zip(bars, values):
        share = 100.0 * value / total
        left.text(bar.get_x() + bar.get_width() / 2, value + 8, f"{value} ({share:.1f}%)", ha="center", va="bottom", fontsize=9, color=INK)
    left.set_xticks(range(len(codes)))
    left.set_xticklabels(labels, fontsize=9, color=INK)
    left.set_ylim(0, max(values) * 1.18)
    left.set_ylabel("Queries", fontsize=9, color=MUTED)
    left.set_title("Query-level outcomes under Main (n=519)", fontsize=10.5, color=INK, loc="left")
    for side in ("top", "right"):
        left.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        left.spines[side].set_color(RULE)
    left.tick_params(colors=MUTED, labelsize=9)
    left.grid(axis="y", color=RULE, linewidth=0.6, alpha=0.8)
    left.set_axisbelow(True)

    change_codes = ("gained_hit10", "relation_over_demotion_proxy", "net_hit10_gain")
    change_labels = ["Gained\ntop-10 hit", "Lost\ntop-10 hit", "Net change"]
    raw_values = [int(by_code[code]["count"]) for code in change_codes]
    signed_values = [raw_values[0], -raw_values[1], raw_values[2]]
    change_colors = [TEAL, ORANGE, INK]
    bars = right.bar(range(len(change_codes)), [abs(value) for value in signed_values], color=change_colors, width=0.62, zorder=2)
    for bar, value in zip(bars, signed_values):
        right.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.9, f"{value:+d}", ha="center", va="bottom", fontsize=9, color=INK)
    right.axhline(0, color=INK, linewidth=0.8)
    right.set_xticks(range(len(change_codes)))
    right.set_xticklabels(change_labels, fontsize=9, color=INK)
    right.set_ylim(0, max(abs(value) for value in signed_values) * 1.25)
    right.set_ylabel("Queries", fontsize=9, color=MUTED)
    right.set_title("Top-10 hit changes vs NoContext", fontsize=10.5, color=INK, loc="left")
    for side in ("top", "right"):
        right.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        right.spines[side].set_color(RULE)
    right.tick_params(colors=MUTED, labelsize=9)
    right.grid(axis="y", color=RULE, linewidth=0.6, alpha=0.8)
    right.set_axisbelow(True)

    fig.tight_layout()
    return save(fig, out_dir, "fig_error_breakdown")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", type=Path, default=SCRIPT_DIR, help="directory with paired_tests.csv, domains.csv, error_analysis.csv")
    parser.add_argument("--out", type=Path, default=SCRIPT_DIR / "figures", help="output directory for figures")
    args = parser.parse_args(argv)
    try:
        paired = read_table(args.tables / "paired_tests.csv", {"control", "delta", "low", "high"})
        domains = read_table(args.tables / "domains.csv", {"domain", "queries", "delta_R3"})
        errors = read_table(args.tables / "error_analysis.csv", {"code", "label_en", "count"})
        args.out.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        written += plot_main_comparisons(paired, args.out)
        written += plot_domain_delta(domains, args.out)
        written += plot_error_breakdown(errors, args.out)
    except PlotError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    for path in written:
        print(f"wrote {path}")
    print(f"{len(written)} files written from CSV tables in {args.tables}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
