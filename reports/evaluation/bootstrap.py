"""Member D independent paired statistics for the RETECO Track 1a Main system.

The procedure is fixed by the published protocol (rerank/README.md, section
"3.3 主比较与统计不确定性"): for each of the three pre-specified primary
comparisons (Main vs Source, R3 and NoContext) on the official dev split,

* resample queries with replacement inside each domain (10,000 resamples),
  re-average the 13 domain means with equal weights, and take the percentile
  95% interval;
* flip query-level difference signs with probability 1/2 (10,000 draws) for a
  two-sided sign-flip p-value with the +1 correction;
* apply Holm adjustment across the three primary comparisons only;
* report wins / ties / losses and the leave-one-domain-out range.

This module is written from that specification and reads only the published
per-query table, so it does not import rerank.evaluate or any other code that
produced the published numbers.  It uses the standard library plus NumPy.

Usage (from the repository root, inside the project virtual environment):

    python reports/evaluation/bootstrap.py
    python reports/evaluation/bootstrap.py --n-resamples 10000 --seed 20261223

Exit status 0 means every recomputed field matches the published
dev_pairs.csv table within the tolerance; 1 means a mismatch or bad input.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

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
PRIMARY_CONTROLS: tuple[str, ...] = ("Source", "R3", "NoContext")
DEFAULT_N_RESAMPLES = 10_000
DEFAULT_SEED = 20261223
TIE_EPS = 1e-12
MATCH_TOL = 1e-12

FLOAT_FIELDS: tuple[str, ...] = ("delta", "low", "high", "p", "holm", "leave_one_min", "leave_one_max")
INT_FIELDS: tuple[str, ...] = ("domains_up", "wins", "ties", "losses")
PUBLISHED_COLUMNS: tuple[str, ...] = (
    "control",
    "delta",
    "low",
    "high",
    "p",
    "holm",
    "domains_up",
    "wins",
    "ties",
    "losses",
    "leave_one_min",
    "leave_one_max",
)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
DEFAULT_EVIDENCE = REPO_ROOT / "rerank" / "evidence" / "20261223"


class BootstrapError(ValueError):
    """Raised when inputs violate the pre-specified protocol."""


def read_dev_queries(path: Path) -> list[dict[str, str]]:
    """Read and validate the published per-query dev table."""
    if not path.is_file():
        raise BootstrapError(f"dev_queries.csv not found: {path}")
    required = {"domain", "qid", "Main", *PRIMARY_CONTROLS}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise BootstrapError(f"empty CSV: {path}")
        missing = required - set(reader.fieldnames)
        if missing:
            raise BootstrapError(f"{path}: missing columns {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise BootstrapError(f"{path}: no data rows")
    seen: set[tuple[str, str]] = set()
    for index, row in enumerate(rows, start=2):
        domain = row["domain"]
        qid = row["qid"]
        if domain not in DOMAINS:
            raise BootstrapError(f"{path}:{index}: unknown domain {domain!r}")
        key = (domain, qid)
        if key in seen:
            raise BootstrapError(f"{path}:{index}: duplicate (domain, qid) {key}")
        seen.add(key)
        for method in ("Main", *PRIMARY_CONTROLS):
            try:
                value = float(row[method])
            except (TypeError, ValueError) as exc:
                raise BootstrapError(f"{path}:{index}: {method} is not a number: {row[method]!r}") from exc
            if not np.isfinite(value) or not 0.0 <= value <= 1.0:
                raise BootstrapError(f"{path}:{index}: {method} out of range [0, 1]: {value!r}")
    return rows


def paired_test(
    difference: np.ndarray,
    domains: np.ndarray,
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, float | int]:
    """Run the pre-specified paired bootstrap and sign-flip test.

    ``difference`` holds Main minus control for every dev query; ``domains``
    holds the matching domain label.  Domains are processed in the canonical
    order so the seeded NumPy stream is deterministic and reproducible.
    """
    difference = np.asarray(difference, dtype=np.float64)
    domains = np.asarray(domains)
    if difference.ndim != 1 or domains.ndim != 1 or difference.size != domains.size:
        raise BootstrapError("difference and domains must be one-dimensional and equally long")
    if difference.size == 0:
        raise BootstrapError("no queries to resample")
    if not np.isfinite(difference).all():
        raise BootstrapError("difference contains NaN or infinity")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, (int, np.integer)) or n_resamples < 1:
        raise BootstrapError(f"n_resamples must be a positive integer, got {n_resamples!r}")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise BootstrapError(f"seed must be a non-negative integer, got {seed!r}")

    present = set(domains.tolist())
    if present != set(DOMAINS):
        missing = sorted(set(DOMAINS) - present)
        extra = sorted(present - set(DOMAINS))
        raise BootstrapError(f"domain set mismatch: missing={missing} extra={extra}")

    rng = np.random.default_rng(int(seed))
    boot_sum = np.zeros(int(n_resamples), dtype=np.float64)
    null_sum = np.zeros(int(n_resamples), dtype=np.float64)
    domain_means: list[float] = []
    for domain in DOMAINS:
        values = difference[domains == domain]
        if values.size == 0:
            raise BootstrapError(f"domain {domain!r} has no queries")
        domain_means.append(float(values.mean()))
        boot_sum += rng.choice(values, size=(int(n_resamples), values.size)).mean(axis=1)
        null_sum += (values * rng.choice([-1, 1], size=(int(n_resamples), values.size))).mean(axis=1)

    macro = float(np.mean(domain_means))
    boot_macro = boot_sum / len(DOMAINS)
    low, high = np.percentile(boot_macro, [2.5, 97.5])
    observed = float(np.sum(domain_means))
    p_value = float((1 + (np.abs(null_sum) >= abs(observed) - TIE_EPS).sum()) / (1 + int(n_resamples)))
    wins = int((difference > TIE_EPS).sum())
    losses = int((difference < -TIE_EPS).sum())
    return {
        "delta": macro,
        "low": float(low),
        "high": float(high),
        "p": p_value,
        "holm": "",
        "domains_up": int(sum(1 for value in domain_means if value > TIE_EPS)),
        "wins": wins,
        "ties": int(difference.size - wins - losses),
        "losses": losses,
        "leave_one_min": float((observed - max(domain_means)) / (len(DOMAINS) - 1)),
        "leave_one_max": float((observed - min(domain_means)) / (len(DOMAINS) - 1)),
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjustment (family-wise error control)."""
    if not p_values:
        raise BootstrapError("Holm adjustment needs at least one p-value")
    for name, value in p_values.items():
        if not np.isfinite(value) or not 0.0 <= value <= 1.0:
            raise BootstrapError(f"p-value for {name!r} out of [0, 1]: {value!r}")
    family = len(p_values)
    adjusted: dict[str, float] = {}
    running = 0.0
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    for rank, (name, value) in enumerate(ordered):
        running = min(1.0, max(running, (family - rank) * value))
        adjusted[name] = float(running)
    return adjusted


def recompute_primary(
    rows: list[dict[str, str]],
    *,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> dict[str, dict[str, float | int | str]]:
    """Recompute Main vs the three primary controls with Holm correction."""
    domains = np.array([row["domain"] for row in rows])
    main = np.array([float(row["Main"]) for row in rows], dtype=np.float64)
    results: dict[str, dict[str, float | int | str]] = {}
    for control in PRIMARY_CONTROLS:
        control_scores = np.array([float(row[control]) for row in rows], dtype=np.float64)
        results[control] = {"control": control, **paired_test(main - control_scores, domains, n_resamples=n_resamples, seed=seed)}
    adjusted = holm_adjust({control: float(results[control]["p"]) for control in PRIMARY_CONTROLS})
    for control in PRIMARY_CONTROLS:
        results[control]["holm"] = adjusted[control]
    return results


def read_published_pairs(path: Path) -> dict[str, dict[str, str]]:
    """Read the published dev_pairs.csv summary table."""
    if not path.is_file():
        raise BootstrapError(f"dev_pairs.csv not found: {path}")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise BootstrapError(f"empty CSV: {path}")
        missing = set(PUBLISHED_COLUMNS) - set(reader.fieldnames)
        if missing:
            raise BootstrapError(f"{path}: missing columns {sorted(missing)}")
        rows = list(reader)
    published: dict[str, dict[str, str]] = {}
    for row in rows:
        control = row["control"]
        if control in published:
            raise BootstrapError(f"{path}: duplicate control {control!r}")
        published[control] = row
    return published


def compare_with_published(
    recomputed: dict[str, dict[str, float | int | str]],
    published: dict[str, dict[str, str]],
    tolerance: float = MATCH_TOL,
) -> tuple[list[str], dict[str, float]]:
    """Return (mismatch messages, max absolute difference per control)."""
    mismatches: list[str] = []
    max_diff: dict[str, float] = {}
    for control, stats in recomputed.items():
        if control not in published:
            mismatches.append(f"{control}: missing from published dev_pairs.csv")
            continue
        reference = published[control]
        worst = 0.0
        for field in FLOAT_FIELDS:
            mine = float(stats[field])
            theirs = float(reference[field])
            diff = abs(mine - theirs)
            worst = max(worst, diff)
            if diff > tolerance:
                mismatches.append(f"{control}.{field}: recomputed={mine!r} published={theirs!r} diff={diff:.3e}")
        for field in INT_FIELDS:
            mine_int = int(stats[field])
            theirs_int = int(reference[field])
            if mine_int != theirs_int:
                mismatches.append(f"{control}.{field}: recomputed={mine_int} published={theirs_int}")
        max_diff[control] = worst
    return mismatches, max_diff


def write_paired_tests(
    path: Path,
    recomputed: dict[str, dict[str, float | int | str]],
    max_diff: dict[str, float],
) -> None:
    """Write D's recomputed primary-comparison table."""
    columns = [*PUBLISHED_COLUMNS, "published_max_abs_diff"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for control in PRIMARY_CONTROLS:
            row = dict(recomputed[control])
            row["published_max_abs_diff"] = repr(float(max_diff.get(control, float("nan"))))
            writer.writerow({key: row[key] for key in columns})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE, help="directory with dev_queries.csv and dev_pairs.csv")
    parser.add_argument("--out", type=Path, default=SCRIPT_DIR, help="directory for paired_tests.csv")
    parser.add_argument("--n-resamples", type=int, default=DEFAULT_N_RESAMPLES, help="bootstrap and sign-flip draws (default 10000)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="NumPy PCG64 seed (default 20261223)")
    parser.add_argument("--tolerance", type=float, default=MATCH_TOL, help="absolute tolerance for float comparison")
    args = parser.parse_args(argv)

    if args.n_resamples < 1:
        parser.error("--n-resamples must be positive")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if not (args.tolerance >= 0.0 and np.isfinite(args.tolerance)):
        parser.error("--tolerance must be a finite non-negative number")

    try:
        rows = read_dev_queries(args.evidence / "dev_queries.csv")
        published = read_published_pairs(args.evidence / "dev_pairs.csv")
        recomputed = recompute_primary(rows, n_resamples=args.n_resamples, seed=args.seed)
        mismatches, max_diff = compare_with_published(recomputed, published, tolerance=args.tolerance)
        write_paired_tests(args.out / "paired_tests.csv", recomputed, max_diff)
    except BootstrapError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"queries={len(rows)} n_resamples={args.n_resamples} seed={args.seed} tolerance={args.tolerance:g}")
    header = f"{'control':<10} {'delta_pp':>9} {'95% CI (pp)':>19} {'domains_up':>10} {'W/T/L':>13} {'p':>10} {'Holm p':>10} {'leave-one-out (pp)':>20} {'max|diff|':>10}"
    print(header)
    print("-" * len(header))
    for control in PRIMARY_CONTROLS:
        row = recomputed[control]
        ci = f"[{100 * float(row['low']):.2f}, {100 * float(row['high']):.2f}]"
        wtl = f"{row['wins']}/{row['ties']}/{row['losses']}"
        lo = f"[{100 * float(row['leave_one_min']):.2f}, {100 * float(row['leave_one_max']):.2f}]"
        print(
            f"{control:<10} {100 * float(row['delta']):>9.2f} {ci:>19} {int(row['domains_up']):>7}/13 "
            f"{wtl:>13} {float(row['p']):>10.5f} {float(row['holm']):>10.5f} {lo:>20} {max_diff.get(control, float('nan')):>10.1e}"
        )
    if mismatches:
        print(f"FAIL: {len(mismatches)} field(s) differ from published dev_pairs.csv:", file=sys.stderr)
        for message in mismatches:
            print(f"  - {message}", file=sys.stderr)
        return 1
    print(f"PASS: all {len(PRIMARY_CONTROLS) * (len(FLOAT_FIELDS) + len(INT_FIELDS))} recomputed fields match dev_pairs.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
