"""Tests for validate_submission.py: one valid package and all rejection classes.

Run from the repository root:

    python -m unittest -v reports/evaluation/test_validate_submission.py
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import validate_submission as validator  # noqa: E402

DOMAINS = validator.DOMAINS
DEPTH = 3


def write_jsonl(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_fixture(root: Path) -> tuple[Path, Path]:
    """Create a tiny 13-domain RETECO-like data root and a valid run root."""
    data = root / "data"
    runs = root / "runs"
    for domain in DOMAINS:
        folder = data / "track1_tempo" / domain
        write_jsonl(folder / "examples_dev.jsonl", [
            {"id": f"{domain}_q1", "query": "first query"},
            {"id": f"{domain}_q2", "query": "second query"},
        ])
        write_jsonl(folder / "documents.jsonl", [
            {"id": f"{domain}_d1", "content": "one"},
            {"id": f"{domain}_d2", "content": "two"},
            {"id": f"{domain}_d3", "content": "three"},
        ])
        lines = []
        for qid in (f"{domain}_q1", f"{domain}_q2"):
            for rank, doc in enumerate((f"{domain}_d1", f"{domain}_d2", f"{domain}_d3"), start=1):
                lines.append(f"{qid} Q0 {doc} {rank} {DEPTH - rank + 1:.1f} memberD\n")
        run_path = runs / domain / "run_1a_dev.trec"
        run_path.parent.mkdir(parents=True, exist_ok=True)
        run_path.write_text("".join(lines), encoding="utf-8", newline="\n")
    return data, runs


class ValidatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.data, self.runs = build_fixture(self.root)
        self.report_path = self.root / "report.json"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # ------------------------------------------------------------------ helpers
    def run_file(self, domain: str = "bitcoin") -> Path:
        return self.runs / domain / "run_1a_dev.trec"

    def read_lines(self, domain: str = "bitcoin") -> list[str]:
        return self.run_file(domain).read_text(encoding="utf-8").splitlines()

    def write_lines(self, lines: list[str], domain: str = "bitcoin") -> None:
        self.run_file(domain).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    def run_cli(self, *extra: str) -> int:
        argv = ["--runs", str(self.runs), "--data", str(self.data), "--split", "dev", "--report", str(self.report_path), *extra]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return validator.main(argv)

    def report(self) -> dict:
        return json.loads(self.report_path.read_text(encoding="utf-8"))

    def error_codes(self) -> list[str]:
        return [item["code"] for item in self.report()["errors"]]

    # -------------------------------------------------------------- valid package
    def test_valid_package_is_accepted(self) -> None:
        code = self.run_cli("--expected-depth", str(DEPTH))
        self.assertEqual(code, 0)
        report = self.report()
        self.assertEqual(report["summary"]["errors"], 0)
        self.assertEqual(report["summary"]["warnings"], 0)
        self.assertEqual(report["summary"]["expected_queries"], 26)
        self.assertEqual(report["summary"]["queries_present"], 26)
        self.assertEqual(report["summary"]["total_rows"], 78)
        self.assertEqual(len(report["per_domain"]), 13)
        for domain in DOMAINS:
            stats = report["per_domain"][domain]
            self.assertEqual(stats["queries_present"], 2)
            self.assertEqual(stats["rows"], 6)
            self.assertEqual(stats["missing_queries"], 0)

    # ------------------------------------------------------- class 1: missing query
    def test_missing_official_query_is_rejected(self) -> None:
        lines = [line for line in self.read_lines() if not line.startswith("bitcoin_q2 ")]
        self.write_lines(lines)
        code = self.run_cli()
        self.assertEqual(code, 1)
        report = self.report()
        self.assertIn("MISSING_QUERY", self.error_codes())
        self.assertEqual(report["per_domain"]["bitcoin"]["missing_queries"], 1)
        self.assertEqual(report["per_domain"]["bitcoin"]["queries_present"], 1)
        self.assertEqual(report["summary"]["errors"], 1)

    # --------------------------------------------------- class 2: wrong-domain doc id
    def test_wrong_domain_document_is_rejected(self) -> None:
        lines = self.read_lines()
        lines[0] = lines[0].replace("bitcoin_d1", "cardano_d1")
        self.write_lines(lines)
        code = self.run_cli()
        self.assertEqual(code, 1)
        report = self.report()
        self.assertEqual(self.error_codes(), ["WRONG_DOMAIN_DOC"])
        self.assertEqual(report["per_domain"]["bitcoin"]["wrong_domain_docs"], 1)
        self.assertEqual(report["errors"][0]["line"], 1)

    # ------------------------------------------------------ class 3: duplicate doc
    def test_duplicate_document_in_query_is_rejected(self) -> None:
        lines = self.read_lines()
        lines[1] = lines[1].replace("bitcoin_d2", "bitcoin_d1")
        self.write_lines(lines)
        code = self.run_cli()
        self.assertEqual(code, 1)
        self.assertEqual(self.error_codes(), ["DUPLICATE_DOC"])
        self.assertEqual(self.report()["per_domain"]["bitcoin"]["duplicate_docs"], 1)

    # ------------------------------------------------- class 4: duplicate/bad ranks
    def test_duplicate_rank_is_rejected(self) -> None:
        lines = self.read_lines()
        lines[1] = lines[1].replace("bitcoin_d2 2 ", "bitcoin_d2 1 ")
        self.write_lines(lines)
        code = self.run_cli()
        self.assertEqual(code, 1)
        self.assertEqual(self.error_codes(), ["BAD_RANK"])
        self.assertIn("repeated", self.report()["errors"][0]["detail"])

    def test_non_contiguous_ranks_are_rejected(self) -> None:
        lines = self.read_lines()
        lines[2] = lines[2].replace("bitcoin_d3 3 ", "bitcoin_d3 4 ")
        self.write_lines(lines)
        code = self.run_cli()
        self.assertEqual(code, 1)
        report = self.report()
        self.assertEqual(self.error_codes(), ["BAD_RANK"])
        self.assertIn("first gap at 3", report["errors"][0]["detail"])

    def test_zero_rank_is_rejected(self) -> None:
        lines = self.read_lines()
        lines[0] = lines[0].replace("bitcoin_d1 1 ", "bitcoin_d1 0 ")
        self.write_lines(lines)
        code = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("BAD_RANK", self.error_codes())

    # ----------------------------------------------------- class 5: bad score values
    def test_nan_score_is_rejected(self) -> None:
        lines = self.read_lines()
        parts = lines[0].split()
        parts[4] = "nan"
        lines[0] = " ".join(parts)
        self.write_lines(lines)
        code = self.run_cli()
        self.assertEqual(code, 1)
        self.assertEqual(self.error_codes(), ["BAD_SCORE"])

    def test_infinite_score_is_rejected(self) -> None:
        lines = self.read_lines()
        parts = lines[0].split()
        parts[4] = "inf"
        lines[0] = " ".join(parts)
        self.write_lines(lines)
        code = self.run_cli()
        self.assertEqual(code, 1)
        self.assertEqual(self.error_codes(), ["BAD_SCORE"])

    def test_unparsable_score_is_rejected(self) -> None:
        lines = self.read_lines()
        parts = lines[0].split()
        parts[4] = "not-a-number"
        lines[0] = " ".join(parts)
        self.write_lines(lines)
        code = self.run_cli()
        self.assertEqual(code, 1)
        self.assertEqual(self.error_codes(), ["BAD_SCORE"])

    # ------------------------------------------------------------- extra rejections
    def test_malformed_line_is_rejected(self) -> None:
        lines = self.read_lines()
        lines.append("bitcoin_q1 Q0 bitcoin_d1 4 0.1 memberD extra_column")
        self.write_lines(lines)
        code = self.run_cli()
        self.assertEqual(code, 1)
        self.assertEqual(self.error_codes(), ["MALFORMED_LINE"])
        self.assertEqual(self.report()["per_domain"]["bitcoin"]["malformed_lines"], 1)

    def test_unknown_query_is_rejected(self) -> None:
        lines = self.read_lines()
        lines.append("bitcoin_q9 Q0 bitcoin_d1 1 0.5 memberD")
        self.write_lines(lines)
        code = self.run_cli()
        self.assertEqual(code, 1)
        self.assertEqual(self.error_codes(), ["UNKNOWN_QUERY"])

    def test_increasing_scores_are_rejected(self) -> None:
        lines = []
        for index, line in enumerate(self.read_lines()):
            parts = line.split()
            parts[4] = str(index + 1)
            lines.append(" ".join(parts))
        self.write_lines(lines)
        code = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("SCORE_ORDER", self.error_codes())

    def test_score_tie_is_only_a_warning(self) -> None:
        lines = self.read_lines()
        parts = lines[1].split()
        parts[4] = "3.0"
        lines[1] = " ".join(parts)
        self.write_lines(lines)
        code = self.run_cli()
        self.assertEqual(code, 0)
        report = self.report()
        self.assertEqual(report["summary"]["errors"], 0)
        self.assertGreaterEqual(report["summary"]["warnings"], 1)
        self.assertEqual(report["warnings"][0]["code"], "SCORE_TIE")

    def test_missing_run_file_is_rejected(self) -> None:
        self.run_file("law").unlink()
        code = self.run_cli()
        self.assertEqual(code, 1)
        report = self.report()
        self.assertEqual(self.error_codes(), ["MISSING_RUN_FILE"])
        self.assertEqual(report["per_domain"]["law"]["missing_queries"], 2)

    def test_expected_depth_is_enforced(self) -> None:
        code = self.run_cli("--expected-depth", str(DEPTH + 1))
        self.assertEqual(code, 1)
        self.assertIn("BAD_DEPTH", self.error_codes())

    def test_unknown_domain_argument_exits_with_usage_error(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                self.run_cli("--domains", "not_a_domain")
        self.assertEqual(raised.exception.code, 2)

    def test_missing_data_root_exits_with_input_error(self) -> None:
        argv = ["--runs", str(self.runs), "--data", str(self.root / "missing"), "--split", "dev"]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = validator.main(argv)
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
