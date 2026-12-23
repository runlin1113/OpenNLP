"""Validate downloaded RETECO Track 1 data without rewriting the source files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from baseline.score import parse_qrels
from baseline.artifacts import sha256_file


DOMAINS = (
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


def _read_examples(path: Path) -> tuple[list[dict], list[str]]:
    records = []
    errors = []
    try:
        with path.open(encoding="utf-8") as stream:
            for line_number, raw in enumerate(stream, start=1):
                if not raw.strip():
                    continue
                try:
                    record = json.loads(raw)
                except json.JSONDecodeError as exc:
                    errors.append(f"{path.name}:{line_number}: invalid JSON: {exc.msg}")
                    continue
                if not isinstance(record, dict):
                    errors.append(f"{path.name}:{line_number}: expected JSON object")
                    continue
                if not record.get("id") or not isinstance(record.get("query"), str) or not record["query"].strip():
                    errors.append(f"{path.name}:{line_number}: missing id or query")
                if not isinstance(record.get("gold_ids"), list):
                    errors.append(f"{path.name}:{line_number}: gold_ids must be a list")
                records.append(record)
    except OSError as exc:
        errors.append(f"cannot read {path}: {exc}")
    return records, errors


def _qrels(path: Path) -> tuple[dict[str, dict[str, int]], list[str]]:
    try:
        return parse_qrels(path), []
    except (OSError, ValueError) as exc:
        return {}, [f"invalid qrels {path.name}: {exc}"]


def validate_domain(domain_dir: str | Path) -> dict[str, object]:
    domain_dir = Path(domain_dir)
    errors: list[str] = []
    docids: set[str] = set()
    document_count = 0
    empty_content = 0
    duplicate_docids = 0
    documents_path = domain_dir / "documents.jsonl"
    try:
        with documents_path.open(encoding="utf-8") as stream:
            for line_number, raw in enumerate(stream, start=1):
                if not raw.strip():
                    continue
                document_count += 1
                try:
                    document = json.loads(raw)
                except json.JSONDecodeError as exc:
                    errors.append(f"documents.jsonl:{line_number}: invalid JSON: {exc.msg}")
                    continue
                if not isinstance(document, dict):
                    errors.append(f"documents.jsonl:{line_number}: expected JSON object")
                    continue
                docid, content = document.get("id"), document.get("content")
                if not isinstance(docid, str) or not docid:
                    errors.append(f"documents.jsonl:{line_number}: missing string id")
                    continue
                if docid in docids:
                    duplicate_docids += 1
                docids.add(docid)
                if not isinstance(content, str) or not content.strip():
                    empty_content += 1
    except OSError as exc:
        errors.append(f"cannot read {documents_path}: {exc}")

    split_records: dict[str, list[dict]] = {}
    split_qrels: dict[str, dict[str, dict[str, int]]] = {}
    for split in ("train", "dev"):
        for required_name in (
            "steps_" + split + ".jsonl",
        ):
            if not (domain_dir / required_name).is_file():
                errors.append(f"missing required runner input: {required_name}")
        records, parse_errors = _read_examples(domain_dir / f"examples_{split}.jsonl")
        errors.extend(parse_errors)
        split_records[split] = records
        qrels, qrel_errors = _qrels(domain_dir / f"qrels_{split}.txt")
        errors.extend(qrel_errors)
        split_qrels[split] = qrels

    for split, records in split_records.items():
        qids = [str(record.get("id", "")) for record in records]
        if len(qids) != len(set(qids)):
            errors.append(f"{split}: duplicate query IDs")
        qrels = split_qrels[split]
        if set(qids) != set(qrels):
            errors.append(
                f"{split}: examples/qrels topic mismatch "
                f"(examples={len(qids)}, qrels={len(qrels)})"
            )
        for record in records:
            qid = str(record.get("id", ""))
            raw_gold = record.get("gold_ids")
            gold = set(str(docid) for docid in raw_gold) if isinstance(raw_gold, list) else set()
            judged = set(qrels.get(qid, {}))
            if gold != judged:
                errors.append(f"{split}: gold_ids/qrels mismatch for query {qid!r}")
        qrel_docids = {docid for judgements in qrels.values() for docid in judgements}
        missing_docids = qrel_docids - docids
        if missing_docids:
            errors.append(
                f"{split}: {len(missing_docids)} qrels document IDs missing from corpus "
                f"(examples: {sorted(missing_docids)[:3]})"
            )

    train_ids = {str(record.get("id", "")) for record in split_records.get("train", [])}
    dev_ids = {str(record.get("id", "")) for record in split_records.get("dev", [])}
    overlap = train_ids & dev_ids
    if overlap:
        errors.append(f"train/dev query leakage: {len(overlap)} shared IDs")
    if duplicate_docids:
        errors.append(f"duplicate corpus docids: {duplicate_docids}")
    if empty_content:
        errors.append(f"documents with empty content: {empty_content}")

    return {
        "domain": domain_dir.name,
        "documents": document_count,
        "unique_documents": len(docids),
        "train_queries": len(split_records.get("train", [])),
        "dev_queries": len(split_records.get("dev", [])),
        "train_qrels": sum(len(qrels) for qrels in split_qrels.get("train", {}).values()),
        "dev_qrels": sum(len(qrels) for qrels in split_qrels.get("dev", {}).values()),
        "train_ids": sorted(train_ids),
        "dev_ids": sorted(dev_ids),
        "file_sha256": {path.name: sha256_file(path) for path in sorted(domain_dir.iterdir()) if path.is_file()},
        "errors": errors,
    }


def check_manifest(manifest: dict, stats: list[dict]) -> list[str]:
    errors = []
    if manifest.get("version") != "1.1":
        errors.append(f"expected manifest version 1.1, found {manifest.get('version')!r}")
    declared = manifest.get("track1_tempo", {})
    for domain in stats:
        name = domain["domain"]
        expected = declared.get(name)
        if expected is None:
            errors.append(f"{name}: absent from split_manifest")
            continue
        if expected.get("documents") != domain["documents"]:
            errors.append(f"{name}: manifest documents count differs from corpus")
        for field in ("train_ids", "dev_ids"):
            if sorted(str(value) for value in expected.get(field, [])) != domain[field]:
                errors.append(f"{name}: manifest {field} differ from examples")
    return errors


def validate_dataset(
    data_dir: str | Path,
    expected_domains: int = 13,
    expected_documents: int = 1_167_159,
    expected_train_queries: int = 1_211,
    expected_dev_queries: int = 519,
) -> dict[str, object]:
    data_dir = Path(data_dir)
    track_dir = data_dir / "track1_tempo"
    if not track_dir.is_dir():
        raise FileNotFoundError(f"missing Track 1 directory: {track_dir}")
    domain_dirs = sorted(path for path in track_dir.iterdir() if path.is_dir())
    domains = [validate_domain(path) for path in domain_dirs]
    totals = {
        key: sum(int(domain[key]) for domain in domains)
        for key in ("documents", "unique_documents", "train_queries", "dev_queries", "train_qrels", "dev_qrels")
    }
    errors = [f"{domain['domain']}: {error}" for domain in domains for error in domain["errors"]]
    if len(domains) != expected_domains:
        errors.append(f"expected {expected_domains} domains, found {len(domains)}")
    if expected_domains == len(DOMAINS):
        found = {str(domain["domain"]) for domain in domains}
        if found != set(DOMAINS):
            errors.append(f"unexpected domain set: {sorted(found)}")
    for key, expected in (
        ("documents", expected_documents),
        ("train_queries", expected_train_queries),
        ("dev_queries", expected_dev_queries),
    ):
        if totals[key] != expected:
            errors.append(f"expected {expected} {key}, found {totals[key]}")
    manifest_path = data_dir / "split_manifest.json"
    if not manifest_path.is_file():
        errors.append("split_manifest.json is missing")
    else:
        errors.extend(check_manifest(json.loads(manifest_path.read_text(encoding="utf-8")), domains))
    return {"data_dir": data_dir.name if data_dir.is_absolute() else data_dir.as_posix(), "domain_count": len(domains), "totals": totals, "domains": domains, "errors": errors}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="RETECO data root")
    parser.add_argument("--out", type=Path, required=True, help="directory for validation report and CSV")
    parser.add_argument("--expected-domains", type=int, default=13)
    parser.add_argument("--expected-documents", type=int, default=1_167_159)
    parser.add_argument("--expected-train-queries", type=int, default=1_211)
    parser.add_argument("--expected-dev-queries", type=int, default=519)
    args = parser.parse_args()

    report = validate_dataset(
        args.data,
        args.expected_domains,
        args.expected_documents,
        args.expected_train_queries,
        args.expected_dev_queries,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "data_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.out / "data_stats.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["domain", "documents", "unique_documents", "train_queries", "dev_queries", "train_qrels", "dev_qrels"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for domain in report["domains"]:
            writer.writerow({field: domain[field] for field in fields})
        writer.writerow({"domain": "TOTAL", **report["totals"]})
    print(json.dumps({"domain_count": report["domain_count"], "totals": report["totals"], "errors": report["errors"]}, indent=2))
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
