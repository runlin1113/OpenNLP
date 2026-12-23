"""1a-only execution adapter; all retrieval is done by the pinned official class."""

import argparse
import importlib.util
import json
import time
from pathlib import Path

from baseline.artifacts import sha256_file, utc_now, write_json, write_runs
from baseline.runtime import configure_runtime
from baseline.data_check import check_manifest, validate_domain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-script", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--splits", nargs="+", choices=("train", "dev"), required=True)
    args = parser.parse_args()
    configure_runtime()
    # Verify the imported algorithm source even when the worker is called alone.
    from baseline.run_bm25 import _check_official_checkout
    _check_official_checkout(args.official_script)
    spec = importlib.util.spec_from_file_location("reteco_official", args.official_script)
    official = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(official)
    domain_dir = args.data / "track1_tempo" / args.domain
    validation = validate_domain(domain_dir)
    split_manifest = json.loads((args.data / "split_manifest.json").read_text(encoding="utf-8"))
    errors = validation["errors"] + check_manifest(split_manifest, [validation])
    if errors:
        raise ValueError(f"Refusing to retrieve on invalid data: {errors}")
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "data_validation.json", validation)
    doc_ids, documents = official.load_corpus(domain_dir / "documents.jsonl", "id")
    print(f"{args.domain}: building official index on {len(documents)} documents", flush=True)
    start = time.monotonic()
    retriever = official.OfficialBM25(documents, doc_ids)
    timings = {"index_seconds": time.monotonic() - start, "documents": len(doc_ids)}
    del documents
    metrics = {}
    hashes = {"documents.jsonl": sha256_file(domain_dir / "documents.jsonl")}
    for split in args.splits:
        queries, qids, gold = official.topics_1a(str(domain_dir), split)
        gold = official.restrict_to_corpus(gold, set(doc_ids))
        if set(qids) != set(gold):
            raise ValueError("Official query/gold restriction removed topics; inspect data before scoring")
        started = time.monotonic()
        results = retriever.search(queries, qids, desc=f"{args.domain}/1a/{split}")
        timings[f"search_{split}_seconds"] = time.monotonic() - started
        paths = write_runs(args.out, split, results)
        metrics[f"1a_{split}"] = official.calculate_retrieval_metrics(results, gold)
        for filename in (f"examples_{split}.jsonl", f"qrels_{split}.txt"):
            hashes[filename] = sha256_file(domain_dir / filename)
        for label, path in paths.items():
            hashes[f"output/{label}_{split}"] = sha256_file(path)
        print(f"{args.domain}/{split}: {metrics[f'1a_{split}']['NDCG@10']}", flush=True)
    write_json(args.out / "results.json", metrics)
    write_json(args.out / "timing.json", timings)
    write_json(args.out / "artifact_hashes.json", hashes)
    write_json(args.out / "completion.json", {"finished_utc": utc_now(), "status": "completed"})


if __name__ == "__main__":
    main()
