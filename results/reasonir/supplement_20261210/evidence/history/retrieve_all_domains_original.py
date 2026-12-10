import argparse
import csv
import json
import math
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

parser = argparse.ArgumentParser()
parser.add_argument("--batch-size", type=int, default=4)
parser.add_argument("--max-length", type=int, default=512)
parser.add_argument("--chunk-size", type=int, default=1024)
parser.add_argument("--top-k", type=int, default=100)
parser.add_argument("--domains", nargs="+", default=None)
args = parser.parse_args()

ROOT = Path("/workspace")
DATA = ROOT / "data/track1_tempo"
MODEL = ROOT / "models/ReasonIR-8B"
OUT = ROOT / f"results/all_domains_full_len{args.max_length}"
OLD_IOTA = ROOT / "results/iota_full_20261127_160353"

OUT.mkdir(parents=True, exist_ok=True)

DOMAINS = [
    "iota", "quant", "law", "workplace",
    "cardano", "monero", "economics",
    "bitcoin", "politics", "genealogy",
    "travel", "hsm", "history"
]

if args.domains:
    DOMAINS = args.domains

METRICS = ["Recall@10", "Recall@100", "MRR", "NDCG@10"]

start = time.time()


def read_jsonl(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def load_qrels(path):
    qrels = defaultdict(dict)
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            qid, _, docid, rel = line.split()
            qrels[qid][docid] = max(0, int(rel))
    return qrels


def evaluate(qrels, run):
    results = []

    for qid, relevant in qrels.items():
        retrieved = run.get(qid, [])
        total_rel = sum(v > 0 for v in relevant.values())

        def recall(k):
            hits = sum(
                relevant.get(doc, 0) > 0
                for doc in retrieved[:k]
            )
            return hits / total_rel if total_rel else 0.0

        rr = next(
            (
                1 / rank
                for rank, doc in enumerate(retrieved, 1)
                if relevant.get(doc, 0) > 0
            ),
            0.0
        )

        dcg = sum(
            (2 ** relevant.get(doc, 0) - 1)
            / math.log2(i + 2)
            for i, doc in enumerate(retrieved[:10])
        )

        ideal = sorted(relevant.values(), reverse=True)[:10]

        idcg = sum(
            (2 ** rel - 1) / math.log2(i + 2)
            for i, rel in enumerate(ideal)
        )

        results.append({
            "query_id": qid,
            "Recall@10": recall(10),
            "Recall@100": recall(100),
            "MRR": rr,
            "NDCG@10": dcg / idcg if idcg else 0.0
        })

    if not results:
        raise RuntimeError("No evaluable queries")

    metrics = {
        key: sum(r[key] for r in results) / len(results)
        for key in METRICS
    }

    return metrics, results


print("=" * 70)
print("ReasonIR-8B ALL DOMAIN RETRIEVAL")
print("=" * 70)
print("GPU:", torch.cuda.get_device_name(0))
print("Domains:", DOMAINS)
print("Batch size:", args.batch_size)
print("Max length:", args.max_length)
print("Output:", OUT)

print("\nLoading ReasonIR-8B...")

model = SentenceTransformer(
    str(MODEL),
    trust_remote_code=True,
    device="cuda",
    model_kwargs={"torch_dtype": torch.bfloat16}
)

model.set_pooling_include_prompt(False)
model.max_seq_length = args.max_length
model.eval()

dim = model.get_sentence_embedding_dimension()

print("Model loaded!")
print("Embedding dimension:", dim)


def encode(texts):
    with torch.inference_mode():
        embeddings = model.encode(
            texts,
            batch_size=args.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    if not np.isfinite(embeddings).all():
        raise RuntimeError("Invalid embeddings")

    return embeddings


def get_document_embeddings(domain, documents, domain_out):
    doc_ids = [str(x["id"]) for x in documents]

    if len(doc_ids) != len(set(doc_ids)):
        raise RuntimeError(f"Duplicate document IDs: {domain}")

    source = DATA / domain / "documents.jsonl"

    config = {
        "domain": domain,
        "documents": len(doc_ids),
        "dimension": dim,
        "max_length": args.max_length,
        "model_revision":
            "c3d0690370ff4a8c3d3882d8dfa85c43650034fa",
        "source_size": source.stat().st_size,
        "source_mtime": source.stat().st_mtime_ns,
        "normalize_embeddings": True
    }

    if domain == "iota" and args.max_length == 512:
        old_emb = OLD_IOTA / "document_embeddings.npy"
        old_ids = OLD_IOTA / "document_ids.json"
        old_meta = OLD_IOTA / "metadata.json"

        if all(p.exists() for p in [old_emb, old_ids, old_meta]):
            saved_ids = json.loads(old_ids.read_text())
            meta = json.loads(old_meta.read_text())

            arr = np.load(old_emb, mmap_mode="r")

            if (
                saved_ids == doc_ids
                and arr.shape == (len(doc_ids), dim)
                and meta.get("max_length") == 512
                and meta.get("full_corpus") is True
                and meta.get("normalize_embeddings") is True
                and meta.get("model_revision")
                    == config["model_revision"]
                and np.isfinite(arr).all()
            ):
                print("Reusing existing IOTA embeddings")
                return arr, doc_ids

    emb_path = domain_out / "document_embeddings.npy"
    ids_path = domain_out / "document_ids.json"
    progress_path = domain_out / "progress.json"

    if progress_path.exists():
        progress = json.loads(progress_path.read_text())

        if progress["config"] != config:
            raise RuntimeError(f"Cache configuration mismatch: {domain}")

        if json.loads(ids_path.read_text()) != doc_ids:
            raise RuntimeError(f"Cached document IDs mismatch: {domain}")

        completed = progress["completed"]

        arr = np.lib.format.open_memmap(
            emb_path,
            mode="r+"
        )

        if arr.shape != (len(doc_ids), dim):
            raise RuntimeError("Cached embedding shape mismatch")

        if not 0 <= completed <= len(doc_ids):
            raise RuntimeError("Invalid checkpoint")

        print(f"Resume: {completed}/{len(doc_ids)}")

    else:
        arr = np.lib.format.open_memmap(
            emb_path,
            mode="w+",
            dtype=np.float32,
            shape=(len(doc_ids), dim)
        )

        completed = 0

        save_json(ids_path, doc_ids)
        save_json(progress_path, {
            "config": config,
            "completed": completed
        })

    encoding_start = time.time()
    initial_completed = completed

    for left in range(completed, len(documents), args.chunk_size):
        right = min(left + args.chunk_size, len(documents))

        texts = [
            x["content"]
            for x in documents[left:right]
        ]

        arr[left:right] = encode(texts)
        arr.flush()

        save_json(progress_path, {
            "config": config,
            "completed": right
        })

        elapsed = max(time.time() - encoding_start, 1e-6)
        speed = (right - initial_completed) / elapsed

        print(
            f"[{domain}] "
            f"{right}/{len(documents)} "
            f"({right / len(documents) * 100:.2f}%) "
            f"{speed:.2f} docs/s",
            flush=True
        )

    print(f"[{domain}] Document encoding completed")

    return arr, doc_ids


def write_summary():
    rows = []

    for path in sorted(OUT.glob("*/metrics.json")):
        rows.append(json.loads(path.read_text()))

    if not rows:
        return

    fields = [
        "Domain", "Documents", "Queries",
        *METRICS, "Elapsed_seconds"
    ]

    with open(OUT / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    total_queries = sum(r["Queries"] for r in rows)

    domain_macro = {
        key: sum(r[key] for r in rows) / len(rows)
        for key in METRICS
    }

    query_macro = {
        key: sum(r[key] * r["Queries"] for r in rows)
             / total_queries
        for key in METRICS
    }

    summary = {
        "completed_domains": len(rows),
        "total_documents": sum(r["Documents"] for r in rows),
        "total_queries": total_queries,
        "domain_macro": domain_macro,
        "query_macro": query_macro
    }

    save_json(OUT / "overall_metrics.json", summary)

    print("\n===== CURRENT SUMMARY =====")
    print("Completed domains:", len(rows), "/13")
    print("Evaluated queries:", total_queries)

    print("\nDomain macro:")
    for key, value in domain_macro.items():
        print(f"{key:12s}: {value:.4f}")

    print("\nQuery macro:")
    for key, value in query_macro.items():
        print(f"{key:12s}: {value:.4f}")


for index, domain in enumerate(DOMAINS, 1):

    domain_start = time.time()
    domain_out = OUT / domain
    domain_out.mkdir(exist_ok=True)

    print("\n" + "=" * 70)
    print(f"DOMAIN {index}/{len(DOMAINS)}: {domain}")
    print("=" * 70)

    metrics_path = domain_out / "metrics.json"

    if (
        metrics_path.exists()
        and (domain_out / "run_1a_dev.trec").exists()
        and (domain_out / "per_query_metrics.json").exists()
    ):
        print("Already completed. Skipping.")
        continue

    documents = read_jsonl(
        DATA / domain / "documents.jsonl"
    )

    examples = read_jsonl(
        DATA / domain / "examples_dev.jsonl"
    )

    print("Documents:", len(documents))
    print("Dev queries:", len(examples))

    doc_embeddings, doc_ids = get_document_embeddings(
        domain, documents, domain_out
    )

    print("Encoding dev queries...")

    query_ids = [str(x["id"]) for x in examples]
    queries = [x["query"] for x in examples]

    if len(query_ids) != len(set(query_ids)):
        raise RuntimeError("Duplicate query IDs")

    query_embeddings = encode(queries)

    qrels = load_qrels(
        DATA / domain / "qrels_dev.txt"
    )

    missing_queries = set(qrels) - set(query_ids)

    if missing_queries:
        raise RuntimeError(
            f"Missing query IDs: {missing_queries}"
        )

    run = {}
    doc_ids_np = np.asarray(doc_ids)

    run_path = domain_out / "run_1a_dev.trec"

    print("Retrieving top documents...")

    with open(run_path, "w", encoding="utf-8") as f:

        for qid, query_embedding in zip(
            query_ids, query_embeddings
        ):
            scores = doc_embeddings @ query_embedding

            if not np.isfinite(scores).all():
                raise RuntimeError("Invalid similarity scores")

            indices = np.lexsort(
                (doc_ids_np, -scores)
            )[:args.top_k]

            retrieved = []

            for rank, idx in enumerate(indices, 1):
                docid = doc_ids[int(idx)]
                score = float(scores[idx])

                retrieved.append(docid)

                f.write(
                    f"{qid} Q0 {docid} "
                    f"{rank} {score:.10f} reasonir8b_full\n"
                )

            run[qid] = retrieved

    metrics, per_query = evaluate(qrels, run)

    result = {
        "Domain": domain,
        "Documents": len(documents),
        "Queries": len(per_query),
        **metrics,
        "Elapsed_seconds": round(
            time.time() - domain_start, 2
        )
    }

    save_json(
        domain_out / "per_query_metrics.json",
        per_query
    )

    save_json(metrics_path, result)

    print(f"\n===== {domain.upper()} RESULTS =====")

    for key, value in metrics.items():
        print(f"{key:12s}: {value:.4f}")

    del documents, doc_embeddings, query_embeddings

    torch.cuda.empty_cache()

    write_summary()

write_summary()

print("\n" + "=" * 70)
print("ALL REQUESTED DOMAINS COMPLETED")
print("Output:", OUT)
print("Total seconds:", round(time.time() - start, 2))
print("=" * 70)
