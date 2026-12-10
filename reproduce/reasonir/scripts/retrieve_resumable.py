import argparse
import hashlib
import json
import math
import os
import random
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path("/workspace")
DATA = ROOT / "data/track1_tempo"
MODEL = ROOT / "models/ReasonIR-8B"
CACHE = ROOT / "results/all_domains_full_len512"
EVIDENCE = ROOT / "evidence/identity"

DATA_REV = "c21e10ba8aa60eaa201f60fc4604364469c5ec17"
MODEL_REV = "c3d0690370ff4a8c3d3882d8dfa85c43650034fa"

DOMAINS = [
    "iota", "quant", "law", "workplace",
    "cardano", "monero", "economics",
    "bitcoin", "politics", "genealogy",
    "travel", "hsm", "history"
]

parser = argparse.ArgumentParser()
parser.add_argument("--run-id", required=True)
parser.add_argument("--pilot", action="store_true")
parser.add_argument("--resume", action="store_true")
parser.add_argument("--budget", type=int, default=0)
parser.add_argument("--top-k", type=int, default=100)
args = parser.parse_args()

if not args.run_id.replace("_", "").replace("-", "").isalnum():
    raise ValueError("Invalid run ID")

OUT = ROOT / "results/supplement_runs" / args.run_id

domains = (
    ["iota", "law", "history"]
    if args.pilot else DOMAINS
)

groups = (
    [("dev", 512)]
    if args.pilot else [
        ("train", 512),
        ("dev", 512),
        ("dev", 256),
        ("dev", 1024)
    ]
)

def now():
    return datetime.now(timezone.utc).isoformat()

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def read(path):
    return json.loads(path.read_text())

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8388608), b""):
            h.update(b)
    return h.hexdigest()

def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True).encode()
    ).hexdigest()

def jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(x) for x in f if x.strip()]

config = {
    "dataset_revision": DATA_REV,
    "model_revision": MODEL_REV,
    "document_max_length": 512,
    "batch_size": 4,
    "top_k": args.top_k,
    "precision": "bfloat16",
    "vector_dtype": "float32",
    "normalize": True,
    "pooling": "mean",
    "prompt": None,
    "similarity": "cosine",
    "tie_break": "docid ascending",
    "domains": domains,
    "groups": [list(x) for x in groups],
    "pilot": args.pilot,
    "pilot_query_limit": 8 if args.pilot else None,
    "code_sha256": sha(Path(__file__)),
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "numpy": np.__version__
}

if args.resume:
    require(OUT.exists(), "Run does not exist")
    require(
        read(OUT / "config.json") == config,
        "RUN CONFIG MISMATCH"
    )
else:
    OUT.mkdir(parents=True, exist_ok=False)
    save(OUT / "config.json", config)

# Prevent concurrent writers for the same run.
import fcntl
lock = (OUT / ".lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

attempt = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
attempt_dir = OUT / "attempts" / attempt
attempt_dir.mkdir(parents=True)

started = time.perf_counter()
new_queries = 0

save(attempt_dir / "status.json", {
    "status": "running",
    "started": now(),
    "resume": args.resume,
    "command": sys.argv
})

def verify_identity(kind, root, revision):
    report = read(
        EVIDENCE / f"{kind}_verification_v2.json"
    )
    require(report["verified"], "Unverified " + kind)
    require(report["revision"] == revision,
            "Revision mismatch")

    for row in report["files"]:
        require(row["status"] == "matched",
                "Unmatched identity file")
        require(
            sha(root / row["file"]) == row["sha256"],
            "Changed file: " + row["file"]
        )

    return {
        row["file"]: row["sha256"]
        for row in report["files"]
    }

def phase_start():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    return time.perf_counter()

def phase_end(t):
    torch.cuda.synchronize()
    return {
        "seconds": time.perf_counter() - t,
        "peak_cuda_allocated_mib":
            torch.cuda.max_memory_allocated() / 1048576,
        "peak_cuda_reserved_mib":
            torch.cuda.max_memory_reserved() / 1048576,
        "process_lifetime_peak_rss_mib":
            resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss / 1024
    }

def execute():
    global new_queries

    t = time.perf_counter()

    data_hashes = verify_identity(
        "dataset", DATA, DATA_REV
    )
    model_hashes = verify_identity(
        "model", MODEL, MODEL_REV
    )

    identity = {
        "dataset": data_hashes,
        "model": model_hashes
    }

    identity_file = OUT / "identity.json"

    if identity_file.exists():
        require(read(identity_file) == identity,
                "Input identity changed")
    else:
        save(identity_file, identity)

    print("DATA AND MODEL IDENTITY PASSED", flush=True)

    identity_seconds = time.perf_counter() - t

    t = phase_start()

    model = SentenceTransformer(
        str(MODEL),
        trust_remote_code=True,
        device="cuda",
        model_kwargs={
            "torch_dtype": torch.bfloat16
        }
    )

    model.set_pooling_include_prompt(False)
    model.max_seq_length = 512
    model.eval()

    require(
        model.get_sentence_embedding_dimension() == 4096,
        "Wrong embedding dimension"
    )
    require(model.default_prompt_name is None,
            "Unexpected prompt")

    save(attempt_dir / "startup.json", {
        "identity_seconds": identity_seconds,
        "model_loading": phase_end(t),
        "gpu": torch.cuda.get_device_name(0)
    })

    def encode(texts, length):
        model.max_seq_length = length

        with torch.inference_mode():
            vectors = model.encode(
                texts,
                batch_size=4,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True
            )

        vectors = np.asarray(vectors, dtype=np.float32)

        require(np.isfinite(vectors).all(),
                "Invalid embeddings")

        return vectors

    for domain in domains:
        print("CACHE AUDIT:", domain, flush=True)

        location = CACHE / domain
        if domain == "iota":
            location = (
                ROOT / "results/iota_full_20261127_160353"
            )

        ep = location / "document_embeddings.npy"
        ip = location / "document_ids.json"
        mp = location / (
            "metadata.json" if domain == "iota"
            else "progress.json"
        )

        source = DATA / domain / "documents.jsonl"

        ids = read(ip)
        arr = np.load(ep, mmap_mode="r")
        meta = read(mp)
        mc = meta if domain == "iota" else meta["config"]

        require(mc["max_length"] == 512,
                "Cache length mismatch")
        require(mc["model_revision"] == MODEL_REV,
                "Cache model mismatch")
        require(mc["normalize_embeddings"] is True,
                "Cache normalization mismatch")
        require(mc["documents"] == len(ids),
                "Cache document count mismatch")
        require(arr.shape == (len(ids), 4096),
                "Wrong cache shape")
        require(arr.dtype == np.float32,
                "Wrong cache dtype")

        if domain != "iota":
            require(meta["completed"] == len(ids),
                    "Incomplete vectors")
            require(mc["source_size"] ==
                    source.stat().st_size,
                    "Source size mismatch")
            require(mc["source_mtime"] ==
                    source.stat().st_mtime_ns,
                    "Source timestamp mismatch")
        else:
            require(meta["full_corpus"] is True,
                    "Incomplete IOTA cache")
            require(meta["batch_size"] == 4,
                    "IOTA batch mismatch")

        key = {
            "domain": domain,
            "document_sha256": sha(source),
            "embedding_sha256": sha(ep),
            "ids_sha256": sha(ip),
            "metadata_sha256": sha(mp),
            "model_identity": digest(model_hashes),
            "code_sha256": config["code_sha256"],
            "document_max_length": 512
        }

        audit_path = OUT / "cache_audit" / f"{domain}.json"

        if audit_path.exists():
            audit = read(audit_path)

            require(audit["identity"] == key,
                    "CACHE IDENTITY MISMATCH")
            require(audit["min_cosine"] >= 0.999,
                    "Previous audit failed")

            print("Verified cache audit reused", flush=True)

        else:
            indices = sorted(
                random.Random(42).sample(
                    range(len(ids)), min(16, len(ids))
                )
            )
            selected = set(indices)
            texts = []
            actual_ids = []

            with source.open(encoding="utf-8-sig") as f:
                for i, line in enumerate(
                    x for x in f if x.strip()
                ):
                    row = json.loads(line)
                    actual_ids.append(str(row["id"]))

                    if i in selected:
                        texts.append(row["content"])

            require(actual_ids == ids,
                    "Document ID order mismatch")

            t = phase_start()
            fresh = encode(texts, 512)
            old = np.asarray(arr[indices])

            cos = (
                (fresh * old).sum(axis=1) /
                (np.linalg.norm(fresh, axis=1) *
                 np.linalg.norm(old, axis=1))
            )

            audit = {
                "identity": key,
                "sample_indices": indices,
                "sample_document_ids": [
                    ids[i] for i in indices
                ],
                "sample_cosines": cos.tolist(),
                "min_cosine": float(cos.min()),
                "mean_cosine": float(cos.mean()),
                "resources": phase_end(t),
                "provenance":
                    "legacy_cache_sample_validated"
            }

            save(audit_path, audit)

            require(audit["min_cosine"] >= 0.999,
                    "CACHE SAMPLE FAILED: " + domain)

        print(
            domain, "min_cosine:",
            audit["min_cosine"], flush=True
        )

        doc_ids = np.asarray(ids)

        for split, qlen in groups:

            group = f"{split}_q{qlen}_d512"
            dest = OUT / group / domain
            dest.mkdir(parents=True, exist_ok=True)

            query_file = (
                DATA / domain / f"examples_{split}.jsonl"
            )

            rows = jsonl(query_file)

            if args.pilot:
                rows = rows[:8]

            qids = [str(r["id"]) for r in rows]

            require(len(qids) == len(set(qids)),
                    "Duplicate query IDs")

            rank_config = {
                "cache_identity": key,
                "split": split,
                "query_length": qlen,
                "query_sha256": sha(query_file),
                "qrels_sha256": sha(
                    DATA / domain / f"qrels_{split}.txt"
                ),
                "selected_query_ids": qids,
                "top_k": args.top_k,
                "method": "original_query_only"
            }

            rp = dest / "rank_config.json"

            if rp.exists():
                require(read(rp) == rank_config,
                        "RANK CONFIG MISMATCH")
            else:
                save(rp, rank_config)

            rank_key = digest(rank_config)

            # One atomic checkpoint per query.
            for i, row in enumerate(rows):
                qid = qids[i]
                cp = dest / "checkpoints" / f"{i:06d}.json"

                if cp.exists():
                    record = read(cp)

                    require(record["rank_key"] == rank_key,
                            "Checkpoint config mismatch")
                    require(record["qid"] == qid,
                            "Checkpoint query mismatch")
                    require(
                        digest(record["ranking"]) ==
                        record["ranking_sha256"],
                        "Checkpoint payload mismatch"
                    )
                    continue

                t = phase_start()

                qvec = encode([row["query"]], qlen)[0]

                encoded = model.tokenize([row["query"]])
                actual_tokens = int(
                    encoded["attention_mask"].sum().item()
                )

                require(actual_tokens <= qlen,
                        "Truncation not applied")

                query_cost = phase_end(t)

                t = phase_start()

                scores = arr @ qvec

                require(np.isfinite(scores).all(),
                        "Invalid similarity")

                order = np.lexsort(
                    (doc_ids, -scores)
                )[:args.top_k]

                ranking = [
                    [str(doc_ids[j]), float(scores[j])]
                    for j in order
                ]

                retrieval_cost = phase_end(t)

                save(cp, {
                    "qid": qid,
                    "rank_key": rank_key,
                    "ranking": ranking,
                    "ranking_sha256": digest(ranking),
                    "actual_tokens": actual_tokens,
                    "query_encoding": query_cost,
                    "retrieval": retrieval_cost,
                    "finished": now()
                })

                new_queries += 1

                print(
                    "PROGRESS", group, domain,
                    f"{i+1}/{len(rows)}",
                    "new_queries=", new_queries,
                    "query_s=", round(query_cost["seconds"], 3),
                    "retrieve_s=",
                    round(retrieval_cost["seconds"], 3),
                    flush=True
                )

                if args.budget and new_queries >= args.budget:
                    return "paused"

            records = [
                read(dest / "checkpoints" / f"{i:06d}.json")
                for i in range(len(rows))
            ]

            run_path = dest / f"run_1a_{split}.trec"
            tmp = run_path.with_suffix(".tmp")

            with tmp.open("w") as f:
                for r in records:
                    for rank, (docid, score) in enumerate(
                        r["ranking"], 1
                    ):
                        f.write(
                            f'{r["qid"]} Q0 {docid} '
                            f'{rank} {score:.10f} '
                            f'reasonir8b_{group}\n'
                        )

            tmp.replace(run_path)

            save(dest / "completed.json", {
                "queries": len(records),
                "ranking_sha256": sha(run_path),
                "rank_key": rank_key,
                "query_seconds": sum(
                    r["query_encoding"]["seconds"]
                    for r in records
                ),
                "retrieval_seconds": sum(
                    r["retrieval"]["seconds"]
                    for r in records
                ),
                "peak_cuda_allocated_mib": max(
                    r["query_encoding"]["peak_cuda_allocated_mib"]
                    for r in records
                ),
                "finished": now()
            })

            print("DOMAIN COMPLETED",
                  group, domain, flush=True)

        del arr, doc_ids

    return "completed"

try:
    status = execute()

    save(attempt_dir / "status.json", {
        "status": status,
        "finished": now(),
        "new_queries": new_queries,
        "elapsed_seconds": time.perf_counter() - started,
        "command": sys.argv
    })

    print("FINAL STATUS:", status, flush=True)

except BaseException as e:
    save(attempt_dir / "status.json", {
        "status": "failed",
        "error": repr(e),
        "new_queries": new_queries,
        "elapsed_seconds": time.perf_counter() - started,
        "finished": now()
    })
    raise
