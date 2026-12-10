import hashlib
import json
from pathlib import Path

import numpy as np
from huggingface_hub import HfApi

ROOT = Path("/workspace")
DATA = ROOT / "data/track1_tempo"
MODEL = ROOT / "models/ReasonIR-8B"
CACHE = ROOT / "results/all_domains_full_len512"

DATA_REPO = "DataScience-UIBK/RETECO-SemEval2027"
DATA_REV = "c21e10ba8aa60eaa201f60fc4604364469c5ec17"

MODEL_REPO = "reasonir/ReasonIR-8B"
MODEL_REV = "c3d0690370ff4a8c3d3882d8dfa85c43650034fa"

api = HfApi()

def hashes(path):
    sha256 = hashlib.sha256()
    sha1 = hashlib.sha1()
    sha1.update(f"blob {path.stat().st_size}\0".encode())

    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            sha256.update(block)
            sha1.update(block)

    return sha256.hexdigest(), sha1.hexdigest()

def verify(repo, revision, repo_type, root, paths):
    info = api.repo_info(
        repo_id=repo,
        revision=revision,
        repo_type=repo_type
    )

    if info.sha != revision:
        raise RuntimeError("Resolved revision mismatch")

    entries = [
        x for x in api.list_repo_tree(
            repo_id=repo,
            revision=revision,
            repo_type=repo_type,
            recursive=True
        )
        if hasattr(x, "blob_id")
    ]

    results = []

    for path in paths:
        rel = path.relative_to(root).as_posix()
        matches = [
            x for x in entries
            if x.path == rel
            or x.path.endswith("/" + rel)
        ]

        if len(matches) != 1:
            results.append({
                "file": rel,
                "status": "unresolved"
            })
            print("UNRESOLVED:", rel, flush=True)
            continue

        entry = matches[0]
        sha256, blob_sha1 = hashes(path)

        if entry.lfs:
            expected = entry.lfs.sha256
            actual = sha256
            algorithm = "sha256"
        else:
            expected = entry.blob_id
            actual = blob_sha1
            algorithm = "git_blob_sha1"

        ok = (
            actual == expected
            and path.stat().st_size == entry.size
        )

        results.append({
            "file": rel,
            "remote_path": entry.path,
            "status": "matched" if ok else "mismatch",
            "algorithm": algorithm,
            "expected": expected,
            "actual": actual,
            "sha256": sha256,
            "size": path.stat().st_size
        })

        print(
            "MATCH" if ok else "MISMATCH",
            rel,
            flush=True
        )

    return {
        "repository": repo,
        "revision": info.sha,
        "files": results,
        "verified": bool(results) and all(
            x["status"] == "matched"
            for x in results
        )
    }

report = {}

names = [
    "documents.jsonl",
    "examples_train.jsonl",
    "examples_dev.jsonl",
    "qrels_train.txt",
    "qrels_dev.txt"
]

data_files = [
    d / name
    for d in sorted(DATA.iterdir())
    if d.is_dir()
    for name in names
]

model_files = [
    p for p in sorted(MODEL.rglob("*"))
    if p.is_file()
    and ".cache" not in p.relative_to(MODEL).parts
]

for key, repo, rev, kind, root, paths in [
    ("dataset", DATA_REPO, DATA_REV,
     "dataset", DATA, data_files),
    ("model", MODEL_REPO, MODEL_REV,
     "model", MODEL, model_files)
]:
    try:
        report[key] = verify(
            repo, rev, kind, root, paths
        )
    except Exception as e:
        report[key] = {
            "verified": False,
            "error": repr(e)
        }
        print(key, "ERROR:", repr(e))

    output = ROOT / "evidence/identity" / f"{key}_verification.json"
    if output.exists():
        raise FileExistsError(output)

    output.write_text(
        json.dumps(report[key], indent=2),
        encoding="utf-8"
    )

print("\n===== CACHE AUDIT =====")

cache_report = []

for d in sorted(DATA.iterdir()):
    if not d.is_dir():
        continue

    domain = d.name
    location = CACHE / domain

    if domain == "iota":
        location = (
            ROOT / "results/iota_full_20261127_160353"
        )

    try:
        with (d / "documents.jsonl").open(
            encoding="utf-8-sig"
        ) as f:
            ids = [
                str(json.loads(line)["id"])
                for line in f if line.strip()
            ]

        saved_ids = json.loads(
            (location / "document_ids.json").read_text()
        )

        arr = np.load(
            location / "document_embeddings.npy",
            mmap_mode="r"
        )

        metadata = location / (
            "metadata.json" if domain == "iota"
            else "progress.json"
        )

        meta = json.loads(metadata.read_text())

        finite = all(
            np.isfinite(arr[i:i+4096]).all()
            for i in range(0, len(arr), 4096)
        )

        record = {
            "domain": domain,
            "path": str(location),
            "documents": len(ids),
            "ids_match": ids == saved_ids,
            "shape": list(arr.shape),
            "shape_match": arr.shape == (len(ids), 4096),
            "dtype": str(arr.dtype),
            "finite": finite,
            "metadata": meta
        }

        if domain != "iota":
            record["completed_match"] = (
                meta.get("completed") == len(ids)
            )
            config = meta.get("config", {})
            source = d / "documents.jsonl"

            record["source_size_match"] = (
                config.get("source_size")
                == source.stat().st_size
            )
            record["source_mtime_match"] = (
                config.get("source_mtime")
                == source.stat().st_mtime_ns
            )

        cache_report.append(record)

        print(json.dumps({
            k: v for k, v in record.items()
            if k != "metadata"
        }), flush=True)

    except Exception as e:
        cache_report.append({
            "domain": domain,
            "error": repr(e)
        })
        print(domain, "ERROR:", repr(e))

output = ROOT / "evidence/identity/cache_audit.json"

if output.exists():
    raise FileExistsError(output)

output.write_text(
    json.dumps(cache_report, indent=2),
    encoding="utf-8"
)

print("\n===== FINAL STATUS =====")
print("Dataset verified:", report["dataset"]["verified"])
print("Model verified:", report["model"]["verified"])
print("Cache domains:", len(cache_report))
print("Evidence saved:", ROOT / "evidence/identity")
