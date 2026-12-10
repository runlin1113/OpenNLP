import json
import hashlib
from pathlib import Path
from huggingface_hub import HfApi

ROOT = Path("/workspace")
E = ROOT / "evidence/identity"
api = HfApi()

def hashes(path):
    h256 = hashlib.sha256()
    h1 = hashlib.sha1()
    h1.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8388608), b""):
            h256.update(b)
            h1.update(b)
    return h256.hexdigest(), h1.hexdigest()

for kind, root in [
    ("dataset", ROOT / "data/track1_tempo"),
    ("model", ROOT / "models/ReasonIR-8B")
]:
    report = json.loads(
        (E / f"{kind}_verification.json").read_text()
    )
    repo = report["repository"]
    rev = report["revision"]

    info = api.repo_info(
        repo, revision=rev, repo_type=kind
    )
    assert info.sha == rev

    entries = [
        e for e in api.list_repo_tree(
            repo, revision=rev,
            repo_type=kind, recursive=True
        )
        if hasattr(e, "blob_id")
    ]

    for row in report["files"]:
        if row["status"] == "matched":
            continue

        rel = row["file"]
        target = (
            "track1_tempo/" + rel
            if kind == "dataset" else rel
        )

        candidates = [
            e for e in entries if e.path == target
        ]

        if not candidates and kind == "dataset":
            candidates = [
                e for e in entries
                if e.path.endswith("/" + target)
            ]

        if len(candidates) != 1:
            print("UNRESOLVED:", rel)
            for e in entries:
                if e.path.endswith("/" + rel):
                    print("CANDIDATE:", e.path)
            continue

        entry = candidates[0]
        path = root / rel
        sha256, sha1 = hashes(path)

        actual = sha256 if entry.lfs else sha1
        expected = (
            entry.lfs.sha256 if entry.lfs
            else entry.blob_id
        )

        ok = (
            actual == expected
            and path.stat().st_size == entry.size
        )

        row.update({
            "status": "matched" if ok else "mismatch",
            "remote_path": entry.path,
            "algorithm": "sha256" if entry.lfs else "git_blob_sha1",
            "actual": actual,
            "expected": expected,
            "sha256": sha256,
            "size": path.stat().st_size
        })
        print(row["status"].upper(), rel, flush=True)

    report["verified"] = all(
        r["status"] == "matched"
        for r in report["files"]
    )

    out = E / f"{kind}_verification_v2.json"
    with out.open("x") as f:
        json.dump(report, f, indent=2)

    print(kind.upper(), "VERIFIED:", report["verified"])
