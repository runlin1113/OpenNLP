"""Verify all pinned HF download metadata against actual local file contents."""

import argparse
import hashlib
from pathlib import Path

from baseline.artifacts import utc_now, write_json
from baseline.data_check import DOMAINS
from baseline.download_data import DATA_REVISION, REPO_ID


def content_identity(path: Path, etag: str) -> str:
    if len(etag) == 64:
        digest = hashlib.sha256()
    elif len(etag) == 40:
        # HF Git files use the Git blob object ID; LFS files use raw SHA-256.
        digest = hashlib.sha1()
        digest.update(f"blob {path.stat().st_size}\0".encode())
    else:
        raise ValueError(f"unsupported HF etag: {etag}")
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    names = ["documents.jsonl", "duplicate_map.json"] + [f"{kind}_{split}.{ext}" for split in ("train", "dev") for kind, ext in (("examples", "jsonl"), ("steps", "jsonl"), ("guidance", "jsonl"), ("qrels", "txt"), ("qrels_steps", "txt"))]
    expected = ["README.md", "split_manifest.json"] + [f"track1_tempo/{domain}/{name}" for domain in DOMAINS for name in names]
    records, errors = [], []
    for filename in expected:
        file = args.data / filename
        metadata = args.data / ".cache/huggingface/download" / (filename + ".metadata")
        if not file.is_file() or not metadata.is_file():
            errors.append(f"missing file or download metadata: {filename}")
            continue
        revision, etag, _timestamp = metadata.read_text(encoding="utf-8").splitlines()
        identity = content_identity(file, etag)
        matches = revision == DATA_REVISION and identity == etag
        records.append({"file": filename, "revision": revision, "etag": etag, "content_identity": identity, "matches": matches})
        if not matches:
            errors.append(f"revision or content identity mismatch: {filename}")
    report = {"verified_utc": utc_now(), "repo_id": REPO_ID, "revision": DATA_REVISION,
              "status": "completed" if not errors else "failed", "expected_files": len(expected),
              "verified_files": len(records), "files": records, "errors": errors}
    write_json(args.out, report)
    if errors:
        raise SystemExit(str(errors))
    write_json(args.data / "download_provenance.json", {key: value for key, value in report.items() if key != "files"})
    print(f"Verified {len(records)}/{len(expected)} pinned HF file identities; errors=0")


if __name__ == "__main__":
    main()
