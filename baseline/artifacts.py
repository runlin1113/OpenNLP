"""Small, auditable experiment artifact helpers."""

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_runs(out: Path, split: str, results: dict, reference_depth: int = 100) -> dict[str, Path]:
    paths = {
        "reference": out / f"run_1a_{split}.trec",
        "candidates": out / f"run_1a_{split}.top1000.trec",
    }
    if any(path.exists() for path in paths.values()):
        raise FileExistsError(f"refusing to overwrite run artifacts at {out}")
    out.mkdir(parents=True, exist_ok=True)
    with paths["reference"].open("x", encoding="utf-8", newline="\n") as reference:
        with paths["candidates"].open("x", encoding="utf-8", newline="\n") as candidates:
            for qid, docs in results.items():
                for rank, (docid, score) in enumerate(sorted(docs.items(), key=lambda item: -item[1])[:1000], 1):
                    candidates.write(f"{qid}\tQ0\t{docid}\t{rank}\t{score:.17g}\tbm25\n")
                    if rank <= reference_depth:
                        reference.write(f"{qid}\tQ0\t{docid}\t{rank}\t{score:.6f}\tbm25\n")
    return paths


def environment() -> dict:
    import psutil
    packages = {}
    for name in ("pyserini", "gensim", "pytrec-eval-terrier", "numpy", "scipy", "pyjnius", "huggingface_hub", "psutil", "pytest"):
        try:
            packages[name] = version(name)
        except Exception:
            packages[name] = "unavailable"
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpus": psutil.cpu_count(),
        "physical_ram_bytes": psutil.virtual_memory().total,
        "packages": packages,
        "pip_freeze": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines(),
    }
