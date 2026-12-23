"""Download the pinned RETECO v1.1 Track 1 snapshot into the local project."""

import argparse
import json
import os
from pathlib import Path

from baseline.artifacts import utc_now, write_json
from baseline.data_check import DOMAINS

REPO_ID = "DataScience-UIBK/RETECO-SemEval2027"
DATA_REVISION = "c21e10ba8aa60eaa201f60fc4604364469c5ec17"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/raw/reteco_v1.1"))
    parser.add_argument("--domains", nargs="+", choices=DOMAINS, help="download only these domains for an initial smoke run")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("HF_HOME", str(root / ".local/huggingface"))
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import HfApi, snapshot_download

    patterns = ["README.md", "split_manifest.json", "LICENSE*"]
    patterns.extend([f"track1_tempo/{domain}/*" for domain in args.domains] if args.domains else ["track1_tempo/*"])
    info = HfApi().dataset_info(REPO_ID, revision=DATA_REVISION)
    if info.sha != DATA_REVISION:
        raise ValueError(f"Unexpected dataset revision: {info.sha}")
    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "_" + "_".join(sorted(set(args.domains))) if args.domains else ""
    provenance_file = args.out / f"download_provenance{suffix}.json"
    provenance = {"repo_id": REPO_ID, "revision": info.sha, "allow_patterns": patterns,
                  "started_utc": utc_now(), "status": "downloading"}
    write_json(provenance_file, provenance)
    try:
        path = snapshot_download(
            repo_id=REPO_ID,
            repo_type="dataset",
            revision=DATA_REVISION,
            allow_patterns=patterns,
            local_dir=args.out,
            max_workers=4,
        )
        provenance["status"] = "completed"
    except Exception as exc:
        provenance.update(status="failed", error=str(exc))
        raise
    finally:
        provenance["finished_utc"] = utc_now()
        write_json(provenance_file, provenance)
    print(f"Downloaded pinned RETECO snapshot to {path}")


if __name__ == "__main__":
    main()
