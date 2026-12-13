#!/usr/bin/env python3
"""下载固定 revision 的 RETECO v1.1 Track 1a 文件；原始语料不入 Git。"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REVISION = "c21e10ba8aa60eaa201f60fc4604364469c5ec17"
REPO_ID = "DataScience-UIBK/RETECO-SemEval2027"
PATTERNS = [
    "README.md", "split_manifest.json",
    "track1_tempo/*/documents.jsonl",
    "track1_tempo/*/examples_train.jsonl",
    "track1_tempo/*/examples_dev.jsonl",
    "track1_tempo/*/qrels_train.txt",
    "track1_tempo/*/qrels_dev.txt",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    args = parser.parse_args()
    path = snapshot_download(
        REPO_ID, repo_type="dataset", revision=REVISION,
        local_dir=str(args.output), allow_patterns=PATTERNS,
        endpoint=args.endpoint, max_workers=8,
    )
    print(path)


if __name__ == "__main__":
    main()
