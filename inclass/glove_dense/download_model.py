#!/usr/bin/env python3
"""下载 GloVe 6B 100d；模型文件不入 Git。"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default="https://huggingface.co")
    args = parser.parse_args()
    path = snapshot_download(
        "SLU-CSCI4750/glove.6B.100d.txt", repo_type="dataset",
        local_dir=str(args.output), endpoint=args.endpoint, max_workers=4,
    )
    print(path)


if __name__ == "__main__":
    main()
