"""统一的英文文本预处理：GloVe 检索与 BM25 对照应共用此逻辑。

处理顺序：HTML 标签/实体清理 -> 小写 -> 字母数字 token -> 去停用词。
不做词干化、不去数字、不抽取时间，以免引入时间模块。
"""
from __future__ import annotations

import html
import re
from pathlib import Path

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_TAG_RE = re.compile(r"<[^>]+>")


def load_stopwords(path: str | Path) -> frozenset[str]:
    return frozenset(
        line.strip().lower()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def tokenize(text: str, stopwords: frozenset[str]) -> list[str]:
    text = html.unescape(text)
    text = _TAG_RE.sub(" ", text)
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in stopwords]
