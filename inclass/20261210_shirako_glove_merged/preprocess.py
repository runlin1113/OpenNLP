#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RETECO SemEval-2027 Task 1a / 课内方法组（组员 A + 组员 B）· 统一预处理管道

用途
----
BM25（组员 A，本目录）与 GloVe 平均池化检索（组员 B）必须共用**同一份**文本清洗
与分词逻辑。否则两组得分差异里会混入"分词不一致"这个变量，消融实验无效。

设计约束（对应小组任务书的"避坑"条款）
--------------------------------------
1. 纯标准库，零第三方依赖：组员 B 直接 `from preprocess import tokenize, PreprocessConfig`
   即可，不需要额外安装任何东西。
2. **完全不引入时间感知**：不抽取年份、不解析日期、不给时间词加权、不做时间过滤。
   年份（如 2023）只是一个普通的字母数字 token，和 "bitcoin" 一样参与统计。
   这是本组作为"无时间模块对照组"的立身之本。
3. 停用词表只含纯字母词条，不会误删 "2023" / "1942" 这类年份 token。
4. 配置可序列化 + 带指纹（fingerprint），写进每次实验的 manifest，满足可复现要求。

命令行自检
----------
    python preprocess.py --text "Why was there a jump in transactions per block in 2023?"
    python preprocess.py --export-config config.json
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

# ---------------------------------------------------------------------------
# 内置英文停用词表（NLTK English stopwords，198 词；与组员 B 同源，不依赖 nltk）
# 注意：不含任何年份、数字或日期表达式；含带撇号与无撇号两种形式，
# 在 [a-z0-9]+ 切分下由无撇号形式生效。来源：stopwords_en.txt（sha256 见 PROVENANCE）。
# ---------------------------------------------------------------------------
STOPWORDS_EN = frozenset("""
a about above after again against ain all am an and any
are aren aren't as at be because been before being below between
both but by can couldn couldn't d did didn didn't do does
doesn doesn't doing don don't down during each few for from further
had hadn hadn't has hasn hasn't have haven haven't having he he'd
he'll her here hers herself he's him himself his how i i'd
if i'll i'm in into is isn isn't it it'd it'll it's
its itself i've just ll m ma me mightn mightn't more most
mustn mustn't my myself needn needn't no nor not now o of
off on once only or other our ours ourselves out over own
re s same shan shan't she she'd she'll she's should shouldn shouldn't
should've so some such t than that that'll the their theirs them
themselves then there these they they'd they'll they're they've this those through
to too under until up ve very was wasn wasn't we we'd
we'll we're were weren weren't we've what when where which while who
whom why will with won won't wouldn wouldn't y you you'd you'll
your you're yours yourself yourselves you've
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+", re.ASCII)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class PreprocessConfig:
    """一次实验的完整预处理配置。任何一项改动都会改变 fingerprint。"""

    lowercase: bool = True
    strip_html: bool = True
    unicode_normalize: bool = True          # NFKC
    token_pattern: str = "alnum"           # "alnum"=正则切分 | "whitespace"=空格+标点切分
    remove_stopwords: bool = True
    keep_numbers: bool = True              # 必须为 True：年份是普通 token，不做时间特征
    min_token_len: int = 1

    def to_dict(self) -> dict:
        return asdict(self)

    def fingerprint(self, stopwords: Iterable[str] = STOPWORDS_EN) -> str:
        """把配置 + 停用词表一起哈希；写进结果 manifest 便于事后追溯。"""
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        sw_hash = hashlib.sha256(
            "\n".join(sorted(stopwords)).encode("utf-8")
        ).hexdigest()[:12]
        payload += "|stopwords:" + sw_hash
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


DEFAULT_CONFIG = PreprocessConfig()

# 可选的"对齐档"：关掉停用词过滤，用于和官方纯 Python starter / rank_bm25
# 在同一 token 输入下核对打分公式（正式对照组仍用 DEFAULT_CONFIG）。
ALIGN_CONFIG = PreprocessConfig(remove_stopwords=False)


def normalize_text(text: Optional[str], config: PreprocessConfig = DEFAULT_CONFIG) -> str:
    """Unicode 归一 -> 去 HTML -> 小写 -> 压空白。不做任何时间相关处理。"""
    if text is None:
        return ""
    s = str(text)
    if config.unicode_normalize:
        s = unicodedata.normalize("NFKC", s)
    if config.strip_html:
        s = html.unescape(s)
        s = _HTML_TAG_RE.sub(" ", s)
    if config.lowercase:
        s = s.lower()
    return _WS_RE.sub(" ", s).strip()


def tokenize(
    text: Optional[str],
    config: PreprocessConfig = DEFAULT_CONFIG,
    stopwords: Optional[Iterable[str]] = None,
) -> List[str]:
    """
    统一的 tokenize 入口。BM25 索引 / query 与 GloVe 平均池化都必须调用它。

    - "alnum"：正则 [a-z0-9]+ 切分（默认，等价于"按标点切开"）
    - "whitespace"：先按空格切开，再剥掉首尾标点（课内讲义最朴素的做法）
    """
    s = normalize_text(text, config)
    if not s:
        return []

    if config.token_pattern == "whitespace":
        # 课内讲义的朴素做法：所有标点统一换成空格，再按空格切。
        # 与 "alnum" 档产出同一 token 序列，便于 A/B 两组交叉核对。
        s = re.sub(r"[^\w\s]", " ", s, flags=re.ASCII)
        candidates = [p.lower() for p in s.split() if p]
    elif config.token_pattern == "alnum":
        candidates = _TOKEN_RE.findall(s)
    else:
        raise ValueError(f"unknown token_pattern: {config.token_pattern!r}")

    sw = frozenset(STOPWORDS_EN if stopwords is None else stopwords)
    out: List[str] = []
    for tok in candidates:
        if not tok or len(tok) < config.min_token_len:
            continue
        if not config.keep_numbers and tok.isdigit():
            # 关闭此项 = 隐式删掉年份，会污染"无时间模块"的对照定位，故默认禁止。
            continue
        if config.remove_stopwords and tok in sw:
            continue
        out.append(tok)
    return out


def tokenize_batch(
    texts: Sequence[Optional[str]],
    config: PreprocessConfig = DEFAULT_CONFIG,
    stopwords: Optional[Iterable[str]] = None,
) -> List[List[str]]:
    return [tokenize(t, config, stopwords) for t in texts]


def save_config(config: PreprocessConfig, path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(config.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_config(path: str | Path) -> PreprocessConfig:
    return PreprocessConfig(**json.loads(Path(path).read_text(encoding="utf-8")))


def main() -> None:
    ap = argparse.ArgumentParser(description="统一预处理管道自检 / 配置导出")
    ap.add_argument("--text", help="待分词的英文文本")
    ap.add_argument("--jsonl", help="可选：对 jsonl 文件的指定字段分词并打印前 N 条")
    ap.add_argument("--field", default="content", help="--jsonl 使用的字段名")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--no-stopwords", action="store_true", help="关闭停用词过滤（对齐档）")
    ap.add_argument("--whitespace", action="store_true", help="使用空格+标点切分")
    ap.add_argument("--export-config", help="把当前配置写到 json 文件")
    args = ap.parse_args()

    cfg = PreprocessConfig(
        remove_stopwords=not args.no_stopwords,
        token_pattern="whitespace" if args.whitespace else "alnum",
    )
    print(f"config      : {json.dumps(cfg.to_dict(), ensure_ascii=False)}")
    print(f"fingerprint : {cfg.fingerprint()}")
    print(f"stopwords   : {len(STOPWORDS_EN)} entries")

    if args.text:
        toks = tokenize(args.text, cfg)
        print(f"tokens({len(toks)}): {toks}")

    if args.jsonl:
        shown = 0
        with open(args.jsonl, encoding="utf-8") as f:
            for line in f:
                if not line.strip() or shown >= args.limit:
                    continue
                rec = json.loads(line)
                print(f"[{args.field}] {tokenize(rec.get(args.field, ''), cfg)}")
                shown += 1
        if shown == 0:
            print(f"(no records read from {args.jsonl})")

    if args.export_config:
        save_config(cfg, args.export_config)
        print(f"wrote {args.export_config}")


if __name__ == "__main__":
    main()
