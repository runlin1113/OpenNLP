#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""组员 B 的链路自检：合成语料 + 合成词向量（**不是真实 dev 分数**）。

用途
----
1. 验证「稀疏矩阵分批平均池化」与朴素逐词平均数值一致；
2. 验证年份数字被当作**普通 OOV 词**丢弃（把年份换掉，文档向量逐位不变），
   证明本方法确实不含任何时间逻辑；
3. 验证同分 tie-break（doc_id 降序）与组员 A 的 BM25 完全一致；
4. 验证 TREC 六列 run 可被组内 file_rank 公共评分器读取；
5. 复现「主题词重合但年份错配」的陷阱文档挤到前面的现象。

真实实验请用 glove_retrieval.py 跑 RETECO v1.1 全量语料。
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

from preprocess import PreprocessConfig, tokenize
from glove_retrieval import (load_glove, vectorize_docs, vectorize_queries,
                             search, write_trec_run)
from score_file_rank import score_domain

HERE = Path(__file__).resolve().parent
CFG = PreprocessConfig()                      # 与 A 的主档完全一致
DOMAINS = ("bitcoin", "economics", "history")
SEED = 20261210
DIM = 16

SPECS = {
    "bitcoin": {
        "query": "Why was there a jump in transactions per block on bitcoin in 2023?",
        "gold": [
            ("gold_2023_a", "In 2023 BRC-20 ordinals caused a jump in transactions "
                            "per block on the bitcoin network."),
            ("gold_2023_b", "April May 2023 transactions per block rose on bitcoin "
                            "because of BRC-20 tokens."),
        ],
        "trap": [
            ("trap_2017", "In 2017 a jump in transactions per block on bitcoin: "
                          "transactions per block jump 2017 bitcoin."),
            ("trap_2021", "In 2021 transactions per block jumped on bitcoin. jump "
                          "transactions per block bitcoin 2021."),
        ],
        "noise": ("irrelevant recipe for sourdough bread baking oven temperature "
                  "flour water starter crust"),
    },
    "economics": {
        "query": "What caused the inflation spike in 2008?",
        "gold": [
            ("gold_2008_a", "In 2008 the inflation spike was driven by energy prices "
                            "and supply shocks."),
            ("gold_2008_b", "The 2008 inflation spike followed a sharp rise in "
                            "commodity prices."),
        ],
        "trap": [
            ("trap_1998", "In 1998 an inflation spike was driven by energy prices "
                          "and supply shocks."),
            ("trap_2018", "In 2018 the inflation spike followed a rise in "
                          "commodity prices."),
        ],
        "noise": ("irrelevant recipe for sourdough bread baking oven temperature "
                  "flour water starter crust"),
    },
    "history": {
        "query": "Which treaty was signed in 1942?",
        "gold": [
            ("gold_1942_a", "In 1942 the treaty was signed after long negotiations "
                            "between the allied governments."),
            ("gold_1942_b", "The 1942 treaty signing ended the border dispute "
                            "after months of talks."),
        ],
        "trap": [
            ("trap_1936", "In 1936 the treaty was signed after long negotiations "
                          "between the allied governments."),
            ("trap_1951", "In 1951 the treaty signing ended the border dispute "
                          "after months of talks."),
        ],
        "noise": ("irrelevant recipe for sourdough bread baking oven temperature "
                  "flour water starter crust"),
    },
}


def build_demo_data(root: Path) -> None:
    for d in DOMAINS:
        folder = root / "track1_tempo" / d
        folder.mkdir(parents=True, exist_ok=True)
        spec = SPECS[d]
        docs, qrels = [], []
        for name, text in spec["gold"] + spec["trap"]:
            docs.append({"id": f"{d}/{name}.txt", "content": text})
        docs.append({"id": f"{d}/noise.txt", "content": spec["noise"]})
        with (folder / "documents.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for r in docs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with (folder / "examples_dev.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for qi in range(3):
                f.write(json.dumps({
                    "id": f"{d}_q{qi}", "query": spec["query"],
                    "gold_ids": [f"{d}/{n}.txt" for n, _ in spec["gold"]],
                }, ensure_ascii=False) + "\n")
        with (folder / "qrels_dev.txt").open("w", encoding="utf-8", newline="\n") as f:
            for qi in range(3):
                for n, _ in spec["gold"]:
                    f.write(f"{d}_q{qi}\t0\t{d}/{n}.txt\t1\n")
                for n, _ in spec["trap"]:
                    f.write(f"{d}_q{qi}\t0\t{d}/{n}.txt\t0\n")


def build_synthetic_glove(root: Path) -> tuple[Path, set, set]:
    """确定性合成词表：收录全部非数字 token，**刻意不收录年份数字**。"""
    words: set[str] = set()
    numeric: set[str] = set()
    for d in DOMAINS:
        spec = SPECS[d]
        texts = [spec["query"], spec["noise"]] + [t for _, t in spec["gold"] + spec["trap"]]
        for text in texts:
            for t in tokenize(text, CFG):
                (numeric if t.isdigit() else words).add(t)
    rng = np.random.default_rng(SEED)
    path = root / "glove_synthetic_16d.txt"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(f"{len(words)} {DIM}\n")
        for w in sorted(words):
            v = rng.normal(0.0, 1.0, DIM).astype(np.float32)
            f.write(w + " " + " ".join(f"{x:.6f}" for x in v) + "\n")
    return path, words, numeric


def self_check(root: Path, glove_path: Path, numeric: set) -> dict:
    vocab, E, gmeta = load_glove(glove_path)
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str) -> None:
        checks.append((name, bool(ok), detail))

    # 1) 年份数字全部 OOV
    oov_years = [y for y in sorted(numeric) if y not in vocab]
    check("年份数字全部为 OOV", len(oov_years) == len(numeric),
          f"numeric={sorted(numeric)} 全部不在词表 ({len(oov_years)}/{len(numeric)})")

    # 2) 稀疏矩阵平均池化 == 朴素逐词平均
    max_diff = 0.0
    for d in DOMAINS:
        corpus = root / "track1_tempo" / d / "documents.jsonl"
        D, ids, _ = vectorize_docs(corpus, vocab, E, CFG,
                                   batch_docs=2, pooling="mean", verbose=False)
        recs = {r["id"]: r["content"] for r in
                (json.loads(x) for x in corpus.read_text(encoding="utf-8").splitlines())}
        for i, docid in enumerate(ids):
            idxs = [vocab[t] for t in tokenize(recs[docid], CFG) if t in vocab]
            if not idxs:
                naive = np.zeros(E.shape[1], dtype=np.float32)
            else:
                naive = E[idxs].mean(axis=0)
                naive = naive / max(float(np.linalg.norm(naive)), 1e-12)
            max_diff = max(max_diff, float(np.max(np.abs(D[i] - naive))))
    check("稀疏分批池化 == 朴素逐词平均", max_diff < 1e-6,
          f"max |Δ| = {max_diff:.3e}（batch_docs=2 强制多批）")

    # 3) 换掉年份 -> 文档向量逐位不变（无时间逻辑的严格证据）
    corpus = root / "track1_tempo" / "bitcoin" / "documents.jsonl"
    recs = [json.loads(x) for x in corpus.read_text(encoding="utf-8").splitlines()]
    orig = next(r for r in recs if r["id"].endswith("gold_2023_a.txt"))
    changed = dict(orig, id="bitcoin/gold_2017_swapped.txt",
                   content=orig["content"].replace("2023", "2017"))
    tmp = root / "_year_swap"
    tmp.mkdir(exist_ok=True)
    with (tmp / "documents.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(orig, ensure_ascii=False) + "\n")
        f.write(json.dumps(changed, ensure_ascii=False) + "\n")
    D2, ids2, _ = vectorize_docs(tmp / "documents.jsonl", vocab, E, CFG,
                                 batch_docs=8, pooling="mean", verbose=False)
    swap_diff = float(np.max(np.abs(D2[0] - D2[1])))
    check("2023 -> 2017 后文档向量不变", swap_diff == 0.0,
          f"max |Δ| = {swap_diff:.3e}（向量逐位相等）")

    # 4) 同分 tie-break = doc_id 降序
    Q = np.vstack([D2[0], D2[0]])
    rows = search(Q, D2, ids2, ["q_same", "q_same"], top_k=2, batch_queries=2)
    order = [x[0] for x in rows[0][1]]
    check("同分按 doc_id 降序", order == sorted(ids2, reverse=True),
          f"排序={order}，期望={sorted(ids2, reverse=True)}")

    # 5) 端到端生成 run 并检查六列 / rank / score 单调
    runs = root / "demo_runs"
    all_rows = []
    trap_top1 = []
    for d in DOMAINS:
        folder = root / "track1_tempo" / d
        D, ids, dmeta = vectorize_docs(folder / "documents.jsonl", vocab, E, CFG,
                                       batch_docs=3, pooling="mean", verbose=False)
        queries = [json.loads(x) for x in
                   (folder / "examples_dev.jsonl").read_text(encoding="utf-8").splitlines()]
        Q, qmeta = vectorize_queries(queries, vocab, E, CFG)
        rows_d = search(Q, D, ids, [q["id"] for q in queries], top_k=10,
                        batch_queries=8)
        all_rows.extend(rows_d)
        write_trec_run(runs / "track1_tempo" / d / "run_1a_dev.trec",
                       rows_d, "glove_demo")
        top1 = rows_d[0][1][0][0]
        trap_top1.append("trap" in top1)
        checks.append((f"[{d}] 文档 OOV 率", True,
                       f"{dmeta['oov_rate']:.4f}（{dmeta['n_oov_tokens']} 个 OOV token）"))
    # 六列校验
    fmt_ok, n_lines = True, 0
    for p in sorted((runs / "track1_tempo").glob("*/run_1a_dev.trec")):
        groups: dict[str, list[tuple[int, float]]] = {}
        for line in p.read_text(encoding="utf-8").splitlines():
            cols = line.split("\t")
            if len(cols) != 6:
                fmt_ok = False
                continue
            groups.setdefault(cols[0], []).append((int(cols[3]), float(cols[4])))
        # rank / score 单调性按 qid 分组检查（每个 topic 从 rank=1 重新开始）
        for qid, seq in groups.items():
            prev_rank, prev_score = 0, None
            for rank, score in seq:
                if rank != prev_rank + 1 or (prev_score is not None
                                             and score > prev_score + 1e-9):
                    fmt_ok = False
                prev_rank, prev_score = rank, score
            n_lines += len(seq)
    check("TREC 六列 / rank 连续 / score 非递增", fmt_ok,
          f"{n_lines} 行，3 个域")

    # 6) 组内 file_rank 公共评分（仅合成数据，不可上报）
    per_domain = {d: score_domain(root, runs, d, "dev") for d in DOMAINS}
    macro = sum(v["ndcg_cut_10_file_rank"] for v in per_domain.values()) / len(DOMAINS)
    check("组内 file_rank 评分器可读", all(
        v["topics"] == 3 and v["missing_topics_counted_as_zero"] == 0
        for v in per_domain.values()),
        f"3 域 / 9 查询，合成 macro nDCG@10 = {macro:.4f}（非真实分数）")

    return {
        "checks": checks,
        "synthetic_macro_ndcg10": macro,
        "per_domain": {d: v["ndcg_cut_10_file_rank"] for d, v in per_domain.items()},
        "trap_top1_all_domains": all(trap_top1),
        "glove_meta": gmeta,
        "preprocess_fingerprint": CFG.fingerprint(),
    }


def to_markdown(r: dict) -> str:
    lines = [
        "# GloVe 稠密检索 · 合成数据链路自检",
        "",
        "> **非真实 dev 分数**。合成语料 / 合成词向量仅用于验证实现正确性；",
        "> 正式结果见 `results/20261210_shirako_glove_结果表.md`（RETECO v1.1 全量）。",
        "",
        f"- 预处理配置指纹：`{r['preprocess_fingerprint']}`（与组员 A 主档一致）",
        f"- 合成词表：`{r['glove_meta']['lowercase_vocab']}` 词 / "
        f"`{r['glove_meta']['dim']}` 维，刻意不含年份数字 token",
        f"- 合成 3 域 / 9 查询 macro nDCG@10 = **{r['synthetic_macro_ndcg10']:.4f}**",
        f"- 三个域 top-1 全部是「主题词重合但年份错配」的陷阱文档："
        f"**{'是' if r['trap_top1_all_domains'] else '否'}**",
        "",
        "## 校验项",
        "",
        "| 校验 | 结果 | 说明 |",
        "|---|---|---|",
    ]
    for name, ok, detail in r["checks"]:
        lines.append(f"| {name} | {'PASS' if ok else 'FAIL'} | {detail} |")
    lines += [
        "",
        "## 结论",
        "",
        "稀疏矩阵分批平均池化与朴素逐词平均数值一致；**把文档里的 2023 换成 2017，",
        "文档向量逐位不变** —— 年份数字被当作普通 OOV 词丢弃，本方法没有任何时间",
        "抽取/过滤/加权能力。这与组员 A 的 BM25 结论一致（BM25 把年份当低权重普通词，",
        "GloVe 则直接丢掉），共同支撑「基础检索无法区分主题相关但时间错配的文档」，",
        "也就是本项目后续时序模块要解决的痛点。",
        "",
        "---",
        "AI 辅助起草，数值来自实际运行；正式入报告前须经小组审核改写。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    root = HERE / "demo_data"
    build_demo_data(root)
    glove_path, words, numeric = build_synthetic_glove(root)
    result = self_check(root, glove_path, numeric)
    out = HERE / "results" / "20261210_shirako_glove_demo_selfcheck.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_markdown(result), encoding="utf-8")
    failed = [n for n, ok, _ in result["checks"] if not ok]
    print(to_markdown(result))
    print(f"\n[demo] report -> {out}")
    if failed:
        print(f"[demo] FAILED: {failed}", file=sys.stderr)
        sys.exit(1)
    print("[demo] ALL CHECKS PASSED (synthetic data only, NOT real dev scores)")


if __name__ == "__main__":
    main()
