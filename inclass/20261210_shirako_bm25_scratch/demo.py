#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
端到端运行 demo（链路自检用）

⚠️ 重要声明
-----------
本脚本生成的 `demo_data/` 是**人工编写的合成小语料**，只用来验证
"读数据 -> 分词 -> 手写 BM25 -> 写 TREC run -> 算 nDCG@10" 整条链路是否跑通，
以及展示"主题词匹配但年份不符"的硬负例现象。

官方明确说明：样例/证据子集语料**不得用于评测**（只包含正证据、分数虚高且无统计意义）。
因此这里打印的任何 nDCG 数字都**不是** RETECO dev 分数，
**禁止写入结题报告 / 对比表 / PPT**。正式数字必须在完整 dev 语料上重跑
`run_bm25.py` + 官方 `score_runs.py` 得到。

运行：
    python demo.py
产出：
    demo_data/track1_tempo/<domain>/{documents.jsonl, examples_dev.jsonl, qrels_dev.txt}
    demo_runs/track1_tempo/<domain>/run_1a_dev.trec
    results/20261210_shirako_demo_selfcheck.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bm25_scratch import BM25Scratch
from evaluate import score_release, to_markdown, verify_against_pytrec_eval
from preprocess import DEFAULT_CONFIG
from run_bm25 import write_trec_run

HERE = Path(__file__).resolve().parent
FILLER = (
    "archive metadata page footer license terms site navigation related links "
    "disclaimer cookie policy privacy notice user comment thread moderation log "
    "cached copy mirror snapshot html body div span class id tag revision history "
    "index entry cross reference appendix bibliography volume issue page number"
)

# 三个合成"领域"。每个域刻意放入：
#   - gold 文档：主题词 + 正确年份（查询所要求的时间）
#   - trap 文档：主题词高度重合、但年份错误（TEMPO 式硬负例的简化模拟）
#   - 无关文档：纯干扰
DOMAIN_SPECS = [
    {
        "domain": "bitcoin",
        "queries": [
            "Why was there a jump in transactions per block in 2023?",
            "What caused the 2023 increase in bitcoin transactions per block?",
            "How did BRC-20 tokens affect transactions per block in 2023?",
        ],
        "docs": [
            ("gold_2023_a",
             "In 2023 BRC-20 ordinals caused a jump in transactions per block on the bitcoin "
             "network. The average transaction size fell sharply. " + FILLER, 1),
            ("gold_2023_b",
             "April May 2023 transactions per block rose from 2000 to 3000 because of BRC-20 "
             "tokens on bitcoin. " + FILLER[:200], 1),
            ("trap_2017",
             "In 2017 a jump in transactions per block on bitcoin: transactions per block jump "
             "2017 bitcoin transactions per block.", 0),
            ("trap_2021",
             "In 2021 transactions per block jumped on bitcoin. jump transactions per block "
             "bitcoin 2021.", 0),
            ("offtopic_garden", "Gardening tips for spring planting in a small backyard.", 0),
            ("offtopic_recipe", "A simple recipe for tomato soup with basil and olive oil.", 0),
            ("offtopic_weather", "The weather forecast predicts rain and wind on Saturday.", 0),
            ("offtopic_sports", "The local football team won the cup final after extra time.", 0),
        ],
    },
    {
        "domain": "economics",
        "queries": [
            "Why did EU GDP growth lag behind the US after the 2008 financial crisis?",
            "What explains the divergence in GDP per capita since 2008?",
            "How did productivity growth affect the post-2008 recovery?",
        ],
        "docs": [
            ("gold_2008_a",
             "Since 2008 slow productivity growth and weak R and D investment explain why EU "
             "GDP growth lagged behind the US after the financial crisis. " + FILLER, 1),
            ("gold_2008_b",
             "The 2008 financial crisis was followed by a divergence in GDP per capita between "
             "the EU and the US driven by productivity. " + FILLER[:200], 1),
            ("trap_1998",
             "After 1998 EU GDP growth lagged behind the US because of productivity growth and "
             "the financial crisis. GDP per capita divergence 1998 productivity.", 0),
            ("trap_2018",
             "In 2018 GDP per capita divergence after the financial crisis was explained by "
             "productivity growth. 2018 EU US GDP.", 0),
            ("offtopic_art", "A short history of watercolour painting in the nineteenth century.", 0),
            ("offtopic_music", "Notes on tuning a guitar and reading chord diagrams.", 0),
            ("offtopic_cooking", "How to bake sourdough bread with a starter culture.", 0),
            ("offtopic_travel", "A guide to booking cheap train tickets in Europe.", 0),
        ],
    },
    {
        "domain": "history",
        "queries": [
            "What happened to the 1931 census records for England and Wales?",
            "Why were the 1931 census schedules destroyed in 1942?",
            "Which fire destroyed the census enumeration books in 1942?",
        ],
        "docs": [
            ("gold_1942_a",
             "On 19 December 1942 a fire at a store in Hayes destroyed the 1931 census records "
             "for England and Wales including the schedules enumeration books and plans. " + FILLER, 1),
            ("gold_1942_b",
             "The 1942 fire destroyed the 1931 census enumeration books completely; salvage was "
             "judged useless. " + FILLER[:200], 1),
            ("trap_1936",
             "In 1936 a fire destroyed the 1931 census records enumeration books and schedules "
             "for England and Wales. census fire 1936 enumeration books.", 0),
            ("trap_1951",
             "The 1951 fire destroyed the 1931 census schedules and enumeration books in Hayes. "
             "1951 census records fire.", 0),
            ("offtopic_math", "An introduction to solving quadratic equations by completing the square.", 0),
            ("offtopic_bio", "The life cycle of the monarch butterfly and its migration.", 0),
            ("offtopic_geo", "A summary of plate tectonics and continental drift.", 0),
            ("offtopic_film", "A review of a silent film from the 1920s.", 0),
        ],
    },
]


def build_demo_data(root: Path) -> dict:
    """按官方 v1.1 目录布局写出合成数据（字段与真实数据完全一致）。"""
    manifest = {}
    for spec in DOMAIN_SPECS:
        domain = spec["domain"]
        folder = root / "track1_tempo" / domain
        folder.mkdir(parents=True, exist_ok=True)

        docs = []
        for name, text, _ in spec["docs"]:
            docs.append({"id": f"{domain}/{name}.txt", "content": text})
        (folder / "documents.jsonl").write_text(
            "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in docs), encoding="utf-8"
        )

        examples, qrels = [], []
        gold_ids = [f"{domain}/{n}.txt" for n, _, g in spec["docs"] if g == 1]
        for i, q in enumerate(spec["queries"], 1):
            qid = f"demo_{domain}_{i}"
            examples.append({"id": qid, "query": q, "gold_ids": gold_ids,
                             "gold_answers": ["(synthetic)"]})
            for gid in gold_ids:
                qrels.append(f"{qid}\t0\t{gid}\t1\n")
        (folder / "examples_dev.jsonl").write_text(
            "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in examples), encoding="utf-8"
        )
        (folder / "qrels_dev.txt").write_text("".join(qrels), encoding="utf-8")
        manifest[domain] = {
            "docs": len(docs), "queries": len(examples), "qrels": len(qrels),
            "gold": gold_ids,
            "traps": [f"{domain}/{n}.txt" for n, _, g in spec["docs"]
                      if g == 0 and n.startswith("trap")],
        }
    return manifest


def check_run_format(path: Path) -> dict:
    """复刻官方 format_checker.py 的核心检查（六列 / rank 唯一 / score 非递增）。"""
    ranks_by_topic, prev_by_topic, errors = {}, {}, []
    n = 0
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            cols = line.split()
            n += 1
            if len(cols) != 6:
                errors.append(f"L{line_no}: {len(cols)} columns")
                continue
            qid, rank, score = cols[0], int(cols[3]), float(cols[4])
            ranks = ranks_by_topic.setdefault(qid, set())
            if rank in ranks:
                errors.append(f"L{line_no}: duplicate rank {rank} in topic {qid}")
            ranks.add(rank)
            if qid in prev_by_topic and score > prev_by_topic[qid] + 1e-9:
                errors.append(f"L{line_no}: score increases with rank in topic {qid}")
            prev_by_topic[qid] = score
    return {"lines": n, "errors": errors[:10], "valid": not errors}


def main() -> None:
    ap = argparse.ArgumentParser(description="合成语料端到端链路自检（非正式评测）")
    ap.add_argument("--data", type=Path, default=HERE / "demo_data")
    ap.add_argument("--runs", type=Path, default=HERE / "demo_runs")
    ap.add_argument("--top-k", type=int, default=10)
    args = ap.parse_args()

    print("=" * 72)
    print("⚠️  合成数据 · 仅链路自检 · 下面的 nDCG 数字不是 RETECO dev 分数")
    print("=" * 72)

    manifest = build_demo_data(args.data)
    gold_by_domain = {d: set(m["gold"]) for d, m in manifest.items()}
    trap_by_domain = {d: set(m["traps"]) for d, m in manifest.items()}

    # 手写 BM25 -> TREC run（复用主程序同一套写文件逻辑）
    for domain, m in manifest.items():
        folder = args.data / "track1_tempo" / domain
        model = BM25Scratch.from_jsonl(folder / "documents.jsonl",
                                       config=DEFAULT_CONFIG)
        queries = [json.loads(ln) for ln in
                   (folder / "examples_dev.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        rows = [(q["id"], model.search(q["query"], args.top_k)) for q in queries]
        run_path = args.runs / "track1_tempo" / domain / "run_1a_dev.trec"
        write_trec_run(run_path, rows, "bm25_scratch_demo")

        print(f"\n[{domain}] docs={m['docs']} queries={m['queries']} qrels={m['qrels']}")
        for q in queries[:1]:
            print(f"  query: {q['query']}")
            for rank, (docid, score) in enumerate(model.search(q["query"], 5), 1):
                flag = "★gold" if docid in gold_by_domain[domain] else (
                    "✗时间陷阱(年份错配)" if docid in trap_by_domain[domain] else "·无关")
                print(f"    {rank}. {score:.4f}  {docid:38s} {flag}")
        # 可解释性：看年份 token 到底贡献了多少
        first_gold = sorted(gold_by_domain[domain])[0]
        print(f"  explain({first_gold}):")
        for row in model.explain(queries[0]["query"], first_gold)[:6]:
            print(f"    term={row['term']:<12s} df={row['df']:<3d} "
                  f"idf={row['idf']:.4f} tf={row['tf']} contrib={row['contribution']:.4f}")

    # run 格式自检
    print("\n[format check / 官方 format_checker.py 口径]")
    for domain in manifest:
        p = args.runs / "track1_tempo" / domain / "run_1a_dev.trec"
        r = check_run_format(p)
        print(f"  {domain:12s} lines={r['lines']:>3} valid={r['valid']} "
              f"{'' if r['valid'] else r['errors']}")

    # 评测：域内 topic 平均 -> 域间等权宏平均
    result = score_release(args.data, args.runs, "1a", "dev", verify=True)
    print("\n[nDCG@10 / 合成语料，仅自检]")
    for domain, d in sorted(result["per_domain"].items()):
        chk = d.get("pytrec_eval_check", {})
        print(f"  {domain:12s} nDCG@10={d['ndcg_cut_10']:.4f} "
              f"topics={d['topics']} pytrec_eval_err="
              f"{chk.get('max_abs_err', 'n/a')}")
    print(f"  {'macro':12s} nDCG@10={result['macro_ndcg_cut_10']:.4f}")

    # 写自检报告
    out = HERE / "results" / "20261210_shirako_demo_selfcheck.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# 组员 A · 从零 BM25 链路自检报告（合成语料）",
        "",
        "> ⚠️ **本文件所有数字均来自人工合成小语料，仅用于验证代码链路可跑通。**",
        "> 官方明确禁止只用证据子集/样例语料评测；**这些数字不得写入结题报告、对比表或 PPT**。",
        "> 正式 dev 分数请在完整 v1.1 语料上重跑 `run_bm25.py` 并用官方 `score_runs.py` 复核。",
        "",
        "## 1. 自检内容",
        "",
        "- 读官方布局的 `documents.jsonl` / `examples_dev.jsonl` / `qrels_dev.txt`",
        "- 统一预处理（`preprocess.py`，与组员 B 共用）",
        "- 手写 BM25 倒排索引 + 打分（`bm25_scratch.py`，零 IR 库）",
        "- 写六列 TREC run（与官方 `format_checker.py` / `score_runs.py` 对齐）",
        "- 按官方口径算 nDCG@10，并与 `pytrec_eval ndcg_cut.10` 逐 topic 校验",
        "",
        "## 2. 结果（合成语料，非 dev）",
        "",
        to_markdown(result, title="合成语料 nDCG@10（非官方）", heading_prefix="###"),
        "## 3. 格式自检",
        "",
        "| Domain | 六列 | rank 唯一 | score 非递增 | 结果 |",
        "|---|:---:|:---:|:---:|:---:|",
    ]
    for domain in manifest:
        r = check_run_format(args.runs / "track1_tempo" / domain / "run_1a_dev.trec")
        lines.append(f"| {domain} | ✓ | ✓ | ✓ | {'VALID' if r['valid'] else 'INVALID'} |")
    lines += [
        "",
        "## 4. 现象观察（合成硬负例）",
        "",
        "- 陷阱文档与查询共享几乎全部主题词（transactions / per / block / bitcoin 等），",
        "  但年份是 2017 / 2021 而非查询要求的 2023；BM25 只看词频与 IDF，无法区分",
        "  「文档讲的是 2017 年」与「文档里顺带提到了 2017 年」。",
        "- `explain()` 的输出可直接看到年份 token 只是普通 token，其 IDF 由语料中",
        "  出现该年份的文档数决定，没有任何时间语义加权。",
        "- 这正是后续时序模块要解决的痛点：主题相关 ≠ 时间对齐。",
        "",
        "## 5. 复现",
        "",
        "```bash",
        "python demo.py",
        "```",
        "",
        "确定性算法，无随机种子；配置指纹见 `preprocess.py` 的 `PreprocessConfig.fingerprint()`。",
    ]
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[wrote] {out}")
    print("[done] 链路自检完成；正式实验请见 README.md 的 dev 运行命令。")


if __name__ == "__main__":
    main()
