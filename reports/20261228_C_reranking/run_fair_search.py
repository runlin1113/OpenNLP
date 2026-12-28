#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""成员 C｜公平调参可重跑脚本（member_C_reranking.md 阶段二 / P2-P3）。

在具备 RETECO_OUT/train.npz（特征缓存）与训练标签的机器上运行：

    set RETECO_OUT=results/20261228_C_fair
    set RETECO_DATA=data/raw/reteco_v1.1/track1_tempo
    python reports/20261228_C_reranking/run_fair_search.py

协议在 reports/20261228_C_reranking/protocol_v2.md 中先于结果冻结：
Main 与 NoContext 使用完全相同的折划分、参数预算、种子与选择规则。
只使用 train_fit 的折外宏平均 nDCG@10 选型；train_val 与 dev 不参与选参。
本脚本不会填充或推断任何未运行的分数：缺 train.npz 时直接退出并记录原因。
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
from rerank.inputs import OUT, DOMAINS  # noqa: E402
from rerank.learn import folds, matrix, predict, select, train, train_data  # noqa: E402

import numpy as np  # noqa: E402

LEAVES = (5, 9, 15)
ROUNDS = (160, 320, 480)
SEEDS = (20261223, 20261224, 20261225)
LR = 0.06
GROUPS = dict(Main=("dense", "ce", "lexical", "form", "peers", "reuse"),
              NoContext=("dense", "ce", "lexical", "form"))
DISCOUNT = 1 / np.log2(np.arange(2, 12))


def macro_of(pred, y, keys, totals):
    order = np.argsort(-pred, kind="stable")[:, :10]
    values = (np.take_along_axis(y, order, axis=1) @ DISCOUNT) / np.cumsum(DISCOUNT)[np.minimum(totals, 10) - 1]
    return float(np.mean([values[keys[:, 0] == d].mean() for d in DOMAINS]))


def main():
    if not (OUT / "train.npz").is_file():
        msg = (f"missing {OUT}/train.npz (feature cache). Fair search NOT RUN; "
               "no scores are fabricated. See C_HANDOFF.md §未运行项.")
        print(msg)
        (HERE / "fit.log").open("a", encoding="utf8").write(msg + "\n")
        return 2
    keys, cols, y, totals = train_data()
    fold = folds(keys)
    rows, begin = [], time.perf_counter()
    for method, groups in GROUPS.items():
        names = select(groups)
        x = matrix(cols, names)
        for leaves in LEAVES:
            for rounds in ROUNDS:
                pred = np.zeros_like(y, dtype=float)
                cost = 0.0
                for i in range(5):
                    for seed in SEEDS:
                        t0 = time.perf_counter()
                        m = train(x[fold != i], y[fold != i], names, "lambdarank",
                                  max(ROUNDS), seed, num_leaves=leaves)
                        pred[fold == i] += predict(m, x[fold == i], rounds) / len(SEEDS)
                        cost += time.perf_counter() - t0
                macro = macro_of(pred, y, keys, totals)
                rows.append(dict(method=method, groups=" ".join(groups), num_leaves=leaves,
                                 rounds=rounds, learning_rate=LR,
                                 seeds=",".join(map(str, SEEDS)), fold=5,
                                 fold_out_ndcg=macro, status="已运行", cost_seconds=round(cost, 3)))
                print(method, leaves, rounds, round(macro, 6), flush=True)
    with (HERE / "search_v2.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    best = {}
    for method in GROUPS:
        sub = [r for r in rows if r["method"] == method]
        threshold = max(r["fold_out_ndcg"] for r in sub) - 0.003
        b = min((r for r in sub if r["fold_out_ndcg"] >= threshold),
                key=lambda r: (r["num_leaves"], r["rounds"], -r["fold_out_ndcg"]))
        best[method] = dict(num_leaves=b["num_leaves"], rounds=b["rounds"], cv=b["fold_out_ndcg"])
    (HERE / "selected_v2.json").write_text(json.dumps(
        dict(protocol="protocol_v2.md", learning_rate=LR, seeds=list(SEEDS),
             selection_rule="train_fit 折外宏平均 nDCG@10；距最优 0.003 内先少叶、再少轮、再高分",
             per_method=best, total_seconds=round(time.perf_counter() - begin, 3)), indent=2), encoding="utf8")
    with (HERE / "fit.log").open("a", encoding="utf8") as f:
        f.write(f"fair search done: {len(rows)} configs, {round(time.perf_counter()-begin,3)}s\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
