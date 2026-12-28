#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""从发布证据生成成员 C 的可回溯表格（不手写任何数字）。

运行： python build_c_tables.py
输入： rerank/evidence/20261223/{split_manifest,selection,dev_summary,dev_queries}.csv
输出： folds.csv / search.csv / ablation.csv / cases.csv / endpoints.csv
"""
from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "rerank" / "evidence" / "20261223"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def read(name):
    with (EVIDENCE / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows, fields=None):
    fields = fields or list(rows[0])
    with (HERE / name).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


def build_folds():
    from rerank.learn import folds
    import numpy as np
    rows = read("split_manifest.csv")
    fit = [r for r in rows if r["split"] == "train_fit"]
    keys = np.asarray([(r["domain"], r["qid"]) for r in fit], dtype=object)
    f = folds(keys)
    write("folds.csv", [dict(domain=k[0], qid=k[1], split="train_fit", fold=int(v))
                        for k, v in zip(keys, f)])


def build_search():
    sel = read("selection.csv")
    rows = []
    for r in sel:
        rows.append(dict(method="Main(release_sweep)", groups=r["groups"],
                         num_leaves=9, rounds=int(r["rounds"]), learning_rate=0.06,
                         seeds="20261223,20261224,20261225", fold_out_ndcg=r["macro"],
                         selection_rule="released 20261223 sweep (within 0.003 of best: fewer features, fewer rounds)",
                         status="已运行（发布证据 selection.csv）", cost_seconds="",
                         evidence="rerank/evidence/20261223/selection.csv"))
    # 协议登记的待跑配置：2 方法 x 3 叶 x 3 轮，同预算、同折、同种子
    for method, groups in [("Main", "dense ce lexical form peers reuse"),
                           ("NoContext", "dense ce lexical form")]:
        for leaves in (5, 9, 15):
            for rounds in (160, 320, 480):
                rows.append(dict(method=method, groups=groups, num_leaves=leaves,
                                 rounds=rounds, learning_rate=0.06,
                                 seeds="20261223,20261224,20261225", fold_out_ndcg="",
                                 selection_rule="train_fit 折外宏平均 nDCG@10；同分先少叶再少轮",
                                 status="未运行", cost_seconds="",
                                 evidence="见 run_fair_search.py；需 RETECO_OUT/train.npz"))
    write("search.csv", rows)


def build_ablation():
    summary = {r["method"]: float(r["ndcg"]) for r in read("dev_summary.csv")}
    ordered = ["Source", "R3", "NoContext", "NoPeers", "NoReuse", "NoForm", "AddYear", "Main"]
    rows = []
    for m in ordered:
        rows.append(dict(method=m, dev_ndcg=summary[m], split="official dev",
                         scorer="baseline/vendor/score_runs.py (pinned)",
                         status="已运行（发布证据 dev_summary.csv）",
                         note="同配置消融；Recall@100 固定 0.7352085942" if m != "Source" else "源候选排序"))
    for m in ["阈值降权", "MMR 风格对照"]:
        rows.append(dict(method=m, dev_ndcg="", split="official dev（待 D 评分）",
                         scorer="baseline/vendor/score_runs.py (pinned)",
                         status="未运行",
                         note="新对照已实现于 rerank/controls.py 并通过端点单测；需在 P3 确定的 NoContext 折外预测上重放。已有事后 NoContextDemote=0.3556424221496517 不能替代新对照"))
    rows.append(dict(method="NoContextDemote (post-hoc, 不是新对照)", dev_ndcg=summary["NoContextDemote"],
                     split="official dev", scorer="baseline/vendor/score_runs.py (pinned)",
                     status="已运行（历史事后对照）", note="仅作背景，不进入 P4 主对照"))
    write("ablation.csv", rows)


def build_cases():
    rows = read("dev_queries.csv")
    gain = [r for r in rows if float(r["Main"]) > 0 and float(r["NoContext"]) == 0]
    loss = [r for r in rows if float(r["NoContext"]) > 0 and float(r["Main"]) == 0]
    out = []
    for r in gain + loss:
        direction = "new_top10_hit" if r in gain else "lost_top10_hit"
        pool = int(r["pool_hits"])
        out.append(dict(domain=r["domain"], qid=r["qid"], direction=direction,
                        pool_hits=pool, Source=float(r["Source"]), R3=float(r["R3"]),
                        NoContext=float(r["NoContext"]), Main=float(r["Main"]),
                        preselected_category="无法判断" if pool > 0 else "召回失败（池内无正例）",
                        category="待文本证据判定",
                        category_options="重复误降 / 相关性误升 / 候选截断 / 领域偏差 / 无法判断",
                        selection_rule="全量枚举：Main>0 且 NoContext=0 为新增命中；反之丢失命中。不抽样、不挑最有利案例"))
    write("cases.csv", out)
    print(f"  new_top10_hit={len(gain)} lost_top10_hit={len(loss)} net={len(gain)-len(loss)}")


def build_endpoints():
    import numpy as np
    from rerank.controls import endpoint_report
    rng = np.random.default_rng(20261228)
    rel = rng.random(100)
    sim = rng.random((100, 100))
    sim = (sim + sim.T) / 2
    np.fill_diagonal(sim, 0.0)
    ov = rng.random(100)
    rows = endpoint_report(rel, ov, sim)
    for r in rows:
        r["split"] = "合成数据（实现端点自检，非 dev 结果）"
        r["note"] = "MMR 权重 1 与降权幅度 0（或阈值高于最大覆盖）必须逐题还原原序"
    write("endpoints.csv", rows)


if __name__ == "__main__":
    build_folds()
    build_search()
    build_ablation()
    build_cases()
    build_endpoints()
    print("sha256(split_manifest.csv) =", hashlib.sha256((EVIDENCE / "split_manifest.csv").read_bytes()).hexdigest())
