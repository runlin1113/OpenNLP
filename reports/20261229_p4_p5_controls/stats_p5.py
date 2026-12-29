#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P5：新检验族的配对统计（与官方评分一致；旧检验族仅作复算锚点）。

预注册协议：reports/20261229_p4_p5_controls/protocol_p4_p5.md §6。

复用 D 已发布的统计过程 `reports/evaluation/bootstrap.py`（paired_test / holm_adjust），
不改写它：域内成对重抽样 10,000 次再 13 域等权宏平均的 95% 百分位区间；域内成对
符号翻转置换的双侧 p（+1 校正）；族内 Holm。随机种子 20261223、并列容差 1e-12。

输入（均由 run_controls.py 生成，仓库内已提交）：
  rerank/evidence/20261223/dev_queries.csv             旧检验族逐题 nDCG@10（Main/Source/R3/NoContext）
  reports/evaluation/paired_tests.csv                  旧检验族已发布结果（锚点）
  reports/20261229_p4_p5_controls/evidence/per_query_dev.csv   新流程 10 个系统的逐题 nDCG@10
  reports/20261229_p4_p5_controls/evidence/official_dev_scores.json  pinned 评分器逐域/宏平均

输出（reports/20261229_p4_p5_controls/）：
  paired.csv                 逐题长表（每个比较 × 519 题）
  domains.csv                逐域均值与胜平负
  leave_one_domain_out.csv   逐个去掉一个域后的宏平均差
  stats_summary.csv / .json  差值、区间、p、Holm、胜平负、去单域范围
  evidence/verification.json 锚点与一致性核对结果

用法： python reports/20261229_p4_p5_controls/stats_p5.py
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
EVID = HERE / "evidence"
DOMAINS = ("bitcoin", "cardano", "economics", "genealogy", "history", "hsm", "iota",
           "law", "monero", "politics", "quant", "travel", "workplace")
N_RESAMPLES = 10_000
SEED = 20261223
TIE = 1e-12
ANCHOR_TOL = 1e-12

# (family, label, system_a, system_b, column source) -- order is the Holm family order
OLD = [
    ("old_anchor", "Main_pub_vs_Source", "Main_pub", "Source"),
    ("old_anchor", "Main_pub_vs_R3", "Main_pub", "R3"),
    ("old_anchor", "Main_pub_vs_NoContext_pub", "Main_pub", "NoContext_pub"),
]
NEW = [
    ("new", "Main_v2_vs_NoContext_v2", "Main_v2", "NoContext_v2"),
    ("new", "MMR_v2_vs_NoContext_v2", "MMR_v2", "NoContext_v2"),
    ("new", "TD_v2_vs_NoContext_v2", "TD_v2", "NoContext_v2"),
    ("new", "Main_v2_vs_MMR_v2", "Main_v2", "MMR_v2"),
    ("new", "Main_v2_vs_TD_v2", "Main_v2", "TD_v2"),
    ("new", "MMR_v2_vs_TD_v2", "MMR_v2", "TD_v2"),
]
SENSITIVITY = [
    ("sensitivity", "MMR_pub_vs_NoContext_pub", "MMR_pub", "NoContext_pub"),
    ("sensitivity", "TD_pub_vs_NoContext_pub", "TD_pub", "NoContext_pub"),
    ("sensitivity", "Main_pub_vs_NoContext_pub_newpipe", "Main_pub", "NoContext_pub"),
    ("sensitivity", "MMR_4gram_vs_NoContext_v2", "MMR_4gram", "NoContext_v2"),
]
ALL = OLD + NEW + SENSITIVITY
OFFICIAL_NAME = {
    "Source": "Source", "Main_pub": "Main_pub", "Main_v2": "Main_v2",
    "NoContext_pub": "nocontext_pub", "NoContext_v2": "nocontext_v2",
    "TD_v2": "threshold_demote", "MMR_v2": "mmr",
    "TD_pub": "threshold_demote_pub", "MMR_pub": "mmr_pub", "MMR_4gram": "mmr_4gram",
}


def load_bootstrap():
    path = ROOT / "reports/evaluation/bootstrap.py"
    spec = importlib.util.spec_from_file_location("d_bootstrap", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_table(path):
    with Path(path).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def read_per_query(path, colmap):
    rows = read_table(path)
    if len(rows) != 519:
        raise SystemExit(f"{path}: expected 519 rows, got {len(rows)}")
    table = {}
    for r in rows:
        key = (r["domain"], r["qid"])
        if key in table:
            raise SystemExit(f"{path}: duplicate {key}")
        table[key] = {name: float(r[col]) for name, col in colmap.items()}
        table[key]["_pool_hits"] = int(r["pool_hits"])
    return table


def aligned(table, systems):
    keys = list(table)
    domains = np.array([k[0] for k in keys])
    data = {s: np.array([table[k][s] for k in keys], dtype=np.float64) for s in systems}
    return keys, domains, data


def domain_mean_table(keys, domains, data, a, b):
    rows = []
    for d in DOMAINS:
        mask = domains == d
        ma, mb = float(data[a][mask].mean()), float(data[b][mask].mean())
        diff = data[a][mask] - data[b][mask]
        wins = int((diff > TIE).sum())
        losses = int((diff < -TIE).sum())
        rows.append(dict(domain=d, n=int(mask.sum()), mean_a=ma, mean_b=mb, diff=ma - mb,
                         wins=wins, ties=int(mask.sum()) - wins - losses, losses=losses))
    return rows


def main():
    boot = load_bootstrap()

    # ---- inputs
    old_pub = read_per_query(ROOT / "rerank/evidence/20261223/dev_queries.csv",
                             {"Source": "Source", "R3": "R3", "Main_pub": "Main", "NoContext_pub": "NoContext"})
    new_tbl = read_per_query(EVID / "per_query_dev.csv", {k: k for k in OFFICIAL_NAME})
    official = json.loads((EVID / "official_dev_scores.json").read_text(encoding="utf8"))
    published_tests = {r["control"]: r for r in read_table(ROOT / "reports/evaluation/paired_tests.csv")}

    # ---- consistency anchors
    verification = {}
    if set(old_pub) != set(new_tbl):
        raise SystemExit("query key mismatch between dev_queries.csv and per_query_dev.csv")
    diffs = {}
    for old_col, new_col in (("Main_pub", "Main_pub"), ("NoContext_pub", "NoContext_pub"), ("Source", "Source")):
        worst = max(abs(old_pub[k][old_col] - new_tbl[k][new_col]) for k in old_pub)
        diffs[f"{old_col}"] = worst
        if worst > ANCHOR_TOL:
            raise SystemExit(f"per-query mismatch {old_col}: {worst}")
    verification["per_query_vs_release_evidence_max_abs_diff"] = diffs

    keys_old = list(old_pub)
    domains_old = np.array([k[0] for k in keys_old])
    data_old = {s: np.array([old_pub[k][s] for k in keys_old], dtype=np.float64)
                for s in ("Source", "R3", "Main_pub", "NoContext_pub")}
    keys_new = list(new_tbl)
    if keys_old != keys_new:
        raise SystemExit("query order differs between the two per-query tables")
    systems = list(OFFICIAL_NAME)
    data = {s: np.array([new_tbl[k][s] for k in keys_new], dtype=np.float64) for s in systems}
    # merged per-query data: old columns (incl. R3) + new columns
    merged = dict(data_old)
    merged.update(data)

    # official scorer consistency: 13-domain macro of per-query values == pinned scorer
    official_diff = {}
    for sysname, run_name in OFFICIAL_NAME.items():
        per = merged[sysname]
        macro = float(np.mean([per[domains_old == d].mean() for d in DOMAINS]))
        ref = official[run_name]["macro_ndcg_cut_10"]
        official_diff[sysname] = abs(macro - ref)
        if abs(macro - ref) > ANCHOR_TOL:
            raise SystemExit(f"macro mismatch vs pinned scorer for {sysname}: {macro} vs {ref}")
    verification["per_query_macro_vs_official_scorer_max_abs_diff"] = official_diff
    verification["zero_hit_queries_retained"] = int(sum(1 for k in keys_old if old_pub[k]["_pool_hits"] == 0))
    verification["n_queries"] = len(keys_old)
    verification["domains"] = list(DOMAINS)

    # ---- run comparisons
    def run(comparison, a, b):
        stats = boot.paired_test(merged[a] - merged[b], domains_old, n_resamples=N_RESAMPLES, seed=SEED)
        stats.update(a=a, b=b, n_queries=int(len(keys_old)))
        dom_rows = domain_mean_table(keys_old, domains_old, merged, a, b)
        stats["domains_down"] = int(sum(1 for r in dom_rows if r["diff"] < -TIE))
        return stats, dom_rows

    results = {}
    family_rows = {"new": [], "sensitivity": [], "old_anchor": []}
    paired_rows, domain_rows, lodo_rows = [], [], []
    for family, label, a, b in ALL:
        stats, dom_rows = run(label, a, b)
        results[label] = (family, stats)
        # Holm only within the pre-registered families
        if family in ("new", "old_anchor"):
            family_rows[family].append((label, stats["p"]))
        # per-query long table
        diff = merged[a] - merged[b]
        for i, k in enumerate(keys_new):
            outcome = "win" if diff[i] > TIE else ("loss" if diff[i] < -TIE else "tie")
            paired_rows.append(dict(family=family, comparison=label, domain=k[0], qid=k[1],
                                    score_a=repr(float(merged[a][i])), score_b=repr(float(merged[b][i])),
                                    diff=repr(float(diff[i])), outcome=outcome))
        # per-domain table + leave-one-domain-out
        for r in dom_rows:
            domain_rows.append(dict(family=family, comparison=label, **r))
        dom_macro_a = {d: float(merged[a][domains_old == d].mean()) for d in DOMAINS}
        dom_macro_b = {d: float(merged[b][domains_old == d].mean()) for d in DOMAINS}
        for omit in DOMAINS:
            rest = [d for d in DOMAINS if d != omit]
            ma = float(np.mean([dom_macro_a[d] for d in rest]))
            mb = float(np.mean([dom_macro_b[d] for d in rest]))
            lodo_rows.append(dict(family=family, comparison=label, omitted_domain=omit,
                                  macro_a=ma, macro_b=mb, diff=ma - mb))

    for family in ("new", "old_anchor"):
        adjusted = boot.holm_adjust(dict(family_rows[family]))
        for label, _p in family_rows[family]:
            results[label][1]["holm"] = adjusted[label]
    for label in results:
        if results[label][1].get("holm") is None:
            results[label][1]["holm"] = ""

    # ---- old-family anchor vs published paired_tests.csv
    old_anchor_diff = {}
    for label, control in (("Main_pub_vs_Source", "Source"), ("Main_pub_vs_R3", "R3"),
                           ("Main_pub_vs_NoContext_pub", "NoContext")):
        stats = results[label][1]
        ref = published_tests[control]
        worst = 0.0
        for field in ("delta", "low", "high", "p", "holm", "leave_one_min", "leave_one_max"):
            worst = max(worst, abs(float(stats[field]) - float(ref[field])))
        for field in ("domains_up", "wins", "ties", "losses"):
            if int(stats[field]) != int(ref[field]):
                raise SystemExit(f"old anchor mismatch {label}.{field}: {stats[field]} vs {ref[field]}")
        if worst > ANCHOR_TOL:
            raise SystemExit(f"old anchor mismatch {label}: {worst}")
        old_anchor_diff[label] = worst
    verification["old_anchor_vs_published_paired_tests_max_abs_diff"] = old_anchor_diff
    if abs(results["Main_pub_vs_NoContext_pub"][1]["delta"] -
           results["Main_pub_vs_NoContext_pub_newpipe"][1]["delta"]) > ANCHOR_TOL:
        raise SystemExit("sensitivity Main_pub vs NoContext_pub does not reproduce the old anchor delta")

    # ---- write outputs
    paired_cols = ["family", "comparison", "domain", "qid", "score_a", "score_b", "diff", "outcome"]
    with (HERE / "paired.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=paired_cols, lineterminator="\n")
        w.writeheader()
        w.writerows(paired_rows)
    domain_cols = ["family", "comparison", "domain", "n", "mean_a", "mean_b", "diff", "wins", "ties", "losses"]
    with (HERE / "domains.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=domain_cols, lineterminator="\n")
        w.writeheader()
        w.writerows(domain_rows)
    lodo_cols = ["family", "comparison", "omitted_domain", "macro_a", "macro_b", "diff"]
    with (HERE / "leave_one_domain_out.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=lodo_cols, lineterminator="\n")
        w.writeheader()
        w.writerows(lodo_rows)
    summary_cols = ["family", "comparison", "a", "b", "n_queries", "delta", "low", "high", "p", "holm",
                    "domains_up", "domains_down", "wins", "ties", "losses", "leave_one_min", "leave_one_max"]
    summary_rows = []
    summary_json = {"protocol": "reports/20261229_p4_p5_controls/protocol_p4_p5.md",
                    "n_resamples": N_RESAMPLES, "seed": SEED, "tie_eps": TIE,
                    "procedure": "reports/evaluation/bootstrap.py paired_test/holm_adjust (reused unchanged)",
                    "verification": verification, "comparisons": {}}
    for family, label, a, b in ALL:
        s = results[label][1]
        row = dict(family=family, comparison=label, a=a, b=b, n_queries=s["n_queries"],
                   delta=s["delta"], low=s["low"], high=s["high"], p=s["p"], holm=s["holm"],
                   domains_up=s["domains_up"], domains_down=s["domains_down"],
                   wins=s["wins"], ties=s["ties"], losses=s["losses"],
                   leave_one_min=s["leave_one_min"], leave_one_max=s["leave_one_max"])
        summary_rows.append(row)
        summary_json["comparisons"][label] = {k: row[k] for k in summary_cols if k not in ("family",)}
        summary_json["comparisons"][label]["family"] = family
    with (HERE / "stats_summary.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary_cols, lineterminator="\n")
        w.writeheader()
        w.writerows(summary_rows)
    (HERE / "stats_summary.json").write_text(json.dumps(summary_json, indent=2, ensure_ascii=False) + "\n",
                                              encoding="utf8")
    (EVID / "verification.json").write_text(json.dumps(verification, indent=2, ensure_ascii=False) + "\n",
                                            encoding="utf8")

    # ---- console summary
    print(f"queries={len(keys_old)} resamples={N_RESAMPLES} seed={SEED}")
    print(f"old-family anchor max|diff|={max(old_anchor_diff.values()):.2e}; "
          f"official-scorer consistency max|diff|={max(official_diff.values()):.2e}; "
          f"zero-hit queries kept={verification['zero_hit_queries_retained']}")
    head = f"{'family':<12} {'comparison':<40} {'delta_pp':>8} {'95% CI(pp)':>18} {'p':>9} {'Holm':>9} {'W/T/L':>12} {'up/down':>8}"
    print(head)
    print("-" * len(head))
    for row in summary_rows:
        holm = f"{float(row['holm']):9.5f}" if row["holm"] != "" else "        -"
        print(f"{row['family']:<12} {row['comparison']:<40} {100*row['delta']:>8.2f} "
              f"[{100*row['low']:>6.2f},{100*row['high']:>6.2f}] {row['p']:>9.5f} {holm} "
              f"{row['wins']:>4}/{row['ties']:>3}/{row['losses']:>3} {row['domains_up']:>3}/{row['domains_down']:<4}")
    print("written paired.csv, domains.csv, leave_one_domain_out.csv, stats_summary.csv/.json, evidence/verification.json")


if __name__ == "__main__":
    main()
