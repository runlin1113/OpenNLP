#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P4：两个强对照（MMR、阈值降权）在真实候选上的重放。

预注册协议：reports/20261229_p4_p5_controls/protocol_p4_p5.md（先于结果提交）。

流程
  1. NoContext 折外分数：train_fit 5 折 × 3 种子 OOF；train_val / dev 用 train_fit
     全量训练的 3 个种子平均。主基准 selected_v2(5/480)，敏感性 published(9/160)。
     锚点断言：search_v2.csv 的 OOF 值、fair_v2_eval.json 的 train_val/dev 值。
  2. 逐查询候选矩阵：非查询词 TF-IDF 余弦（主）与四词串重叠系数（敏感性），
     并逐查询验证其约简与已存 peers/contained 特征列一致。
  3. 网格（每个「基准 × 对照 × 相似度」44 或 20 个配置）在 train_fit OOF 上评分并选参
     （argmax；并列 ≤1e-12 取网格顺序靠前者，即端点优先）。
  4. 选中的对照在 train_val（pytrec_eval）与 dev（pinned score_runs.py + TREC run）
     上评估；指标：nDCG@10、前十正例、重复损失。
  5. 写出 evidence/（网格、选参、指标、逐题表、哈希、日志）。

依赖环境变量：RETECO_OUT 指向含 train.npz / dev.npz 的目录（如 runs/fair_20261229），
RETECO_DATA 指向 track1_tempo（或命令行第 1 个参数）。

用法：
    python reports/20261229_p4_p5_controls/run_controls.py <...>/track1_tempo
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytrec_eval

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
HERE = Path(__file__).resolve().parent
EVID = HERE / "evidence"
WORK = ROOT.parent
OUT_DIR = WORK / "runs" / "p4p5_20261229"

from rerank.control_inputs import (contained_from_parts, fourgram_parts,  # noqa: E402
                                   overlap_from_parts, peer_similarity)
from rerank.controls import mmr_rerank, threshold_demote  # noqa: E402
from rerank.features import z  # noqa: E402
from rerank.inputs import DOMAINS, TRACK, inputs  # noqa: E402
from rerank.learn import folds, manifest, matrix, pack, predict, select, train  # noqa: E402

SEEDS = (20261223, 20261224, 20261225)
NC_GROUPS = ("dense", "ce", "lexical", "form")
MAIN_GROUPS = ("dense", "ce", "lexical", "form", "peers", "reuse")
NC_CONFIGS = {
    "nocontext_v2": dict(leaves=5, rounds=480),
    "nocontext_pub": dict(leaves=9, rounds=160),
}
MAIN_CONFIGS = {
    "Main_v2": dict(leaves=5, rounds=480),
    "Main_pub": dict(leaves=9, rounds=160),
}
# Reproduced anchors (search_v2.csv OOF; fair_v2_eval.json train_val/dev; pinned dev 0.2996116854 + 0.4113007062)
ANCHOR_OOF = {"nocontext_v2": 0.28698454015555624, "nocontext_pub": 0.288567778969672}
ANCHOR_DEV = {"nocontext_v2": 0.33718664567502366, "nocontext_pub": 0.3343770625505197}
ANCHOR_TRAIN_VAL = {"nocontext_v2": 0.3251406784490381, "nocontext_pub": 0.3327513663122489}
ANCHOR_MAIN_DEV = {"Main_v2": 0.4048963331206759, "Main_pub": 0.4113007062372993}
ANCHOR_MAIN_TRAIN_VAL = {"Main_v2": 0.3690394851991223, "Main_pub": 0.3707682492570641}
ANCHOR_SOURCE_DEV = 0.2996116854069724

DISCOUNT = 1 / np.log2(np.arange(2, 12))
MMR_WEIGHTS = (1.0, 0.75, 0.5, 0.25, 0.0)
MMR_CUTOFFS = (0.0, 0.2, 0.4, 0.6)
TD_DEMOTIONS = (0.0, 0.05, 0.1, 0.25, 0.5, 1.0)
TD_THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
NEARDUP = 0.75
TOL = 1e-9
TIE = 1e-12

SELECTION_KEYS = (
    ("nocontext_v2", "threshold_demote", "contained"),
    ("nocontext_v2", "mmr", "tfidf"),
    ("nocontext_pub", "threshold_demote", "contained"),
    ("nocontext_pub", "mmr", "tfidf"),
    ("nocontext_v2", "mmr", "4gram"),
)
RUN_NAME = {
    ("nocontext_v2", "threshold_demote", "contained"): "threshold_demote",
    ("nocontext_v2", "mmr", "tfidf"): "mmr",
    ("nocontext_pub", "threshold_demote", "contained"): "threshold_demote_pub",
    ("nocontext_pub", "mmr", "tfidf"): "mmr_pub",
    ("nocontext_v2", "mmr", "4gram"): "mmr_4gram",
}
GRID_COLS = ["base", "control", "similarity", "weight", "sim_cutoff", "threshold",
             "demotion", "macro_ndcg10", "is_endpoint", "changed_queries", "selected"]


def log(*args):
    print(f"[{time.strftime('%H:%M:%S')}]", *args, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- data

def load_qrels(split):
    qrels = defaultdict(dict)
    for d in DOMAINS:
        with (TRACK / d / f"qrels_{split}.txt").open(encoding="utf8") as f:
            for line in f:
                q, _, doc, grade = line.split()
                qrels[q][doc] = int(grade)
    return dict(qrels)


def positives(qrels):
    return {q: {d for d, g in v.items() if g > 0} for q, v in qrels.items()}


def gold_array(keys, ids, pos):
    return np.array([[int(doc in pos[k[1]]) for doc in row] for k, row in zip(keys, ids)], dtype=np.int8)


def make_evaluator(qrels):
    return pytrec_eval.RelevanceEvaluator({q: dict(v) for q, v in qrels.items()}, {"ndcg_cut.10"})


def eval_scores(scores, keys, ids, ev):
    run = {str(k[1]): {str(doc): float(s) for doc, s in zip(row, sc)}
           for k, row, sc in zip(keys, ids, scores)}
    res = ev.evaluate(run)
    return np.array([res[str(k[1])]["ndcg_cut_10"] for k in keys])


def eval_order(order, keys, ids, ev):
    """Evaluate an index ranking by giving strictly decreasing scores (order-preserving)."""
    run = {}
    for k, row, idx in zip(keys, ids, order):
        n = len(idx)
        run[str(k[1])] = {str(row[j]): float(n - pos) for pos, j in enumerate(idx)}
    res = ev.evaluate(run)
    return np.array([res[str(k[1])]["ndcg_cut_10"] for k in keys])


def macro_of(per, keys):
    return float(np.mean([per[keys[:, 0] == d].mean() for d in DOMAINS]))


def base_order(scores):
    return np.argsort(-np.asarray(scores, dtype=float), axis=1, kind="stable")


def oof_macro(order, y, keys, totals):
    ideal = np.cumsum(DISCOUNT)[np.minimum(totals, 10) - 1]
    values = (np.take_along_axis(y, order[:, :10], axis=1) @ DISCOUNT) / ideal
    return float(np.mean([values[keys[:, 0] == d].mean() for d in DOMAINS]))


# -------------------------------------------------------------- candidate matrices

def split_runs_root(split):
    return WORK / ("pool" if split == "dev" else "pool_train") / "track1_tempo"


def build_matrices(split, keys, ids, cols):
    """Per-query sim_tfidf / sim_4gram, verified against stored peers/contained columns."""
    os.environ["RETECO_RUNS"] = str(split_runs_root(split))
    n = len(keys)
    sim_tfidf = np.zeros((n, 100, 100), dtype=np.float32)
    sim_4gram = np.zeros((n, 100, 100), dtype=np.float32)
    max_peer_diff = 0.0
    max_contained_diff = 0.0
    idx = 0
    for domain in DOMAINS:
        for q, query, docs, content, _scores in inputs(split, domain):
            if (domain, q) != (str(keys[idx, 0]), str(keys[idx, 1])) or list(docs) != [str(d) for d in ids[idx]]:
                raise SystemExit(f"input order mismatch at {idx}: {(domain, q)}")
            sim = peer_similarity(query, content)
            anchor = z(cols["base"][idx] + 0.8 * cols["bm"][idx]) + 0.3 * cols["neural"][idx]
            peers = sim * (sim < 0.75)
            weights = np.exp(anchor - anchor.max())
            checks = {
                "nearest": sim.max(1),
                "close3": np.sort(sim, axis=1)[:, -3:].mean(1),
                "density": sim.mean(1),
                "support": (peers @ weights) / np.maximum(weights.sum() - weights, 1e-10),
                "best_peer": (peers * weights).max(1),
            }
            for name, value in checks.items():
                max_peer_diff = max(max_peer_diff, float(np.abs(value - cols[name][idx]).max()))
            shared, counts = fourgram_parts(content)
            ov = contained_from_parts(shared, counts)
            max_contained_diff = max(max_contained_diff, float(np.abs(ov - cols["contained"][idx]).max()))
            sim_tfidf[idx] = sim.astype(np.float32)
            sim_4gram[idx] = overlap_from_parts(shared, counts).astype(np.float32)
            idx += 1
    if idx != n:
        raise SystemExit(f"iteration count {idx} != {n}")
    if max_peer_diff > TOL or max_contained_diff > TOL:
        raise SystemExit(f"matrix verification failed: peers {max_peer_diff:.3e}, contained {max_contained_diff:.3e}")
    log(f"matrices[{split}]: {n} queries, max|Δpeers|={max_peer_diff:.2e}, max|Δcontained|={max_contained_diff:.2e}")
    return sim_tfidf, sim_4gram


# ---------------------------------------------------------------------- controls

def iter_configs(control):
    if control == "threshold_demote":
        for demotion in TD_DEMOTIONS:
            for threshold in TD_THRESHOLDS:
                yield dict(weight="", sim_cutoff="", threshold=threshold, demotion=demotion)
    else:
        for weight in MMR_WEIGHTS:
            for cutoff in MMR_CUTOFFS:
                yield dict(weight=weight, sim_cutoff=cutoff, threshold="", demotion="")


def is_endpoint(control, cfg):
    return (cfg["demotion"] == 0.0) if control == "threshold_demote" else (cfg["weight"] == 1.0)


def control_order(cfg, control, rel_i, ov_i, sim_i):
    if control == "threshold_demote":
        return threshold_demote(rel_i, ov_i, cfg["threshold"], cfg["demotion"])[0]
    return mmr_rerank(rel_i, sim_i, cfg["weight"], cfg["sim_cutoff"])


def apply_control(control, cfg, rel, ov, sim):
    order = np.empty((len(rel), 100), dtype=int)
    for i in range(len(rel)):
        order[i] = control_order(cfg, control, rel[i], ov[i], sim[i])
    return order


def grid_oof(base, control, similarity, rel, ov, sim, y, keys, totals):
    bo = base_order(rel)
    rows = []
    for cfg in iter_configs(control):
        order = apply_control(control, cfg, rel, ov, sim)
        ep = is_endpoint(control, cfg)
        if ep and not np.array_equal(order, bo):
            raise SystemExit(f"endpoint does not restore base order: {base}/{control}/{cfg}")
        rows.append(dict(base=base, control=control, similarity=similarity, **cfg,
                         macro_ndcg10=oof_macro(order, y, keys, totals), is_endpoint=ep,
                         changed_queries=int(np.any(order != bo, axis=1).sum()), selected=False))
    return rows


def grid_dev(base, control, similarity, rel, ov, sim, keys, ids, ev):
    bo = base_order(rel)
    rows = []
    for cfg in iter_configs(control):
        order = apply_control(control, cfg, rel, ov, sim)
        ep = is_endpoint(control, cfg)
        if ep and not np.array_equal(order, bo):
            raise SystemExit(f"endpoint does not restore base order: {base}/{control}/{cfg}")
        rows.append(dict(base=base, control=control, similarity=similarity, **cfg,
                         macro_ndcg10=macro_of(eval_order(order, keys, ids, ev), keys), is_endpoint=ep,
                         changed_queries=int(np.any(order != bo, axis=1).sum()), selected=False))
    return rows


def pick(rows):
    best = rows[0]
    for r in rows[1:]:
        if r["macro_ndcg10"] > best["macro_ndcg10"] + TIE:
            best = r
    return best


# ------------------------------------------------------------------ dev run / score

def write_run(order, keys, ids, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="\n") as f:
        for i in range(len(keys)):
            qid, row = str(keys[i, 1]), ids[i]
            for rank, j in enumerate(order[i], 1):
                f.write(f"{qid} Q0 {row[j]} {rank} {101 - rank} p4p5\n")


def stage_existing(name, src_root):
    """Copy an existing dev run dir (<domain>/run_1a_dev.trec) under runs/<name>/track1_tempo."""
    dst = OUT_DIR / "runs" / name / "track1_tempo"
    if dst.exists():
        shutil.rmtree(dst)
    for d in DOMAINS:
        (dst / d).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_root / d / "run_1a_dev.trec", dst / d / "run_1a_dev.trec")


def official_score(name, release_root):
    """release_root is the RETECO release directory that contains track1_tempo/."""
    root = OUT_DIR / "runs" / name
    res = subprocess.run(
        [sys.executable, str(ROOT / "baseline/vendor/score_runs.py"), "--data", str(release_root),
         "--runs", str(root), "--subtrack", "1a", "--split", "dev"],
        capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def load_run_order_lists(run_root, keys):
    cache = {}
    for d in DOMAINS:
        tmp = {}
        with (run_root / d / "run_1a_dev.trec").open(encoding="utf8") as f:
            for line in f:
                q, _, doc, rank, _, _ = line.split()
                tmp.setdefault(q, []).append((int(rank), doc))
        for q, rows in tmp.items():
            rows.sort()
            cache[(d, q)] = [doc for _, doc in rows]
    return [cache[(str(k[0]), str(k[1]))] for k in keys]


def order_lists_to_idx(order_lists, ids):
    out = np.empty((len(order_lists), 100), dtype=int)
    for i, docs in enumerate(order_lists):
        mp = {str(d): j for j, d in enumerate(ids[i])}
        if len(docs) != 100 or set(docs) != set(mp):
            raise SystemExit(f"run does not cover the 100 candidates of query {i}")
        out[i] = [mp[str(doc)] for doc in docs]
    return out


# ----------------------------------------------------------------------- metrics

def metric_block(order_idx, base_idx, y, sim, overlap, td_threshold=None):
    n = len(y)
    top, btop = order_idx[:, :10], base_idx[:, :10]
    hit_queries = pos_total = neardup = changed = lost = gained = demoted = 0
    tri = np.triu_indices(10, k=1)
    for i in range(n):
        t = top[i]
        yt = y[i, t]
        if yt.any():
            hit_queries += 1
        pos_total += int(yt.sum())
        s = sim[i][np.ix_(t, t)]
        neardup += int((s[tri] >= NEARDUP).sum())
        bset, cset = set(btop[i].tolist()), set(t.tolist())
        if bset != cset:
            changed += 1
        lost += int(y[i, sorted(bset - cset)].sum()) if bset - cset else 0
        gained += int(y[i, sorted(cset - bset)].sum()) if cset - bset else 0
        if td_threshold is not None:
            demoted += int((overlap[i, btop[i]] > td_threshold).sum())
    return dict(hit10_queries=hit_queries, pos_top10_total=pos_total,
                neardup_pairs_top10_total=neardup, changed_top10_queries=changed,
                lost_relevant_top10_total=lost, gained_relevant_top10_total=gained,
                demoted_in_top10_total="" if td_threshold is None else demoted)


def write_csv(path, rows, cols):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})


# -------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_root", type=Path, nargs="?", default=TRACK)
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    # score_runs.py expects the release root that contains track1_tempo/
    release_root = data_root.parent if data_root.name == "track1_tempo" else data_root
    EVID.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_begin = time.perf_counter()

    # ---- 1. data & features
    qrels_train, qrels_dev = load_qrels("train"), load_qrels("dev")
    pos_train, pos_dev = positives(qrels_train), positives(qrels_dev)
    ev_train, ev_dev = make_evaluator(qrels_train), make_evaluator(qrels_dev)
    keys_tr, ids_tr, cols_tr = pack("train")
    keys_dv, ids_dv, cols_dv = pack("dev")
    split = manifest()
    if set(map(tuple, keys_tr)) != set(split):
        raise SystemExit("train keys do not match split manifest")
    fit_mask = np.array([split[tuple(k)] == "train_fit" for k in keys_tr])
    val_mask = ~fit_mask
    if int(fit_mask.sum()) != 863 or int(val_mask.sum()) != 348:
        raise SystemExit("unexpected split sizes")
    keys_fit, ids_fit = keys_tr[fit_mask], ids_tr[fit_mask]
    keys_val, ids_val = keys_tr[val_mask], ids_tr[val_mask]
    y_all = gold_array(keys_tr, ids_tr, pos_train)
    y_fit = y_all[fit_mask]
    y_dv = gold_array(keys_dv, ids_dv, pos_dev)
    totals_fit = np.array([len(pos_train[k[1]]) for k in keys_fit])
    totals_val = np.array([len(pos_train[k[1]]) for k in keys_val])

    # ---- 2. NoContext scores (OOF on train_fit; full train_fit for train_val / dev)
    names_nc = select(NC_GROUPS)
    x_fit = matrix({k: v[fit_mask] for k, v in cols_tr.items()}, names_nc)
    x_val = matrix({k: v[val_mask] for k, v in cols_tr.items()}, names_nc)
    x_dev = matrix(cols_dv, names_nc)
    fold = folds(keys_fit)
    oof, val_scores, dev_scores = {}, {}, {}
    for base, cfg in NC_CONFIGS.items():
        t0 = time.perf_counter()
        o = np.zeros((len(keys_fit), 100))
        v = np.zeros((len(keys_val), 100))
        d = np.zeros((len(keys_dv), 100))
        for i in range(5):
            for seed in SEEDS:
                m = train(x_fit[fold != i], y_fit[fold != i], names_nc, "lambdarank",
                          cfg["rounds"], seed, num_leaves=cfg["leaves"])
                o[fold == i] += predict(m, x_fit[fold == i]) / len(SEEDS)
        for seed in SEEDS:
            m = train(x_fit, y_fit, names_nc, "lambdarank", cfg["rounds"], seed, num_leaves=cfg["leaves"])
            v += predict(m, x_val) / len(SEEDS)
            d += predict(m, x_dev) / len(SEEDS)
        oof[base], val_scores[base], dev_scores[base] = o, v, d
        oof_m = oof_macro(base_order(o), y_fit, keys_fit, totals_fit)
        val_m = macro_of(eval_scores(v, keys_val, ids_val, ev_train), keys_val)
        dev_m = macro_of(eval_scores(d, keys_dv, ids_dv, ev_dev), keys_dv)
        log(f"{base}: OOF={oof_m:.12f} train_val={val_m:.12f} dev={dev_m:.12f} ({time.perf_counter()-t0:.1f}s)")
        if abs(oof_m - ANCHOR_OOF[base]) > TOL:
            raise SystemExit(f"OOF anchor mismatch {base}: {oof_m} vs {ANCHOR_OOF[base]}")
        if abs(val_m - ANCHOR_TRAIN_VAL[base]) > TOL:
            raise SystemExit(f"train_val anchor mismatch {base}: {val_m} vs {ANCHOR_TRAIN_VAL[base]}")
        if abs(dev_m - ANCHOR_DEV[base]) > TOL:
            raise SystemExit(f"dev anchor mismatch {base}: {dev_m} vs {ANCHOR_DEV[base]}")
        oof[base + "_macro"] = oof_m
        val_scores[base + "_macro"] = val_m
        dev_scores[base + "_macro"] = dev_m
    np.savez_compressed(OUT_DIR / "nocontext_scores.npz",
                        keys_fit=keys_fit, oof_v2=oof["nocontext_v2"], oof_pub=oof["nocontext_pub"],
                        keys_val=keys_val, val_v2=val_scores["nocontext_v2"], val_pub=val_scores["nocontext_pub"],
                        keys_dev=keys_dv, dev_v2=dev_scores["nocontext_v2"], dev_pub=dev_scores["nocontext_pub"])

    # Main reference scores on train_val (dev already anchored through fair_v2_eval)
    names_main = select(MAIN_GROUPS)
    xm_fit = matrix({k: v[fit_mask] for k, v in cols_tr.items()}, names_main)
    xm_val = matrix({k: v[val_mask] for k, v in cols_tr.items()}, names_main)
    main_val = {}
    for name, cfg in MAIN_CONFIGS.items():
        v = np.zeros((len(keys_val), 100))
        for seed in SEEDS:
            m = train(xm_fit, y_fit, names_main, "lambdarank", cfg["rounds"], seed, num_leaves=cfg["leaves"])
            v += predict(m, xm_val) / len(SEEDS)
        val_m = macro_of(eval_scores(v, keys_val, ids_val, ev_train), keys_val)
        log(f"{name}: train_val={val_m:.12f}")
        if abs(val_m - ANCHOR_MAIN_TRAIN_VAL[name]) > TOL:
            raise SystemExit(f"Main train_val anchor mismatch {name}: {val_m} vs {ANCHOR_MAIN_TRAIN_VAL[name]}")
        main_val[name] = v

    # ---- 3. candidate matrices
    sim_tfidf_tr, sim_4gram_tr = build_matrices("train", keys_tr, ids_tr, cols_tr)
    sim_tfidf_dv, sim_4gram_dv = build_matrices("dev", keys_dv, ids_dv, cols_dv)
    for fn, arr in (("sim_tfidf_train", sim_tfidf_tr), ("sim_4gram_train", sim_4gram_tr),
                    ("sim_tfidf_dev", sim_tfidf_dv), ("sim_4gram_dev", sim_4gram_dv)):
        np.save(OUT_DIR / f"{fn}.npy", arr)

    ov_tr = cols_tr["contained"].astype(np.float32)
    ov_dv = cols_dv["contained"].astype(np.float32)
    sim_map_tr = {"tfidf": sim_tfidf_tr, "4gram": sim_4gram_tr}
    sim_map_dv = {"tfidf": sim_tfidf_dv, "4gram": sim_4gram_dv}
    base_keys = {"nocontext_v2": "v2", "nocontext_pub": "pub"}

    # ---- 4. grids on train_fit OOF and dev
    grid_tr, grid_dv = [], []
    for base in ("nocontext_v2", "nocontext_pub"):
        for control, similarity in (("threshold_demote", "contained"), ("mmr", "tfidf")):
            t0 = time.perf_counter()
            # threshold_demote does not use a similarity matrix; it only needs `contained`
            sim_tr = sim_map_tr.get(similarity, sim_tfidf_tr)
            sim_dv = sim_map_dv.get(similarity, sim_tfidf_dv)
            r = grid_oof(base, control, similarity, oof[base],
                         ov_tr[fit_mask], sim_tr[fit_mask], y_fit, keys_fit, totals_fit)
            grid_tr.extend(r)
            rd = grid_dev(base, control, similarity, dev_scores[base], ov_dv,
                          sim_dv, keys_dv, ids_dv, ev_dev)
            grid_dv.extend(rd)
            log(f"grid {base}/{control}/{similarity}: {len(r)} configs ({time.perf_counter()-t0:.1f}s)")
    # sensitivity: MMR with four-token similarity on the primary baseline (OOF selection + dev curve)
    t0 = time.perf_counter()
    r = grid_oof("nocontext_v2", "mmr", "4gram", oof["nocontext_v2"], ov_tr[fit_mask],
                 sim_4gram_tr[fit_mask], y_fit, keys_fit, totals_fit)
    grid_tr.extend(r)
    grid_dv.extend(grid_dev("nocontext_v2", "mmr", "4gram", dev_scores["nocontext_v2"], ov_dv,
                            sim_4gram_dv, keys_dv, ids_dv, ev_dev))
    log(f"grid nocontext_v2/mmr/4gram: {len(r)} configs ({time.perf_counter()-t0:.1f}s)")

    # ---- 5. selection (OOF argmax, ties keep endpoint-first order)
    selection = {}
    for base, control, similarity in SELECTION_KEYS:
        sub_tr = [r for r in grid_tr if (r["base"], r["control"], r["similarity"]) == (base, control, similarity)]
        best = pick(sub_tr)
        for r in grid_tr + grid_dv:
            if (r["base"], r["control"], r["similarity"]) == (base, control, similarity) and \
                    all(r[k] == best[k] for k in ("weight", "sim_cutoff", "threshold", "demotion")):
                r["selected"] = True
        best_dv = next(r for r in grid_dv
                       if (r["base"], r["control"], r["similarity"]) == (base, control, similarity)
                       and all(r[k] == best[k] for k in ("weight", "sim_cutoff", "threshold", "demotion")))
        selection[(base, control, similarity)] = dict(
            params={k: best[k] for k in ("weight", "sim_cutoff", "threshold", "demotion")},
            oof_macro=best["macro_ndcg10"], oof_base=oof[base + "_macro"],
            oof_delta=best["macro_ndcg10"] - oof[base + "_macro"],
            is_endpoint=best["is_endpoint"], changed_queries_oof=best["changed_queries"],
            dev_macro=best_dv["macro_ndcg10"], dev_delta=best_dv["macro_ndcg10"] - dev_scores[base + "_macro"],
            changed_queries_dev=best_dv["changed_queries"])
        log(f"selected {base}/{control}/{similarity}: {selection[(base, control, similarity)]}")
    write_csv(EVID / "controls_grid_train_fit.csv", grid_tr, GRID_COLS)
    write_csv(EVID / "controls_grid_dev.csv", grid_dv, GRID_COLS)

    # ---- 6. apply selected controls: train_val and dev
    orders_val, orders_dv = {}, {}
    for key in SELECTION_KEYS:
        base, control, similarity = key
        sel = selection[key]
        cfg = sel["params"]
        orders_val[key] = apply_control(control, cfg, val_scores[base], ov_tr[val_mask],
                                        sim_map_tr.get(similarity, sim_tfidf_tr)[val_mask])
        orders_dv[key] = apply_control(control, cfg, dev_scores[base], ov_dv,
                                       sim_map_dv.get(similarity, sim_tfidf_dv))
    for base in ("nocontext_v2", "nocontext_pub"):
        orders_val[(base, "base", "")] = base_order(val_scores[base])
        orders_dv[(base, "base", "")] = base_order(dev_scores[base])

    # train_val per-query & macro
    tv_per = {}
    for key, order in orders_val.items():
        tv_per[key] = eval_order(order, keys_val, ids_val, ev_train)
    for name, scores in main_val.items():
        tv_per[(name, "main", "")] = eval_order(base_order(scores), keys_val, ids_val, ev_train)

    # dev runs & official scoring
    existing_runs = {
        "Source": WORK / "pool" / "track1_tempo",
        "Main_pub": WORK / "runs/fair_20261229/runs_v2/Main_published_9_160",
        "Main_v2": WORK / "runs/fair_20261229/runs_v2/Main_selected_v2_5_480",
    }
    for name, src_root in existing_runs.items():
        stage_existing(name, src_root)
    for base in ("nocontext_v2", "nocontext_pub"):
        for d in DOMAINS:
            sel_idx = np.where(keys_dv[:, 0] == d)[0]
            write_run(orders_dv[(base, "base", "")][sel_idx], keys_dv[sel_idx], ids_dv[sel_idx],
                      OUT_DIR / "runs" / base / "track1_tempo" / d / "run_1a_dev.trec")
    for key in SELECTION_KEYS:
        name = RUN_NAME[key]
        for d in DOMAINS:
            sel_idx = np.where(keys_dv[:, 0] == d)[0]
            write_run(orders_dv[key][sel_idx], keys_dv[sel_idx], ids_dv[sel_idx],
                      OUT_DIR / "runs" / name / "track1_tempo" / d / "run_1a_dev.trec")

    official = {}
    for name in ["Source", "Main_pub", "Main_v2", "nocontext_v2", "nocontext_pub"] + \
                [RUN_NAME[k] for k in SELECTION_KEYS]:
        official[name] = official_score(name, release_root)
        macros = official[name]["macro_ndcg_cut_10"]
        log(f"official {name}: {macros:.12f}")
    for name, anchor in (("Source", ANCHOR_SOURCE_DEV), ("Main_pub", ANCHOR_MAIN_DEV["Main_pub"]),
                         ("Main_v2", ANCHOR_MAIN_DEV["Main_v2"]),
                         ("nocontext_v2", ANCHOR_DEV["nocontext_v2"]), ("nocontext_pub", ANCHOR_DEV["nocontext_pub"])):
        if abs(official[name]["macro_ndcg_cut_10"] - anchor) > TOL:
            raise SystemExit(f"official dev anchor mismatch {name}: {official[name]['macro_ndcg_cut_10']} vs {anchor}")
    (EVID / "official_dev_scores.json").write_text(json.dumps(official, indent=2) + "\n", encoding="utf8")

    # dev per-query table
    dv_per, dv_order_idx = {}, {}
    for name in official:
        order_lists = load_run_order_lists(OUT_DIR / "runs" / name / "track1_tempo", keys_dv)
        idx = order_lists_to_idx(order_lists, ids_dv)
        dv_order_idx[name] = idx
        per = eval_order(idx, keys_dv, ids_dv, ev_dev)
        dv_per[name] = per
        m = macro_of(per, keys_dv)
        if abs(m - official[name]["macro_ndcg_cut_10"]) > TIE:
            raise SystemExit(f"per-query macro != official for {name}: {m} vs {official[name]['macro_ndcg_cut_10']}")
    # anchors for the controls' base orders
    if not np.array_equal(dv_order_idx["nocontext_v2"], orders_dv[("nocontext_v2", "base", "")]):
        raise SystemExit("written nocontext_v2 run differs from computed base order")
    if not np.array_equal(dv_order_idx["nocontext_pub"], orders_dv[("nocontext_pub", "base", "")]):
        raise SystemExit("written nocontext_pub run differs from computed base order")
    for name, key in (("threshold_demote", ("nocontext_v2", "threshold_demote", "contained")),
                      ("mmr", ("nocontext_v2", "mmr", "tfidf")),
                      ("threshold_demote_pub", ("nocontext_pub", "threshold_demote", "contained")),
                      ("mmr_pub", ("nocontext_pub", "mmr", "tfidf")),
                      ("mmr_4gram", ("nocontext_v2", "mmr", "4gram"))):
        if not np.array_equal(dv_order_idx[name], orders_dv[key]):
            raise SystemExit(f"written {name} run differs from computed order")

    perq_rows = []
    sys_cols = ["Source", "NoContext_pub", "NoContext_v2", "Main_pub", "Main_v2",
                "TD_v2", "MMR_v2", "TD_pub", "MMR_pub", "MMR_4gram"]
    map_col = {"Source": "Source", "NoContext_pub": "nocontext_pub", "NoContext_v2": "nocontext_v2",
               "Main_pub": "Main_pub", "Main_v2": "Main_v2", "TD_v2": "threshold_demote",
               "MMR_v2": "mmr", "TD_pub": "threshold_demote_pub", "MMR_pub": "mmr_pub",
               "MMR_4gram": "mmr_4gram"}
    for i, k in enumerate(keys_dv):
        row = dict(domain=str(k[0]), qid=str(k[1]), pool_hits=int(y_dv[i].sum()))
        for col in sys_cols:
            row[col] = repr(float(dv_per[map_col[col]][i]))
        perq_rows.append(row)
    write_csv(EVID / "per_query_dev.csv", perq_rows, ["domain", "qid", "pool_hits"] + sys_cols)

    # ---- 7. metric tables (dev and train_val)
    dv_orders = {
        "Source": (dv_order_idx["Source"], "NoContext_pub", None),
        "NoContext_pub": (dv_order_idx["nocontext_pub"], "NoContext_pub", None),
        "NoContext_v2": (dv_order_idx["nocontext_v2"], "NoContext_v2", None),
        "Main_pub": (dv_order_idx["Main_pub"], "NoContext_pub", None),
        "Main_v2": (dv_order_idx["Main_v2"], "NoContext_v2", None),
        "TD_v2": (dv_order_idx["threshold_demote"], "NoContext_v2",
                  selection[("nocontext_v2", "threshold_demote", "contained")]["params"]["threshold"]),
        "MMR_v2": (dv_order_idx["mmr"], "NoContext_v2", None),
        "TD_pub": (dv_order_idx["threshold_demote_pub"], "NoContext_pub",
                   selection[("nocontext_pub", "threshold_demote", "contained")]["params"]["threshold"]),
        "MMR_pub": (dv_order_idx["mmr_pub"], "NoContext_pub", None),
        "MMR_4gram": (dv_order_idx["mmr_4gram"], "NoContext_v2", None),
    }
    rows_dv = []
    for name, (oidx, base, td_thr) in dv_orders.items():
        # base order index: NoContext_pub / NoContext_v2
        bidx = dv_order_idx["nocontext_pub" if base == "NoContext_pub" else "nocontext_v2"]
        blk = metric_block(oidx, bidx, y_dv, sim_tfidf_dv, ov_dv, td_thr)
        rows_dv.append(dict(system=name, base=base,
                            ndcg10=macro_of(dv_per[map_col[name]], keys_dv), **blk))
    METRIC_COLS = ["system", "base", "ndcg10", "hit10_queries", "pos_top10_total",
                   "neardup_pairs_top10_total", "changed_top10_queries",
                   "lost_relevant_top10_total", "gained_relevant_top10_total", "demoted_in_top10_total"]
    write_csv(EVID / "metrics_dev.csv", rows_dv, METRIC_COLS)

    tv_orders = {}
    tv_macro = {}
    for base in ("nocontext_v2", "nocontext_pub"):
        tv_orders[base] = (orders_val[(base, "base", "")], base, None)
        tv_macro[base] = macro_of(tv_per[(base, "base", "")], keys_val)
    tv_label = {
        ("nocontext_v2", "threshold_demote", "contained"): "TD_v2",
        ("nocontext_v2", "mmr", "tfidf"): "MMR_v2",
        ("nocontext_pub", "threshold_demote", "contained"): "TD_pub",
        ("nocontext_pub", "mmr", "tfidf"): "MMR_pub",
        ("nocontext_v2", "mmr", "4gram"): "MMR_4gram",
    }
    for key in SELECTION_KEYS:
        base, control, _similarity = key
        label = tv_label[key]
        td_thr = selection[key]["params"]["threshold"] if control == "threshold_demote" else None
        tv_orders[label] = (orders_val[key], base, td_thr)
        tv_macro[label] = macro_of(tv_per[key], keys_val)
    for name in ("Main_pub", "Main_v2"):
        tv_orders[name] = (base_order(main_val[name]), name, None)
        tv_macro[name] = macro_of(tv_per[(name, "main", "")], keys_val)
    rows_tv = []
    for label, (oidx, base, td_thr) in tv_orders.items():
        bkey = "nocontext_pub" if base in ("nocontext_pub", "Main_pub") else "nocontext_v2"
        blk = metric_block(oidx, tv_orders[bkey][0], y_all[val_mask], sim_tfidf_tr[val_mask],
                           ov_tr[val_mask], td_thr)
        rows_tv.append(dict(system=label, base=bkey, ndcg10=tv_macro[label], **blk))
    write_csv(EVID / "metrics_train_val.csv", rows_tv, METRIC_COLS)

    # ---- 8. selection json + hashes
    # train_val in this table is evaluated on the ranking (order-encoded run, stable tie
    # handling), the same way as the selected controls and the historical published
    # table; the raw-score pytrec_eval value (docid-desc tie-break) is kept alongside.
    base_tv = {b: macro_of(tv_per[(b, "base", "")], keys_val) for b in ("nocontext_v2", "nocontext_pub")}
    sel_json = {
        "protocol": "reports/20261229_p4_p5_controls/protocol_p4_p5.md",
        "selection_metric": "train_fit OOF macro nDCG@10 (IDCG over all qrels_train positives)",
        "bases": {
            "nocontext_v2": dict(leaves=5, rounds=480, seeds=list(SEEDS), groups=" ".join(NC_GROUPS),
                                 oof_macro=oof["nocontext_v2_macro"], train_val_macro=base_tv["nocontext_v2"],
                                 train_val_macro_raw_scores=val_scores["nocontext_v2_macro"],
                                 dev_macro=dev_scores["nocontext_v2_macro"]),
            "nocontext_pub": dict(leaves=9, rounds=160, seeds=list(SEEDS), groups=" ".join(NC_GROUPS),
                                  oof_macro=oof["nocontext_pub_macro"], train_val_macro=base_tv["nocontext_pub"],
                                  train_val_macro_raw_scores=val_scores["nocontext_pub_macro"],
                                  dev_macro=dev_scores["nocontext_pub_macro"]),
        },
        "selected": {
            f"{base}|{control}|{similarity}": dict(
                run=RUN_NAME[(base, control, similarity)],
                similarity={"contained": "contained (four-token directional coverage)",
                            "tfidf": "non-query TF-IDF cosine",
                            "4gram": "four-token overlap coefficient"}[similarity],
                **selection[(base, control, similarity)],
                train_val_macro=tv_macro[tv_label[(base, control, similarity)]],
            )
            for base, control, similarity in SELECTION_KEYS
        },
        "grid_sizes": dict(threshold_demote=len(TD_DEMOTIONS) * len(TD_THRESHOLDS),
                           mmr=len(MMR_WEIGHTS) * len(MMR_CUTOFFS),
                           selection_keys=len(SELECTION_KEYS)),
        "seconds": round(time.perf_counter() - t_begin, 1),
    }
    (EVID / "controls_selected.json").write_text(json.dumps(sel_json, indent=2, ensure_ascii=False) + "\n",
                                                  encoding="utf8")

    hash_lines = []
    for p in sorted(OUT_DIR.glob("*.npy")) + [OUT_DIR / "nocontext_scores.npz"]:
        hash_lines.append(f"{sha256_file(p)}  {p.name}")
    for run_root in sorted((OUT_DIR / "runs").iterdir()):
        if not run_root.is_dir():
            continue
        for p in sorted(run_root.rglob("*.trec")):
            hash_lines.append(f"{sha256_file(p)}  runs/{run_root.name}/{p.parent.name}/{p.name}")
    (EVID / "hashes.txt").write_text("\n".join(hash_lines) + "\n", encoding="utf8")
    log(f"done in {time.perf_counter() - t_begin:.1f}s; evidence -> {EVID}")


if __name__ == "__main__":
    main()
