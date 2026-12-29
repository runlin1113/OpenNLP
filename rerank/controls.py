#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""成员 C｜两个「简单去重」强对照（member_C_reranking.md 阶段三）。

这两个对照用于排除「Main 的收益只是简单去重」这一替代解释。它们只使用
NoContext 的相关性分数和候选之间的文本相似度/四词串覆盖，不使用 qrels、
答案、guidance、文档 ID 字符模式，也不改变候选集合（保持 Recall@100）。

1. ``threshold_demote`` 阈值降权：对高四词串覆盖文档整体降权。
2. ``mmr_rerank`` MMR 风格逐步选文：relevance 用 NoContext 分数，
   redundancy 用候选间相似度，按查询逐步选择。

并列规则：所有 ``argmax``/``argsort`` 均使用稳定顺序，同分时保留候选在
输入数组中的原始次序（即源 rank 顺序）。MMR 权重为 1 时必须逐题还原
NoContext 原序；阈值降权的 demotion=0 或阈值高于最大覆盖时同样还原原序。
"""
from __future__ import annotations

import numpy as np


def minmax(v):
    """按查询把相关性归一化到 [0,1]；常量输入返回全零。"""
    v = np.asarray(v, dtype=float)
    lo, hi = float(v.min()), float(v.max())
    return np.zeros_like(v) if hi <= lo else (v - lo) / (hi - lo)


def mmr_rerank(relevance, similarity, weight=0.5, sim_cutoff=0.0):
    """MMR 风格逐步选文，返回重排后的索引数组（长度与 relevance 相同）。

    relevance : (n,) NoContext 折外分数（未归一化也可）
    similarity: (n,n) 候选间相似度，对角线不参与
    weight    : 相关性权重 in [0,1]；1 = 纯相关性端点，0 = 纯去冗余
    sim_cutoff: 相似度低于此值视为 0
    """
    if not 0.0 <= weight <= 1.0:
        raise ValueError('weight must be in [0,1]')
    rel = minmax(np.asarray(relevance, dtype=float))
    sim = np.asarray(similarity, dtype=float)
    n = len(rel)
    if sim.shape != (n, n):
        raise ValueError('similarity must be (n,n)')
    if not np.isfinite(rel).all() or not np.isfinite(sim).all():
        raise ValueError('non-finite input')
    sim = np.where(sim >= sim_cutoff, sim, 0.0)
    np.fill_diagonal(sim, 0.0)
    if weight == 1.0:
        # 端点：逐题还原 NoContext 原序，稳定并列规则
        return np.argsort(-rel, kind='stable')
    selected, remaining = [], list(range(n))
    max_sim = np.zeros(n)
    while remaining:
        cand = np.asarray(remaining)
        values = weight * rel[cand] - (1.0 - weight) * max_sim[cand]
        # stable argmax：同分取原序靠前者
        pick = int(cand[np.argmax(values)])
        selected.append(pick)
        remaining.remove(pick)
        max_sim[remaining] = np.maximum(max_sim[remaining], sim[pick, remaining])
    return np.asarray(selected, dtype=int)


def threshold_demote(relevance, overlap, threshold=0.5, demotion=100.0):
    """对高四词串覆盖文档降权，返回 (重排索引, 降权后的分数)。

    overlap  : (n,) 四词串方向性覆盖（与 ``cols['contained']`` 同义）
    threshold: 严格大于该值才降权
    demotion : 降权幅度（作用于归一化后的相关性）
    """
    rel = minmax(np.asarray(relevance, dtype=float))
    ov = np.asarray(overlap, dtype=float)
    if rel.shape != ov.shape:
        raise ValueError('shape mismatch')
    if demotion < 0:
        raise ValueError('demotion must be >= 0')
    score = rel - demotion * (ov > threshold).astype(float)
    return np.argsort(-score, kind='stable'), score


def endpoint_report(relevance, overlap, similarity, thresholds=(0.3, 0.5, 0.7),
                    demotions=(0.0, 0.1, 0.5, 1.0), weights=(0.0, 0.5, 1.0)):
    """生成端点行为表（每行是可复核的配置与是否还原原序）。"""
    base = np.argsort(-minmax(np.asarray(relevance, float)), kind='stable')
    rows = []
    for t in thresholds:
        for d in demotions:
            order, _ = threshold_demote(relevance, overlap, t, d)
            rows.append(dict(control='threshold_demote', threshold=t, demotion=d,
                             weight='', restores_source_order=bool(np.array_equal(order, base)),
                             changed_positions=int(np.sum(order != base))))
    for w in weights:
        order = mmr_rerank(relevance, similarity, w)
        rows.append(dict(control='mmr', threshold='', demotion='', weight=w,
                         restores_source_order=bool(np.array_equal(order, base)),
                         changed_positions=int(np.sum(order != base))))
    return rows
