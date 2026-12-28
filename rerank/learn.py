"""Fit only on train_fit. Inspect alternatives via domain-stratified query folds."""
import csv
import hashlib
import json
import numpy as np
import lightgbm as lgb
from .inputs import OUT, TRACK, DOMAINS, ROOT
from .features import z

SPLITS = ROOT/'rerank/evidence/20261223/split_manifest.csv'
GROUPS = dict(dense='base similarity rank', ce='neural logit', lexical='bm title coverage rare phrase',
              form='length relative_length question personal',
              peers='nearest close3 density support best_peer', dates='year_match',
              reuse='contained contains copies overlap')
CORE = ('dense','ce','lexical')
FULL = (*CORE,'form','peers')


def select(groups):
    return [v for g in groups for v in GROUPS[g].split()]


def pack(split):
    with np.load(OUT/f'{split}.npz') as f:
        return f['keys'], f['ids'], dict(zip(f['names'], f['X'].transpose(2,0,1)))


def manifest():
    with SPLITS.open(encoding='utf8') as f:
        m = {(r['domain'], r['qid']):r['split'] for r in csv.DictReader(f)}
    if len(m) != 1211 or list(m.values()).count('train_fit') != 863:
        raise ValueError('invalid split')
    return m


def train_data():
    keys, docs, cols = pack('train')
    m = manifest()
    if set(map(tuple, keys)) != m.keys():
        raise ValueError('split mismatch')
    mask = np.array([m[tuple(k)] == 'train_fit' for k in keys])
    keys, docs = keys[mask], docs[mask]
    rel = {tuple(k):set() for k in keys}
    for domain in DOMAINS:
        with (TRACK/domain/'qrels_train.txt').open() as f:
            for line in f:
                q, _, d, grade = line.split()
                if (domain,q) in rel and int(grade) > 0:
                    rel[domain,q].add(d)
    gold = [rel[tuple(k)] for k in keys]
    if not all(gold):
        raise ValueError('no qrels')
    y = np.array([[int(d in g) for d in row] for row,g in zip(docs,gold)])
    return keys, {k:v[mask] for k,v in cols.items()}, y, np.array(list(map(len,gold)))


def matrix(cols, names):
    return np.stack([cols[n] for n in names], axis=-1)


def train(x, y, names, objective='binary', rounds=90, seed=20261223, num_leaves=9):
    """Fit one booster.

    ``num_leaves`` was hard-coded to 9 in the 2026-12-23 release. It is now a
    parameter so that Main and NoContext can be tuned under the same budget
    (member C phase 2). The default stays 9, therefore replaying the frozen
    Main configuration is bit-for-bit unchanged. See member_C_reranking.md.
    """
    if num_leaves < 2:
        raise ValueError('num_leaves must be >= 2')
    params = dict(objective=objective, num_leaves=num_leaves, min_data_in_leaf=80,
                  learning_rate=.06, lambda_l2=3., num_threads=5, verbosity=-1,
                  seed=seed, deterministic=True, force_col_wise=True, feature_fraction=.85)
    ds = lgb.Dataset(x.reshape(-1,len(names)), label=y.ravel(), feature_name=names,
                     group=[100]*len(x) if objective == 'lambdarank' else None)
    return lgb.train(params, ds, num_boost_round=rounds)


def predict(model, x, rounds=None):
    scores = model.predict(x.reshape(-1, x.shape[-1]), raw_score=True, num_threads=5,
                           num_iteration=rounds)
    return scores.reshape(x.shape[:2])


def folds(keys):
    fold = np.full(len(keys), -1)
    for d in DOMAINS:
        idx = np.where(keys[:,0] == d)[0]
        order = sorted(idx, key=lambda i: hashlib.sha256(('cv23|'+keys[i,1]).encode()).digest())
        fold[order] = np.arange(len(order)) % 5
    return fold


def cv():
    keys, cols, y, totals = train_data()
    fold = folds(keys)
    discount = 1/np.log2(np.arange(2,12))
    ideal = np.cumsum(discount)[np.minimum(totals,10)-1]
    results = []
    def report(name, s):
        order = np.argsort(-s, kind='stable')[:,:10]
        values = (np.take_along_axis(y, order, axis=1) @ discount) / ideal
        means = {d:values[keys[:,0] == d].mean() for d in DOMAINS}
        results.append(dict(method=name, macro=np.mean(list(means.values())), **means))
        print(name, round(results[-1]['macro'],6), flush=True)
    report('source', -cols['rank'])
    anchor = z(cols['base']+.8*cols['bm'])+.3*cols['neural']
    report('fixed',anchor)
    for group,gs in dict(core=CORE, form=(*CORE,'form'), peers=(*CORE,'peers'),
                         full=FULL, year=(*FULL,'dates')).items():
        names = select(gs)
        x = matrix(cols, names)
        for obj in ['binary','lambdarank']:
            preds = {n:np.zeros_like(anchor) for n in (40,90,160)}
            for i in range(5):
                model = train(x[fold!=i], y[fold!=i], names, obj, 160)
                for n,p in preds.items():
                    p[fold==i] = predict(model, x[fold==i], n)
            for n,p in preds.items():
                for a in [0,.3]:
                    report(f'{group}_{obj}_{n}_{a}', z(p)+a*z(anchor))
    with (OUT/'cv.csv').open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)


if __name__ == '__main__':
    cv()
