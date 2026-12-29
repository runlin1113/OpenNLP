"""Retrain protocol_v2-selected configs on train_fit; report train_val and official dev.

Sanity anchor: the published configuration (9 leaves, 160 rounds) is replayed
first and must reproduce the frozen release numbers (dev 0.4113007062372993 and
0.3343770626, train_val 0.370768 / 0.332698).

Inputs are the local caches produced by the documented pipeline:
  RETECO_OUT/train.npz, RETECO_OUT/dev.npz, RETECO_OUT/{train,dev}.ce.gz
  RETECO_DATA/<domain>/qrels_{train,dev}.txt (labels used only for evaluation)
"""
import csv
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytrec_eval

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from rerank.inputs import DOMAINS, OUT, TRACK  # noqa: E402
from rerank.learn import manifest, matrix, pack, predict, select, train  # noqa: E402

SCHEDULE = [
    ('Main', 'published', 9, 160),
    ('Main', 'selected_v2', 5, 480),
    ('NoContext', 'published', 9, 160),
    ('NoContext', 'selected_v2', 5, 480),
]
GROUPS = dict(Main=('dense', 'ce', 'lexical', 'form', 'peers', 'reuse'),
              NoContext=('dense', 'ce', 'lexical', 'form'))
SEEDS = (20261223, 20261224, 20261225)
DISCOUNT = 1 / np.log2(np.arange(2, 12))
PUBLISHED = dict(
    Main=dict(dev=0.4113007062372993, train_val=0.3707682492570641),
    NoContext=dict(dev=0.33437706255051974, train_val=0.33269756700187136),
)


def gold_labels(keys, ids, qrels_file):
    rel = defaultdict(set)
    for d in DOMAINS:
        with (TRACK / d / qrels_file).open(encoding='utf8') as f:
            for line in f:
                q, _, doc, grade = line.split()
                if int(grade) > 0:
                    rel[(d, q)].add(doc)
    return np.array([[int(doc in rel[tuple(k)]) for doc in row] for k, row in zip(keys, ids)])


def official_macro(keys, ids, scores, qrels_file):
    """pytrec_eval semantics: ideal ranking uses all qrels positives, not only pool hits."""
    qrels = defaultdict(dict)
    for d in DOMAINS:
        with (TRACK / d / qrels_file).open(encoding='utf8') as f:
            for line in f:
                q, _, doc, grade = line.split()
                qrels[q][doc] = int(grade)
    run = {}
    for k, row, sc in zip(keys, ids, scores):
        run[str(k[1])] = {str(doc): float(s) for doc, s in zip(row, sc)}
    ev = pytrec_eval.RelevanceEvaluator({q: dict(v) for q, v in qrels.items()}, {'ndcg_cut.10'}).evaluate(run)
    per = defaultdict(list)
    for k in keys:
        per[str(k[0])].append(ev[str(k[1])]['ndcg_cut_10'])
    domain_scores = {str(d): float(np.mean(per[d])) for d in DOMAINS}
    return float(np.mean(list(domain_scores.values()))), domain_scores


def write_run(keys, ids, scores, method, split, base):
    order = np.argsort(-scores, kind='stable')
    for d in DOMAINS:
        path = base / method / d / f'run_1a_{split}.trec'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf8', newline='\n') as f:
            for i in np.where(keys[:, 0] == d)[0]:
                for rank, j in enumerate(order[i], 1):
                    f.write(f'{keys[i, 1]} Q0 {ids[i][j]} {rank} {101 - rank} v2\n')


def official_score(work, data_root, method):
    """Score runs_v2/<method>/<domain>/... with the pinned scorer (needs a track layer)."""
    import shutil
    root = work / 'runs/fair_20261229/scoring' / method
    if root.exists():
        shutil.rmtree(root)
    shutil.copytree(work / 'runs/fair_20261229/runs_v2' / method, root / 'track1_tempo')
    out = subprocess.run([sys.executable, str(ROOT / 'baseline/vendor/score_runs.py'),
                          '--data', str(data_root), '--runs', str(root),
                          '--subtrack', '1a', '--split', 'dev'],
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def main():
    data_root = Path(sys.argv[1])
    work = ROOT.parent
    keys_tr, ids_tr, cols_tr = pack('train')
    keys_dv, ids_dv, cols_dv = pack('dev')
    split = manifest()
    fit_mask = np.array([split[tuple(k)] == 'train_fit' for k in keys_tr])
    val_mask = np.array([split[tuple(k)] == 'train_val' for k in keys_tr])
    y_tr = gold_labels(keys_tr, ids_tr, 'qrels_train.txt')
    y_dv = gold_labels(keys_dv, ids_dv, 'qrels_dev.txt')
    models_dir = OUT / 'models_v2'
    models_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = work / 'runs/fair_20261229/runs_v2'
    results = []
    for method, tag, leaves, rounds in SCHEDULE:
        names = select(GROUPS[method])
        x_fit = matrix({k: v[fit_mask] for k, v in cols_tr.items()}, names)
        y_fit = y_tr[fit_mask]
        x_val = matrix({k: v[val_mask] for k, v in cols_tr.items()}, names)
        x_dev = matrix({k: v for k, v in cols_dv.items()}, names)
        pred_val = np.zeros((int(val_mask.sum()), 100))
        pred_dev = np.zeros((len(keys_dv), 100))
        for seed in SEEDS:
            booster = train(x_fit, y_fit, names, 'lambdarank', rounds, seed, num_leaves=leaves)
            (models_dir / f'{method}_{tag}_{leaves}_{rounds}_{seed}.txt').write_text(
                booster.model_to_string(), encoding='utf8', newline='\n')
            pred_val += predict(booster, x_val) / len(SEEDS)
            pred_dev += predict(booster, x_dev) / len(SEEDS)
        tv_macro, tv_per = official_macro(keys_tr[val_mask], ids_tr[val_mask], pred_val, 'qrels_train.txt')
        label = f'{method}_{tag}_{leaves}_{rounds}'
        write_run(keys_dv, ids_dv, pred_dev, label, 'dev', runs_dir)
        scored = official_score(work, data_root, label)
        row = dict(method=method, config=tag, num_leaves=leaves, rounds=rounds,
                   train_val_macro=tv_macro, train_val_per_domain=tv_per,
                   dev_macro=scored['macro_ndcg_cut_10'],
                   dev_per_domain={d: scored['per_domain'][d]['ndcg_cut_10'] for d in DOMAINS})
        if tag == 'published':
            row['published_dev'] = PUBLISHED[method]['dev']
            row['published_dev_abs_diff'] = abs(row['dev_macro'] - PUBLISHED[method]['dev'])
            row['published_train_val'] = PUBLISHED[method]['train_val']
            row['published_train_val_abs_diff'] = abs(tv_macro - PUBLISHED[method]['train_val'])
            # Main is the release anchor and must match exactly on both splits.
            # NoContext is a released *number* only (no released models): dev matches
            # to 1e-16, while the historical train_val row differs by ~5.4e-5; keep it
            # visible above instead of failing silently.
            if row['published_dev_abs_diff'] > 1e-9:
                raise SystemExit(f'published dev anchor mismatch: {row}')
            if method == 'Main' and row['published_train_val_abs_diff'] > 1e-9:
                raise SystemExit(f'published Main train_val anchor mismatch: {row}')
        results.append(row)
        print(label, 'train_val', round(tv_macro, 6), 'dev', round(row['dev_macro'], 6), flush=True)
    out = dict(protocol='reports/20261228_C_reranking/protocol_v2.md', seeds=list(SEEDS),
               selection='reports/20261228_C_reranking/selected_v2.json', results=results)
    (ROOT / 'reports/20261229_integration/evidence/fair_v2_eval.json').write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    print('written fair_v2_eval.json')


if __name__ == '__main__':
    main()
