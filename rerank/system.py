"""Training, deployment, and reproduction of historical control formulas."""
import gzip
import json
import sys
import time
import os
from pathlib import Path
import numpy as np
import lightgbm as lgb
from .inputs import OUT, OLD, DOMAINS
from .learn import train_data, train, predict, select, matrix, pack, CORE
from .features import z

MODELS = Path(os.getenv('RETECO_MODELS', OUT/'models'))


def fit():
    begin = time.perf_counter()
    cfg = json.loads((OUT/'selected.json').read_text())
    keys, cols, y, totals = train_data()
    main = cfg['groups']
    groups = dict(Main=main, NoContext=[g for g in main if g not in ('peers','reuse')],
                  Core=CORE, AddYear=main+['dates'])
    for g in ['peers','reuse','form']:
        if g in main:
            groups['No'+g.capitalize()] = [a for a in main if a != g]
    metadata = {}
    MODELS.mkdir(exist_ok=True, parents=True)
    for label, gs in groups.items():
        names = select(gs)
        x = matrix(cols, names)
        metadata[label] = []
        for seed in cfg['seeds']:
            booster = train(x, y, names, 'lambdarank', cfg['rounds'], seed)
            file = f'{label}_{seed}.txt'
            (MODELS/file).write_text(booster.model_to_string(), encoding='utf8', newline='\n')
            metadata[label].append(file)
    (MODELS/'index.json').write_text(json.dumps(metadata,indent=2))
    (OUT/'fit.json').write_text(json.dumps(dict(seconds=time.perf_counter()-begin,
        queries=len(keys), hits=int(y.sum()), relevant=int(totals.sum()),
        no_hit=int((y.sum(1)==0).sum()), version=lgb.__version__, config=cfg), indent=2))


def historical(split, keys, ids, cols):
    # Unlike the deployed model, these controls need the old cross-query BM25 cache.
    cache = {}
    with gzip.open(OLD/'cache'/f'features_{split}.jsonl.gz', 'rt', encoding='utf8') as f:
        for line in f:
            r = json.loads(line)
            cache[r['domain'],r['qid'],r['docid']] = r['bm25_score']
    bm = np.array([[cache.pop((d,q,doc)) for doc in row] for (d,q),row in zip(keys,ids)])
    if cache:
        raise ValueError('unaligned old features')
    r1 = cols['base'] + .8*z(bm)
    return dict(Source=-cols['rank'], R1=r1, R2=cols['logit'], R3=z(r1)+.3*cols['neural'],
                FixedLocal=z(cols['base']+.8*cols['bm'])+.3*cols['neural'])


def save_run(keys, ids, scores, label, split):
    if not np.isfinite(scores).all() or scores.shape != ids.shape:
        raise ValueError('invalid outputs')
    order = np.argsort(-scores, kind='stable')
    for d in DOMAINS:
        path = OUT/'runs'/label/d/f'run_1a_{split}.trec'
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf8',newline='\n') as f:
            for i in np.where(keys[:,0]==d)[0]:
                for j,k in enumerate(order[i],1):
                    # Strict scores preserve the selected order even for model ties.
                    f.write(f'{keys[i,1]} Q0 {ids[i,k]} {j} {101-j} {label}\n')


def infer(split, comparisons=False):
    begin = time.perf_counter()
    keys, ids, cols = pack(split)
    index = json.loads((MODELS/'index.json').read_text())
    scores = historical(split,keys,ids,cols) if comparisons else {}
    for label, files in index.items():
        if label != 'Main' and not comparisons:
            continue
        predictions = []
        for file in files:
            m = lgb.Booster(model_str=(MODELS/file).read_text(encoding='utf8'))
            predictions.append(predict(m, matrix(cols,m.feature_name())))
        scores[label] = np.mean(predictions,axis=0)
    if comparisons:
        # Post-hoc control: keep tie order inside each group, demote all high-overlap passages.
        for k in ('NoContext','R3'):
            ranks = np.argsort(np.argsort(-scores[k],kind='stable'),axis=1)
            scores[k+'Demote'] = -ranks - 100*(cols['contained']>.5)
    for label,s in scores.items():
        save_run(keys,ids,s,label,split)
    np.save(OUT/f'{split}.raw.npy',scores['Main'])
    print(split,list(scores),len(keys),round(time.perf_counter()-begin,3))


if __name__ == '__main__':
    if sys.argv[1] == 'fit':
        fit()
    elif sys.argv[1] in ('infer','compare'):
        infer(sys.argv[2],sys.argv[1]=='compare')
    else:
        raise SystemExit('fit | infer SPLIT | compare SPLIT')
