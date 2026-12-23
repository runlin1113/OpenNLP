"""Second train_fit sweep. Select without using train_val or dev labels."""
import csv
import json
import numpy as np
from .learn import train, predict, folds, train_data, select, matrix, FULL, CORE
from .inputs import OUT, DOMAINS

SEEDS = [20261223, 20261224, 20261225]
TRIALS = [160, 320, 480]
CANDIDATES = [FULL, (*FULL,'reuse'), (*CORE,'peers'), (*CORE,'peers','reuse')]


def choose():
    keys, cols, y, total = train_data()
    fold = folds(keys)
    discount = 1/np.log2(np.arange(2,12))
    ideal = np.cumsum(discount)[np.minimum(total,10)-1]
    records = []
    for groups in CANDIDATES:
        names = select(groups)
        x = matrix(cols, names)
        predictions = {n:np.zeros_like(y,dtype=float) for n in TRIALS}
        for i in range(5):
            for seed in SEEDS:
                m = train(x[fold!=i],y[fold!=i],names,'lambdarank',max(TRIALS),seed)
                for n in predictions:
                    predictions[n][fold==i] += predict(m,x[fold==i],n)/len(SEEDS)
        for n,p in predictions.items():
            order = np.argsort(-p, kind='stable')[:,:10]
            values = (np.take_along_axis(y,order,axis=1) @ discount) / ideal
            means = {d:values[keys[:,0]==d].mean() for d in DOMAINS}
            macro = np.mean(list(means.values()))
            records.append(dict(groups=' '.join(groups), rounds=n, macro=macro, **means))
            print(groups, n, macro, flush=True)
    with (OUT/'selection.csv').open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    threshold = max(r['macro'] for r in records)-.003
    best = min((r for r in records if r['macro'] >= threshold),
               key=lambda r:(len(select(r['groups'].split())),r['rounds'],-r['macro']))
    config = dict(groups=best['groups'].split(), rounds=best['rounds'], seeds=SEEDS, cv=best['macro'])
    (OUT/'selected.json').write_text(json.dumps(config,indent=2))


if __name__ == '__main__':
    choose()
