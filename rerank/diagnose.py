"""Post-ranking diagnostics. Never imported by the model."""
import csv
import hashlib
import json
from collections import Counter
import numpy as np
from .inputs import OUT, TRACK, DOMAINS, RESULTS, texts
from baseline.score import parse_run,parse_qrels
from .evaluate import dump


def fingerprint(text):
    return hashlib.sha256(' '.join(text.lower().split()).encode()).digest()


def diagnose():
    with (RESULTS/'20261219_temporal_incremental_runlin/audit/split_manifest.csv').open() as f:
        fit = {(r['domain'],r['qid']) for r in csv.DictReader(f) if r['split']=='train_fit'}
    with np.load(OUT/'dev.npz') as dev:
        feats = dev['X']
        ids = dev['ids']
        names = list(dev['names'])
        pos = {tuple(k):i for i,k in enumerate(dev['keys'])}
    with (OUT/'dev_queries.csv').open() as f:
        metrics = {(r['domain'],r['qid']):r for r in csv.DictReader(f)}
    counts = Counter()
    sets = {k:set() for k in ('fit_queries','dev_queries','fit_pool','dev_pool','fit_positive','dev_positive')}
    cases = []
    for d in DOMAINS:
        runs = {k:parse_run(OUT/'runs'/k/d/'run_1a_dev.trec') for k in ('Main','NoContext','Source','R3','Transfer')}
        train = parse_run(OUT/'runs/Source'/d/'run_1a_train.trec')
        seen = {doc for q,row in train.items() if (d,q) in fit for doc in row}
        found = {doc for row in runs['Source'].values() for doc in row}
        gold = parse_qrels(TRACK/d/'qrels_dev.txt')
        fit_gold = {doc for q,g in parse_qrels(TRACK/d/'qrels_train.txt').items() if (d,q) in fit for doc in g}
        test_gold = set().union(*gold.values())
        docs = texts(TRACK/d/'documents.jsonl','content',seen|found|fit_gold|test_gold)
        hashes = {doc:fingerprint(t) for doc,t in docs.items()}
        queries = texts(TRACK/d/'examples_dev.jsonl','query')
        sets['dev_queries'].update(map(fingerprint,queries.values()))
        sets['fit_queries'].update(fingerprint(t) for q,t in texts(TRACK/d/'examples_train.jsonl','query').items() if (d,q) in fit)
        for n,docs in [('fit_pool',seen),('dev_pool',found),('fit_positive',seen & fit_gold),('dev_positive',test_gold)]:
            sets[n].update(hashes[x] for x in docs)
        counts['shared_pool_ids'] += len(seen & found)
        counts['shared_positive_ids'] += len(fit_gold & seen & test_gold)
        for q in sorted(queries):
            row = metrics[d,q]
            i = pos[d,q]
            index = {doc:j for j,doc in enumerate(ids[i])}
            high = feats[i,:,names.index('contained')]>0.5
            hit = np.array([doc in gold[q] for doc in ids[i]])
            counts['high'] += int(high.sum())
            counts['high_gold'] += int((hit & high).sum())
            counts['low'] += int((~high).sum())
            counts['low_gold'] += int((hit & ~high).sum())
            counts['none'] += int(not hit.any())
            counts['seen_gold_queries'] += int(bool(seen & gold[q].keys()))
            out = dict(domain=d,qid=q,title=queries[q].split('\n')[0][:140],pool_hits=hit.sum(),
                       high=int(high.sum()),gold_high=int((hit & high).sum()))
            for k,run in runs.items():
                top = [index[v] for v in run[q][:10]]
                counts[k+'_high10'] += int(high[top].sum())
                counts[k+'_gold10'] += int(hit[top].sum())
                counts[k+'_gold_high10'] += int((hit[top] & high[top]).sum())
                out[k] = float(row[k])
                out[k+'_high10'] = int(high[top].sum())
                out[k+'_gold_ranks'] = ' '.join(str(j+1) for j,x in enumerate(run[q]) if x in gold[q])
            cases.append(out)
    for n in ['queries','pool','positive']:
        counts['same_text_'+n] = len(sets['fit_'+n] & sets['dev_'+n])
        counts['unique_dev_'+n] = len(sets['dev_'+n])
    counts['dev_positive_text_in_fit_pool'] = len(sets['dev_positive'] & sets['fit_pool'])
    dump('cases.csv',cases)
    (OUT/'audit.json').write_text(json.dumps(counts,indent=2))
    print(counts)


if __name__ == '__main__':
    diagnose()
