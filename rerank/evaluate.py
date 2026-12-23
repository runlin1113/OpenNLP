"""Score actual runs using the pinned public scorer and paired query inference."""
import csv
import json
import numpy as np
from baseline.score import parse_run, parse_qrels, score_domain, ndcg_at_k, _topic_ids, _corpus_docids
from .inputs import OUT, ROOT, RESULTS, TRACK, DOMAINS, R, source

B = 10000
PRIMARY = ('R3','NoContext','Source')


def dump(name, rows):
    with (OUT/name).open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired(domain, difference, seed=20261223):
    rng = np.random.default_rng(seed)
    boot, null, means = np.zeros(B), np.zeros(B), []
    for d in DOMAINS:
        v = difference[domain==d]
        means.append(v.mean())
        boot += rng.choice(v,(B,len(v))).mean(1)
        null += (v*rng.choice([-1,1],(B,len(v)))).mean(1)
    lo, hi = np.percentile(boot/len(means),[2.5,97.5])
    p = (1+(np.abs(null) >= abs(sum(means))-1e-12).sum())/(1+B)
    w, l = (difference>1e-12).sum(), (difference < -1e-12).sum()
    return dict(delta=np.mean(means), low=lo, high=hi, p=p, holm='',
                domains_up=(np.array(means)>1e-12).sum(), wins=w, ties=len(domain)-w-l, losses=l,
                leave_one_min=(sum(means)-max(means))/12,leave_one_max=(sum(means)-min(means))/12)


def evaluate(split):
    name = 'train_val' if split=='train' else split
    with (RESULTS/'20261219_temporal_incremental_runlin/audit/split_manifest.csv').open() as f:
        val = {(r['domain'],r['qid']) for r in csv.DictReader(f) if r['split']=='train_val'}
    methods = ['Source','R1','R2','R3','FixedLocal','Core','NoContext','NoPeers','NoReuse','NoForm','AddYear','Main']
    methods += ['NoContextDemote','R3Demote']
    if (OUT/'runs/Transfer').exists():
        methods += ['Transfer']
    rows, detail, summary, tests = [], [], [], []
    control = dict(OfficialBM25=RESULTS/'20261122_bm25_v11_final/track1_tempo',
                   B1=RESULTS/'20261219_temporal_evidence_validation_runlin/runs/B1/track1_tempo')
    for k,v in [('ClassBM25','bm25'),('GloVe','glove')]:
        control[k] = ROOT.parent/'OpenNLP-pr2-review/results'/f'20261210_shirako_{v}_merged_{split}_top100/track1_tempo'
    if split=='dev':
        control['Original'] = ROOT/'.local/reasonir_acceptance_20261212/original_runs'
    for domain in DOMAINS:
        folder = TRACK/domain
        qids = sorted(_topic_ids(folder/f'examples_{split}.jsonl'))
        refs = folder/f'qrels_{split}.txt'
        corpus = _corpus_docids(folder/'documents.jsonl')
        gold = parse_qrels(refs)
        original = parse_run(source(split,domain))
        queries = {q:dict(domain=domain,qid=q, positives=len(gold[q]),
                          pool_hits=len(set(original[q]) & gold[q].keys())) for q in qids
                   if split=='dev' or (domain,q) in val}
        paths = {k:OUT/'runs'/k for k in methods}
        paths.update(control)
        for k,path in paths.items():
            run = path/domain/f'run_1a_{split}.trec'
            scores,stats = score_domain(run,refs,qids,corpus)
            if stats['run_coverage']!=1 or stats['unknown_docids_dropped']:
                raise ValueError((domain,k,stats))
            ranked = parse_run(run)
            if k in methods:
                if stats['max_official_file_rank_abs_diff'] > 1e-12:
                    raise ValueError('tie conflict')
                for q in qids:
                    if len(ranked[q])!=100 or set(ranked[q])!=set(original[q]):
                        raise ValueError('candidate pool changed')
                    if k=='Source' and ranked[q]!=original[q]:
                        raise ValueError('wrong source order')
            for s in scores:
                q = s['qid']
                if q not in queries:
                    continue
                metric = s['ndcg@10']
                if abs(s['ndcg_file_rank@10']-ndcg_at_k(ranked[q],set(gold[q])))>1e-10:
                    raise ValueError('scorer mismatch')
                queries[q][k] = metric
                queries[q][k+'_rank'] = s['ndcg_file_rank@10']
                queries[q][k+'_recall'] = s['recall@100']
                queries[q][k+'_mrr'] = s['mrr@100']
        rows.extend(queries.values())
        print(name,domain,len(queries),flush=True)
    if len(rows) != (348 if split=='train' else 519):
        raise ValueError('missing topics')
    dump(f'{name}_queries.csv',rows)
    domains = np.array([r['domain'] for r in rows])
    def col(k):
        return np.array([r[k] for r in rows])
    def means(v):
        return np.array([v[domains==d].mean() for d in DOMAINS])
    for k in paths:
        v = col(k)
        summary.append(dict(method=k,ndcg=means(v).mean(),file_rank=means(col(k+'_rank')).mean(),
                            recall100=means(col(k+'_recall')).mean(),mrr100=means(col(k+'_mrr')).mean(),
                            micro=v.mean(),hit10=int((v>0).sum())))
        if k!='Main':
            tests.append(dict(control=k,**paired(domains,col('Main')-v)))
    pmax = 0
    for i,r in enumerate(sorted([r for r in tests if r['control'] in PRIMARY],key=lambda r:r['p'])):
        pmax = min(1,max(pmax,(len(PRIMARY)-i)*r['p']))
        r['holm'] = pmax
    for d in DOMAINS:
        mask = domains==d
        detail.append(dict(domain=d,queries=mask.sum(), **{k:col(k)[mask].mean() for k in paths}))
    dump(f'{name}_domains.csv',detail)
    dump(f'{name}_summary.csv',summary)
    dump(f'{name}_pairs.csv',tests)
    print(name,[(r['method'],round(r['ndcg'],6)) for r in summary])


if __name__ == '__main__':
    for sp in ('train','dev'):
        evaluate(sp)
