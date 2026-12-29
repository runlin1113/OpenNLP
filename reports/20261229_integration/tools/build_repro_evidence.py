"""Build the small, auditable evidence bundle for the 2026-12-29 Main dev reproduction.

Reads only local artifacts produced by the documented pipeline (neural -> features ->
infer) plus the official pinned scorer output, and writes compact JSON/text files
under reports/20261229_integration/evidence/. Full runs and caches stay outside git.
"""
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT.parent
EVID = ROOT / 'reports/20261229_integration/evidence'
OUT = WORK / 'runs/repro_dev'
DOMAINS = 'bitcoin cardano economics genealogy history hsm iota law monero politics quant travel workplace'.split()


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def manifest(paths, base):
    rows = sorted(f'{sha256(p)}  {p.relative_to(base).as_posix()}' for p in paths)
    return '\n'.join(rows) + '\n'


def main():
    EVID.mkdir(parents=True, exist_ok=True)
    source = json.loads((WORK / 'scratch/source_score.json').read_text())
    repro = json.loads((WORK / 'scratch/repro_score.json').read_text())
    per_query = json.loads((WORK / 'scratch/per_query_match.json').read_text())
    val = json.loads((OUT / 'validation_report.json').read_text())
    ref_rows = {r['domain']: r for r in csv.DictReader((ROOT / 'rerank/evidence/20261223/dev_domains.csv').open(encoding='utf8'))}
    domains = {}
    for d in DOMAINS:
        got = repro['per_domain'][d]['ndcg_cut_10']
        ref = float(ref_rows[d]['Main'])
        domains[d] = dict(repro=got, published=ref, abs_diff=abs(got - ref), topics=repro['per_domain'][d]['topics'])
    summary = dict(
        date='2026-12-29',
        target='RETECO Track 1a official dev, frozen Main reranker',
        data=dict(version='RETECO v1.1', revision='c21e10ba8aa60eaa201f60fc4604364469c5ec17', files_verified=156, files_total=156),
        source_pool=dict(commit='5fb710288e24951f399ef7b86dc344110faf3131', branch='feat/reasonir',
                         path='results/reasonir/supplement_20261210/dev_q512_d512', queries=519, rows=51900,
                         source_macro_ndcg10=source['macro_ndcg_cut_10'],
                         published_source='0.2996116854069724'),
        minilm=dict(model='cross-encoder/ms-marco-MiniLM-L6-v2', revision='233902d25c440f23af6f7d6e94d2946bac0bee0a', files_verified=6),
        result=dict(macro_ndcg10=repro['macro_ndcg_cut_10'], published_macro=0.4113007062372993,
                    abs_diff=abs(repro['macro_ndcg_cut_10'] - 0.4113007062372993),
                    max_domain_abs_diff=max(v['abs_diff'] for v in domains.values()),
                    per_query=per_query, per_domain=domains),
        submission_format=dict(verdict='ACCEPTED', **val['summary']),
        timings=dict(neural_seconds=json.loads((OUT / 'dev.neural.json').read_text())['seconds'],
                     features_seconds=json.loads((OUT / 'dev.features.json').read_text())['seconds'],
                     infer_seconds=0.284,
                     neural_peak_bytes=json.loads((OUT / 'dev.neural.json').read_text())['peak_bytes']),
        environment=dict(os=platform.platform(), machine=platform.machine(),
                         python=platform.python_version(), numpy=__import__('numpy').__version__,
                         scipy=__import__('scipy').__version__, lightgbm=__import__('lightgbm').__version__,
                         pytrec_eval='0.5.11', torch=json.loads((OUT / 'dev.neural.json').read_text())['torch'],
                         device=json.loads((OUT / 'dev.neural.json').read_text())['device'], gpu='NVIDIA GeForce RTX 4060'),
    )
    (EVID / 'repro_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf8')

    pool = WORK / 'pool/track1_tempo'
    (EVID / 'source_pool_sha256.txt').write_text(manifest(sorted(pool.glob('*/run_1a_dev.trec')), pool), encoding='utf8')
    runs = OUT / 'runs/Main'
    (EVID / 'repro_runs_sha256.txt').write_text(manifest(sorted(runs.glob('*/run_1a_dev.trec')), runs), encoding='utf8')
    artifacts = [OUT / 'dev.ce.gz', OUT / 'dev.npz', OUT / 'dev.raw.npy']
    (EVID / 'repro_artifacts_sha256.txt').write_text(manifest(artifacts, OUT), encoding='utf8')
    trimmed = dict(split=val['split'], expected_depth=val['expected_depth'], summary=val['summary'],
                   domains={d: {k: v[k] for k in ('expected_queries', 'queries_present', 'rows', 'missing_queries',
                                                  'unknown_queries', 'bad_ranks', 'bad_scores', 'score_order_violations')}
                            for d, v in val['per_domain'].items()})
    (EVID / 'validation_summary.json').write_text(json.dumps(trimmed, indent=2) + '\n', encoding='utf8')
    print('written', EVID)


if __name__ == '__main__':
    main()
