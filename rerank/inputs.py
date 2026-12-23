"""Common text-only retrieval inputs. No relevance labels."""
import json
from collections import defaultdict
from pathlib import Path
import math
import os

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
OLD = RESULTS / '20261219_temporal_evidence_validation_runlin' / 'audit'
R = RESULTS / '20261220_parallel_runlin' / 'track_R_reranker'
OUT = Path(os.getenv('RETECO_OUT', RESULTS / '20261223_system'))
TRACK = Path(os.getenv('RETECO_DATA', ROOT / 'data/raw/reteco_v1.1/track1_tempo'))
DOMAINS = 'bitcoin cardano economics genealogy history hsm iota law monero politics quant travel workplace'.split()


def source(split, domain):
    base = Path(os.getenv('RETECO_RUNS', OLD / 'source_runs' / f'reasonir_{split}_q512' / 'track1_tempo'))
    return base / domain / f'run_1a_{split}.trec'


def ce_path(split):
    if split == 'train' and not (OUT / 'train.ce.gz').exists():
        return R / 'metrics/ce_scores.jsonl.gz'
    return OUT / f'{split}.ce.gz'


def texts(path, key, needed=None):
    result = {}
    with path.open(encoding='utf8') as f:
        for line in f:
            o = json.loads(line)
            if needed is None or o['id'] in needed:
                if o['id'] in result:
                    raise ValueError('duplicate id')
                result[o['id']] = o[key]
    if needed is not None and result.keys() != needed:
        raise ValueError('missing candidate text')
    return result


def inputs(split, domain):
    folder = TRACK / domain
    queries = texts(folder / f'examples_{split}.jsonl', 'query')
    runs = defaultdict(list)
    for line in source(split, domain).read_text(encoding='utf8').splitlines():
        q, marker, doc, rank, score, _ = line.split()
        if marker != 'Q0' or not math.isfinite(float(score)):
            raise ValueError('invalid run')
        runs[q].append((int(rank), doc, float(score)))
    if queries.keys() != runs.keys():
        raise ValueError('query coverage mismatch')
    for rows in runs.values():
        rows.sort()
        if [i for i, _, _ in rows] != list(range(1, 101)) or len({d for _, d, _ in rows}) != 100:
            raise ValueError('invalid top 100')
    docs = texts(folder / 'documents.jsonl', 'content', {d for rows in runs.values() for _, d, _ in rows})
    for q in sorted(queries):
        ids = [d for _, d, _ in runs[q]]
        yield q, queries[q], ids, [docs[d] for d in ids], [s for _, _, s in runs[q]]
