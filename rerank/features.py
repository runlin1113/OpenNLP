"""Label-free features inside one ReasonIR list at a time."""
from collections import Counter
import gzip
import html
import json
import re
import sys
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from .inputs import OUT, DOMAINS, inputs, ce_path

STOP = set("""a an the and or of to in on for with is are was were be been being that this these
those it its as at by from which who whom what when where why how do does did not no than then
there their they them he she his her you your we our i me my can could would should may might
will shall have has had about into over under more most such other some any all also if but so
very much many one two three first second new used use using done just like would want know
get really out up any something has only however there here""".split())
TOKEN = re.compile('[a-z0-9]+')
TAG = re.compile('<[^>]+>')
YEAR = re.compile(r'(?:1[4-9]|20)\d\d')


def z(values):
    a = np.asarray(values, dtype=float)
    return (a - a.mean(axis=-1, keepdims=True)) / np.maximum(a.std(axis=-1, keepdims=True), 1e-10)


def tokens(text):
    return TOKEN.findall(html.unescape(TAG.sub(' ', text)).lower())


def terms(words):
    return [w for w in words if len(w) >= 2 and w not in STOP and not w.isdigit()]


def support(bags, query, anchor):
    """Cosine on non-query TF-IDF terms, no self-votes."""
    vocab = {}
    indices, values, ptr = [], [], [0]
    for bag in bags:
        for w, f in bag.items():
            if w not in query:
                indices.append(vocab.setdefault(w, len(vocab)))
                values.append(f)
        ptr.append(len(values))
    x = csr_matrix((np.log1p(values), indices, ptr), shape=(len(bags), len(vocab)))
    x = x.multiply(np.log((len(bags)+1) / (1 + np.bincount(indices, minlength=len(vocab))))) if values else x
    x = x.multiply(1 / np.sqrt(np.maximum(x.multiply(x).sum(axis=1).A, 1e-12))).tocsr()
    sim = (x @ x.T).toarray()
    np.fill_diagonal(sim, 0)
    # Direct support and support at a distance, after excluding near copies.
    peers = sim * (sim < .75)
    weights = np.exp(anchor - np.max(anchor))
    return dict(nearest=sim.max(1), close3=np.sort(sim)[:, -3:].mean(1),
                density=sim.mean(1), support=(peers @ weights) / np.maximum(weights.sum()-weights, 1e-10),
                best_peer=(peers * weights).max(1))


def reuse(words):
    """Directional overlap of distinct four-token sequences among the candidates."""
    vocab, idx, ptr = {}, [], [0]
    for t in words:
        for seq in sorted(set(zip(t, t[1:], t[2:], t[3:]))):
            idx.append(vocab.setdefault(seq, len(vocab)))
        ptr.append(len(idx))
    a = csr_matrix((np.ones(len(idx)), idx, ptr), shape=(len(words), len(vocab)))
    shared = (a @ a.T).toarray()
    np.fill_diagonal(shared, 0)
    frac = shared / np.maximum(1, np.diff(ptr)[:, None])
    return dict(contained=frac.max(1), contains=frac.max(0),
                copies=(frac > .5).sum(1), overlap=shared.max(1))


def features(query, docs, scores, ce):
    head = terms(tokens(query.strip().split('\n')[0]))
    raw = tokens(query)
    qw = terms(raw)
    qt = Counter(qw)
    words = [tokens(d[:5000]) for d in docs]
    bags = [Counter(terms(t)) for t in words]
    n = len(bags)
    dl = np.array([max(1, len(w)) for w in words])
    den = 1.2 * (.25 + .75 * dl / dl.mean())
    bm = np.zeros(n)
    title = bm.copy()
    cov = bm.copy()
    rare = bm.copy()
    for w, freq in qt.items():
        tf = np.array([b[w] for b in bags])
        idf = np.log((n+1) / (.5 + (tf > 0).sum()))
        part = idf * tf * 2.2 / (tf + den)
        bm += part * freq
        if w in head:
            title += part
        cov += (tf > 0) / len(qt)
        rare = np.maximum(rare, idf * (tf > 0))
    grams = set(zip(qw, qw[1:]))
    phrase = [len(grams.intersection(zip(t, t[1:]))) for t in map(terms, words)]
    qy = {w for w in raw if YEAR.fullmatch(w)}
    dy = [{w for w in t if YEAR.fullmatch(w)} for t in words]
    anchor = z(z(scores) + .8*z(bm)) + .3*z(ce)
    feats = dict(base=z(scores), similarity=scores, rank=np.arange(1, n+1),
                 neural=z(ce), logit=ce, bm=z(bm), title=z(title), coverage=cov,
                 rare=rare, phrase=z(phrase), length=dl, relative_length=z(np.log(dl)),
                 question=[min(d[:5000].count('?'), 5) for d in docs],
                 personal=[sum(w in ('i','me','my','we','our','you','your') for w in t)/l
                           for t, l in zip(words, dl)],
                 year_match=[len(qy & ys) for ys in dy])
    feats.update(support(bags, qt, anchor))
    feats.update(reuse(words))
    return feats


def build(split):
    start = perf_counter()
    ce = {}
    with gzip.open(ce_path(split), 'rt', encoding='utf8') as f:
        for line in f:
            r = json.loads(line)
            k = r['domain'], r['qid'], r['docid']
            if k in ce:
                raise ValueError('duplicate CE observation')
            ce[k] = r['ce_score']
    keys, ids, arrays = [], [], []
    for domain in DOMAINS:
        for q, query, docs, content, scores in inputs(split, domain):
            vals = [ce.pop((domain, q, d)) for d in docs]
            feats = features(query, content, scores, vals)
            keys.append((domain, q))
            ids.append(docs)
            arrays.append(np.column_stack(list(feats.values())))
        print(domain, len(keys), round(perf_counter()-start, 2), flush=True)
    if ce or not np.isfinite(arrays).all():
        raise ValueError('unexpected scores or invalid features')
    np.savez_compressed(OUT / f'{split}.npz', X=arrays, keys=keys, ids=ids, names=list(feats))
    (OUT / f'{split}.features.json').write_text(json.dumps(dict(seconds=perf_counter()-start,
                                                            queries=len(keys), names=list(feats))))


if __name__ == '__main__':
    build(sys.argv[1])
