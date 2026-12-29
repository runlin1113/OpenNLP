"""Candidate-to-candidate input matrices for the P4 MMR / demotion controls.

The two strong controls (``rerank/controls.py``, member C) need, per query,
matrices that ``rerank/features.py`` builds internally and then reduces to
scalar columns.  This module exposes those matrices without changing the
released feature code:

* ``peer_similarity(query, docs)`` -- the non-query TF-IDF cosine matrix that
  ``features.support`` multiplies to obtain ``nearest``/``close3``/``density``/
  ``support``/``best_peer``.  Rows are L2-normalised, the diagonal is zero.
* ``fourgram_parts(docs)`` / ``contained_from_parts`` / ``reuse_similarity`` --
  the distinct four-token overlap matrix behind ``features.reuse``.  The
  directional row maximum ``shared / count_i`` reproduces ``contained``; the
  symmetric overlap coefficient ``shared / min(count_i, count_j)`` is the
  alternative MMR similarity used for the pre-registered sensitivity check.

Only the query text and candidate text are read.  No labels, answers, guidance
or document-id patterns are used.  The P4 driver verifies both reductions
against the stored ``train.npz`` / ``dev.npz`` feature columns before any
score is computed.  See ``reports/20261229_p4_p5_controls/protocol_p4_p5.md``.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix

from .features import terms, tokens


def _tfidf(bags, query_terms):
    """Non-query TF-IDF rows, L2-normalised; identical to features.support."""
    vocab = {}
    indices, values, ptr = [], [], [0]
    for bag in bags:
        for w, f in bag.items():
            if w not in query_terms:
                indices.append(vocab.setdefault(w, len(vocab)))
                values.append(f)
        ptr.append(len(values))
    x = csr_matrix((np.log1p(values), indices, ptr), shape=(len(bags), len(vocab)))
    if values:
        x = x.multiply(np.log((len(bags) + 1) / (1 + np.bincount(indices, minlength=len(vocab)))))
    # features.support uses ``np.matrix.A`` here; np.asarray gives the same (n, 1) block.
    squared = np.asarray(x.multiply(x).sum(axis=1)).reshape(-1, 1)
    norms = np.sqrt(np.maximum(squared, 1e-12))
    return x.multiply(1.0 / norms).tocsr()


def peer_similarity(query, docs):
    """(n, n) cosine similarity of candidate docs on non-query terms; diag 0."""
    qt = Counter(terms(tokens(query)))
    bags = [Counter(terms(tokens(d[:5000]))) for d in docs]
    x = _tfidf(bags, qt)
    sim = (x @ x.T).toarray()
    np.fill_diagonal(sim, 0.0)
    return sim


def fourgram_parts(docs):
    """Return ``(shared, counts)`` for the distinct four-token sets of docs.

    ``shared[i, j]`` is the number of four-token sequences present in both
    documents (diagonal zero); ``counts[i]`` is the number of distinct
    sequences in document i.  Mirrors ``features.reuse`` tokenisation.
    """
    words = [tokens(d[:5000]) for d in docs]
    vocab, idx, ptr = {}, [], [0]
    for t in words:
        for seq in sorted(set(zip(t, t[1:], t[2:], t[3:]))):
            idx.append(vocab.setdefault(seq, len(vocab)))
        ptr.append(len(idx))
    a = csr_matrix((np.ones(len(idx)), idx, ptr), shape=(len(words), len(vocab)))
    shared = (a @ a.T).toarray()
    np.fill_diagonal(shared, 0.0)
    return shared, np.diff(ptr)


def contained_from_parts(shared, counts):
    """Directional coverage max_j shared[i, j] / max(1, count_i) = contained."""
    return shared.max(axis=1) / np.maximum(1, counts)


def overlap_from_parts(shared, counts):
    """Symmetric four-token overlap coefficient ``shared / min(count_i, count_j)``; diag 0."""
    denom = np.minimum.outer(counts, counts)
    sim = np.zeros(shared.shape, dtype=float)
    mask = denom > 0
    sim[mask] = shared[mask] / denom[mask]
    np.fill_diagonal(sim, 0.0)
    return sim


def reuse_similarity(query, docs):
    """(n, n) symmetric four-token overlap coefficient; diag 0. Query is not used."""
    del query  # the text relation is query-independent, like features.reuse
    return overlap_from_parts(*fourgram_parts(docs))
