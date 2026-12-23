# Pinned official RETECO scorer

`score_runs.py` is the official scorer delivered for RETECO v1.1 Track 1a and
approved in the local scoring decision dated 2026-12-14. Its SHA-256 is
`30d8c28e9fd1377011c3b886c1faefc409c8cfc07db8b39d81eb5f8291671e54`.

`baseline.score` checks this digest before loading the scorer. Official nDCG@10
uses submitted scores, with ties resolved by descending document ID. The
submitted rank order is retained as a diagnostic cross-check. The vendored file
has no project changes.
