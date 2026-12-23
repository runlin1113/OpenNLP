# Main system release evidence

This directory contains small, versioned evidence files for the 2026-12-23 Main release. Raw corpus, full feature caches, neural score caches, and complete TREC runs remain local because they are large and require the RETECO data license and model environment.

- `dev_summary.csv` contains official dev method summaries.
- `dev_pairs.csv` contains the primary paired comparisons.
- `dev_domains.csv` contains per-domain results.
- `train_val_*` contains the internal validation summaries.
- `metrics_dev.json` is the pinned scorer output for Main.
- `selected.json` records the selected model configuration.
- `audit.json` records the candidate-pool and overlap audit.
- `SHA256SUMS.txt` records hashes for the full local experiment artifacts.

The release report separates internal validation, official dev, and hidden test. No hidden-test score is included in this release.

`split_manifest.csv` is the original 863/348 assignment (IDs only). `cv.csv` and `selection.csv` record the two selection rounds. The two `*_queries.csv` extracts contain only IDs and derived statistics for selected comparisons. They omit raw text and relevance files. `SHA256SUMS.txt` describes the historical experiment, including original full tables and local scripts. Do not compare the shortened CSV files or later revisions of the scripts to that snapshot. For the current tracked sources use Git's commit ID.
