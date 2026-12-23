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
