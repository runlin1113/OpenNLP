import json
import csv
import hashlib
from pathlib import Path
from collections import defaultdict

import pytrec_eval

ROOT = Path.home() / "projects/ReasonIR"
RUN = (ROOT / "evidence/current_run.txt").read_text().strip()
OUT = ROOT / "results/supplement_runs" / RUN
DATA = ROOT / "data/track1_tempo"

SCORE = OUT / "rank_evaluation"
SCORE.mkdir(exist_ok=False)

GROUPS = {
    "train_q512_d512": ("train", 1211),
    "dev_q256_d512": ("dev", 519),
    "dev_q512_d512": ("dev", 519),
    "dev_q1024_d512": ("dev", 519)
}

METRICS = [
    "recall_10",
    "recall_100",
    "recip_rank",
    "ndcg_cut_10"
]

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))

def mean(values):
    return sum(values) / len(values)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_qrels(path):
    qrels = defaultdict(dict)
    for line in path.read_text(
        encoding="utf-8-sig"
    ).splitlines():
        if line.strip():
            qid, _, docid, rel = line.split()
            qrels[qid][docid] = max(0, int(rel))
    return dict(qrels)

def load_rank(path):
    rows = defaultdict(list)

    for line in path.read_text().splitlines():
        if line.strip():
            qid, _, docid, rank, score, tag = line.split()
            rows[qid].append((int(rank), docid))

    result = {}

    for qid, docs in rows.items():
        docs.sort()

        assert [r for r, _ in docs] == list(
            range(1, len(docs) + 1)
        ), f"Invalid ranks: {qid}"

        assert len({d for _, d in docs}) == len(docs)

        # Use rank-derived scores, not original similarity.
        result[qid] = {
            docid: float(-rank)
            for rank, docid in docs
        }

    return result

overall_rows = []

for group, (split, expected) in GROUPS.items():
    domain_rows = []
    all_queries = []
    total = 0

    files = sorted(
        (OUT / group).glob(f"*/run_1a_{split}.trec")
    )

    assert len(files) == 13, group

    print("\n=====", group, "=====")

    for path in files:
        domain = path.parent.name

        completed = json.loads(
            (path.parent / "completed.json").read_text()
        )

        assert sha(path) == completed["ranking_sha256"]

        qrels = load_qrels(
            DATA / domain / f"qrels_{split}.txt"
        )

        run = load_rank(path)

        examples = [
            json.loads(line)
            for line in (
                DATA / domain / f"examples_{split}.jsonl"
            ).read_text(
                encoding="utf-8-sig"
            ).splitlines()
            if line.strip()
        ]

        expected_ids = {str(x["id"]) for x in examples}

        assert set(run) == expected_ids, (
            domain, "query coverage mismatch"
        )

        assert set(qrels) <= set(run)

        assert all(len(v) == 100 for v in run.values())

        evaluator = pytrec_eval.RelevanceEvaluator(
            qrels,
            {"recall.10,100", "recip_rank", "ndcg_cut.10"}
        )

        per_query = evaluator.evaluate(run)

        assert set(per_query) == set(qrels)

        result = {
            "domain": domain,
            "ranked_queries": len(run),
            "judged_queries": len(per_query),
            "ranking_sha256": sha(path),
            **{
                m: mean([v[m] for v in per_query.values()])
                for m in METRICS
            }
        }

        total += len(run)
        domain_rows.append(result)
        all_queries.extend(per_query.values())

        save(
            SCORE / group / domain / "metrics.json",
            result
        )

        save(
            SCORE / group / domain / "per_query_metrics.json",
            per_query
        )

        print(
            f"{domain:12s}",
            f"queries={len(run):4d}",
            f"nDCG@10={result['ndcg_cut_10']:.6f}"
        )

    assert total == expected, (group, total)

    summary = {
        "group": group,
        "split": split,
        "domains": len(domain_rows),
        "queries": total,
        "protocol": "local pytrec_eval file-rank scoring",
        "domain_macro": {
            m: mean([r[m] for r in domain_rows])
            for m in METRICS
        },
        "query_macro": {
            m: mean([r[m] for r in all_queries])
            for m in METRICS
        }
    }

    save(SCORE / group / "overall_metrics.json", summary)

    with (SCORE / group / "domains.csv").open("w") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(domain_rows[0])
        )
        writer.writeheader()
        writer.writerows(domain_rows)

    overall_rows.append({
        "group": group,
        "queries": total,
        **summary["domain_macro"]
    })

    print("DOMAIN MACRO:", summary["domain_macro"])

with (SCORE / "summary.csv").open("w") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(overall_rows[0])
    )
    writer.writeheader()
    writer.writerows(overall_rows)

print("\n===== FINAL RESULTS =====")
print((SCORE / "summary.csv").read_text())

print("SCORING COMPLETED")
print("Saved:", SCORE)
