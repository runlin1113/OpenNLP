from pathlib import Path
from collections import defaultdict
import math

BASE = Path("data/track1_tempo/iota")
RESULT = Path("results/iota_chunked_20261127_113834")

def load_qrels(path):
    qrels = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            qid, _, docid, rel = line.split()
            qrels[qid][docid] = int(rel)
    return qrels

def load_run(path):
    run = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            qid, _, docid, rank, score, tag = line.split()
            run[qid].append((int(rank), docid))
    for qid in run:
        run[qid].sort()
    return run

def evaluate(qrels, run):
    results = defaultdict(list)

    for qid, relevant in qrels.items():
        if not relevant:
            continue

        retrieved = [doc for _, doc in run.get(qid, [])]
        total_rel = sum(v > 0 for v in relevant.values())

        for k in [10, 100]:
            hits = [
                relevant.get(doc, 0) > 0
                for doc in retrieved[:k]
            ]
            recall = sum(hits) / total_rel
            results[f"Recall@{k}"].append(recall)

        rr = 0
        for rank, doc in enumerate(retrieved, 1):
            if relevant.get(doc, 0) > 0:
                rr = 1 / rank
                break
        results["MRR"].append(rr)

        dcg = sum(
            (2 ** relevant.get(doc, 0) - 1) / math.log2(i + 2)
            for i, doc in enumerate(retrieved[:10])
        )

        ideal = sorted(relevant.values(), reverse=True)[:10]
        idcg = sum(
            (2 ** rel - 1) / math.log2(i + 2)
            for i, rel in enumerate(ideal)
        )

        results["NDCG@10"].append(
            dcg / idcg if idcg else 0
        )

    return {
        key: sum(values) / len(values)
        for key, values in results.items()
    }

for split in ["train", "dev"]:
    qrels = load_qrels(BASE / f"qrels_{split}.txt")
    run = load_run(RESULT / f"run_1a_{split}.trec")

    metrics = evaluate(qrels, run)

    print(f"\n===== {split.upper()} RESULTS =====")
    print(f"Queries: {len(qrels)}")

    for name, value in metrics.items():
        print(f"{name:12s}: {value:.4f}")

print("\nEvaluation completed!")
