from pathlib import Path
from collections import defaultdict
import math

BASE = Path("data/track1_tempo/iota")

RUNS = {
    "Full Retrieval": Path("results/iota_full_20261127_160353"),
    "Chunked Retrieval": Path("results/iota_chunked_20261127_113834"),
}

def load_qrels(path):
    qrels = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            qid, _, docid, rel = line.split()
            qrels[qid][docid] = int(rel)
    return qrels

def load_run(path):
    run = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for line in f:
            qid, _, docid, rank, score, tag = line.split()
            rank = int(rank)
            score = float(score)

            if docid not in run[qid] or rank < run[qid][docid][0]:
                run[qid][docid] = (rank, score)

    return {
        qid: sorted(
            docs.items(),
            key=lambda x: (x[1][0], x[0])
        )
        for qid, docs in run.items()
    }

def evaluate(qrels, run):
    metrics = defaultdict(list)

    for qid, relevant in qrels.items():
        retrieved = [
            docid for docid, _ in run.get(qid, [])
        ]

        total_rel = sum(v > 0 for v in relevant.values())
        if total_rel == 0:
            continue

        for k in (10, 100):
            hits = sum(
                relevant.get(doc, 0) > 0
                for doc in retrieved[:k]
            )
            metrics[f"Recall@{k}"].append(hits / total_rel)

        rr = next(
            (1 / i for i, doc in enumerate(retrieved, 1)
             if relevant.get(doc, 0) > 0),
            0
        )
        metrics["MRR"].append(rr)

        dcg = sum(
            (2 ** relevant.get(doc, 0) - 1) / math.log2(i + 2)
            for i, doc in enumerate(retrieved[:10])
        )

        ideal = sorted(relevant.values(), reverse=True)[:10]
        idcg = sum(
            (2 ** rel - 1) / math.log2(i + 2)
            for i, rel in enumerate(ideal)
        )

        metrics["NDCG@10"].append(dcg / idcg if idcg else 0)

    return {
        k: sum(v) / len(v)
        for k, v in metrics.items()
    }

for split in ("train", "dev"):
    qrels = load_qrels(BASE / f"qrels_{split}.txt")

    print(f"\n{'='*65}")
    print(f"{split.upper()} COMPARISON (DEDUPLICATED)")
    print("="*65)

    for name, directory in RUNS.items():
        run = load_run(directory / f"run_1a_{split}.trec")
        result = evaluate(qrels, run)

        print(f"\n{name}")
        for metric, value in result.items():
            print(f"{metric:12s}: {value:.4f}")
