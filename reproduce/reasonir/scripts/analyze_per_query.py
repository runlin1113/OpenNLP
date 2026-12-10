from pathlib import Path
from collections import defaultdict
import math

BASE = Path("data/track1_tempo/iota")

FULL = Path("results/iota_full_20261127_160353")
CHUNKED = Path("results/iota_chunked_20261127_113834")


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


def evaluate_one(relevant, retrieved):
    total_rel = sum(v > 0 for v in relevant.values())

    hits = [
        relevant.get(doc, 0) > 0
        for doc in retrieved[:10]
    ]

    recall10 = sum(hits) / total_rel if total_rel else 0

    hits100 = [
        relevant.get(doc, 0) > 0
        for doc in retrieved[:100]
    ]

    recall100 = sum(hits100) / total_rel if total_rel else 0

    rr = 0
    for rank, doc in enumerate(retrieved, 1):
        if relevant.get(doc, 0) > 0:
            rr = 1 / rank
            break

    dcg = sum(
        (2 ** relevant.get(doc, 0) - 1) / math.log2(i + 2)
        for i, doc in enumerate(retrieved[:10])
    )

    ideal = sorted(relevant.values(), reverse=True)[:10]

    idcg = sum(
        (2 ** rel - 1) / math.log2(i + 2)
        for i, rel in enumerate(ideal)
    )

    ndcg = dcg / idcg if idcg else 0

    relevant_ranks = [
        i + 1 for i, doc in enumerate(retrieved)
        if relevant.get(doc, 0) > 0
    ]

    return {
        "R10": recall10,
        "R100": recall100,
        "MRR": rr,
        "NDCG10": ndcg,
        "first_rank": relevant_ranks[0] if relevant_ranks else None,
        "hits10": sum(hits),
        "total_rel": total_rel
    }


for split in ["train", "dev"]:

    print("\n" + "=" * 100)
    print(f"{split.upper()} PER-QUERY COMPARISON")
    print("=" * 100)

    qrels = load_qrels(BASE / f"qrels_{split}.txt")

    full = load_run(FULL / f"run_1a_{split}.trec")
    chunked = load_run(CHUNKED / f"run_1a_{split}.trec")

    print(
        f"{'Query':<12} {'Method':<10} {'R@10':>8} "
        f"{'R@100':>8} {'MRR':>8} {'NDCG@10':>9} "
        f"{'First':>8} {'Hits':>8}"
    )

    for qid, relevant in qrels.items():

        results = {}

        for name, run in [
            ("Full", full),
            ("Chunked", chunked)
        ]:
            retrieved = [doc for _, doc in run.get(qid, [])]
            results[name] = evaluate_one(relevant, retrieved)

        for name in ["Full", "Chunked"]:
            m = results[name]

            print(
                f"{qid:<12} {name:<10} "
                f"{m['R10']:>8.4f} "
                f"{m['R100']:>8.4f} "
                f"{m['MRR']:>8.4f} "
                f"{m['NDCG10']:>9.4f} "
                f"{str(m['first_rank']):>8} "
                f"{m['hits10']:>3}/{m['total_rel']:<4}"
            )

        print("-" * 100)

        a = results["Full"]
        b = results["Chunked"]

        print(
            f"  Delta Chunked-Full: "
            f"R@10={b['R10']-a['R10']:+.4f}, "
            f"MRR={b['MRR']-a['MRR']:+.4f}, "
            f"NDCG@10={b['NDCG10']-a['NDCG10']:+.4f}"
        )

print("\nAnalysis completed!")
