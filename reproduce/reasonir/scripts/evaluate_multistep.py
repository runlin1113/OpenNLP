import json
import math
from pathlib import Path

ROOT = Path("results/iota_multistep_20261128_v2")


def evaluate(gold_ids, retrieved):
    gold = set(gold_ids)

    if not gold:
        return None

    hits10 = [
        doc in gold for doc in retrieved[:10]
    ]

    hits100 = [
        doc in gold for doc in retrieved[:100]
    ]

    recall10 = sum(hits10) / len(gold)
    recall100 = sum(hits100) / len(gold)

    rr = 0
    for rank, doc in enumerate(retrieved, 1):
        if doc in gold:
            rr = 1 / rank
            break

    dcg = sum(
        1 / math.log2(i + 2)
        for i, doc in enumerate(retrieved[:10])
        if doc in gold
    )

    ideal_hits = min(len(gold), 10)

    idcg = sum(
        1 / math.log2(i + 2)
        for i in range(ideal_hits)
    )

    ndcg = dcg / idcg if idcg else 0

    return {
        "R10": recall10,
        "R100": recall100,
        "MRR": rr,
        "NDCG10": ndcg
    }


for split in ["train", "dev"]:

    path = ROOT / f"step_details_{split}.json"

    with open(path, encoding="utf-8") as f:
        steps = json.load(f)

    results = []

    print("\n" + "=" * 75)
    print(f"{split.upper()} STEP-LEVEL EVALUATION")
    print("=" * 75)

    for step in steps:

        gold = step["gold_ids"]

        retrieved = [
            x["doc_id"]
            for x in step["top_results"]
        ]

        metrics = evaluate(gold, retrieved)

        results.append(metrics)

        print(
            f"Query: {step['query_id']:<12} "
            f"Step: {str(step['step']):<5} "
            f"Gold: {len(gold):<3} "
            f"R@10: {metrics['R10']:.4f} "
            f"R@100: {metrics['R100']:.4f} "
            f"MRR: {metrics['MRR']:.4f} "
            f"NDCG@10: {metrics['NDCG10']:.4f}"
        )

    print("-" * 75)

    for metric in ["R10", "R100", "MRR", "NDCG10"]:
        avg = sum(x[metric] for x in results) / len(results)
        print(f"Macro {metric:10s}: {avg:.4f}")

    print("Total steps:", len(results))

print("\nSTEP-LEVEL EVALUATION COMPLETED!")
