import argparse
import json
from pathlib import Path

import pytrec_eval

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
parser.add_argument("--results", default="results/reasonir/domains")
parser.add_argument("--output", default="results/reasonir/20261203_kalok_reasonir_official_ndcg10.json")
args = parser.parse_args()

data = Path(args.data)
root = Path(args.results)

results = {}
all_scores = []

for domain in sorted(root.iterdir()):
    if not domain.is_dir():
        continue

    with open(data / domain.name / "qrels_dev.txt") as f:
        qrels = pytrec_eval.parse_qrel(f)

    with open(domain / "20261203_kalok_reasonir_run_1a_dev.trec") as f:
        run = pytrec_eval.parse_run(f)

    evaluator = pytrec_eval.RelevanceEvaluator(
        qrels, {"ndcg_cut.10"}
    )

    scores = evaluator.evaluate(run)

    values = [
        scores.get(qid, {}).get("ndcg_cut_10", 0.0)
        for qid in qrels
    ]

    avg = sum(values) / len(values)
    results[domain.name] = avg
    all_scores.extend(values)

    print(
        f"{domain.name:<12} "
        f"Queries={len(values):>3} "
        f"NDCG@10={avg:.4f}"
    )

assert len(results) == 13
assert len(all_scores) == 519

summary = {
    "domains": results,
    "total_queries": len(all_scores),
    "domain_macro_ndcg10":
        sum(results.values()) / len(results),
    "query_macro_ndcg10":
        sum(all_scores) / len(all_scores)
}

output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)

with open(output, "w") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))
print("EVALUATION COMPLETED")
