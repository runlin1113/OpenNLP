import json
from pathlib import Path
from collections import defaultdict

BASE = Path("data/track1_tempo/iota")
FULL = Path("results/iota_full_20261127_160353")
CHUNK = Path("results/iota_chunked_20261127_113834")

TARGETS = ["470_804", "311_807", "2497_799", "2714_798", "314_806"]

# Load queries
queries = {}

for split in ["train", "dev"]:
    with open(BASE / f"examples_{split}.jsonl", encoding="utf-8-sig") as f:
        for line in f:
            x = json.loads(line)
            queries[x["id"]] = x["query"]

# Load qrels
qrels = defaultdict(dict)

for split in ["train", "dev"]:
    with open(BASE / f"qrels_{split}.txt", encoding="utf-8") as f:
        for line in f:
            qid, _, docid, rel = line.split()
            qrels[qid][docid] = int(rel)

# Load document contents
docs = {}

with open(BASE / "documents.jsonl", encoding="utf-8-sig") as f:
    for line in f:
        x = json.loads(line)
        docs[x["id"]] = x["content"]

def load_run(path):
    result = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            qid, _, docid, rank, score, _ = line.split()
            result[qid].append((int(rank), docid, float(score)))
    return result

full = load_run(FULL / "run_1a_train.trec")
full.update(load_run(FULL / "run_1a_dev.trec"))

chunk = load_run(CHUNK / "run_1a_train.trec")
chunk.update(load_run(CHUNK / "run_1a_dev.trec"))

for qid in TARGETS:
    print("\n" + "=" * 80)
    print("QUERY:", qid)
    print("=" * 80)

    print("\nQUERY TEXT:")
    print(queries.get(qid, "NOT FOUND"))

    print("\nRELEVANT DOCUMENTS:")
    for docid, rel in qrels[qid].items():
        if rel > 0:
            content = docs.get(docid, "")
            print(f"\nID: {docid} | Relevance: {rel}")
            print("Length:", len(content))
            print("Content:", content[:1200].replace("\n", " "))

    for name, runs in [("FULL", full), ("CHUNKED", chunk)]:
        print(f"\n===== {name} TOP 10 =====")

        for rank, docid, score in runs.get(qid, [])[:10]:
            content = docs.get(docid, "")
            print(
                f"\nRank {rank} | Score {score:.4f} | "
                f"{docid} | Length {len(content)}"
            )
            print(content[:350].replace("\n", " "))

        print("\nRelevant documents found:")
        for rank, docid, score in runs.get(qid, []):
            if qrels[qid].get(docid, 0) > 0:
                print(f"Rank {rank}: {docid} | Score {score:.4f}")

print("\nINSPECTION COMPLETED")
