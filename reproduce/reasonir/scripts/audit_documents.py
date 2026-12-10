import json
from pathlib import Path
from collections import Counter

p = Path("data/track1_tempo/iota")

docs = []
with open(p / "documents.jsonl", encoding="utf-8-sig") as f:
    for line in f:
        if line.strip():
            docs.append(json.loads(line))

print("=" * 60)
print("IOTA Document Quality Audit")
print("=" * 60)

ids = [x["id"] for x in docs]
print("Total documents:", len(docs))
print("Unique IDs:", len(set(ids)))
print("Duplicate IDs:", len(ids) - len(set(ids)))

lengths = [(x["id"], len(x["content"]), x["content"]) for x in docs]

for threshold in [512, 1024, 2048, 4096, 8192, 32768]:
    count = sum(n > threshold for _, n, _ in lengths)
    print(f"Characters > {threshold}: {count}")

print("\n===== Longest 15 documents =====")

for doc_id, n, content in sorted(
    lengths, key=lambda x: x[1], reverse=True
)[:15]:
    print("\nID:", doc_id)
    print("Characters:", n)
    print("Unique words:", len(set(content.split())))
    print("Preview:", content[:250].replace("\n", " "))

print("\n===== Duplicate map =====")

with open(p / "duplicate_map.json", encoding="utf-8-sig") as f:
    duplicate_map = json.load(f)

print("Duplicate map type:", type(duplicate_map).__name__)

if isinstance(duplicate_map, dict):
    print("Top-level keys:", list(duplicate_map.keys())[:10])
    print("Total entries:", len(duplicate_map))
