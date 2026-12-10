import json
from pathlib import Path
from transformers import AutoTokenizer

root = Path("/workspace")
data = root / "data/track1_tempo/iota/documents.jsonl"

tokenizer = AutoTokenizer.from_pretrained(
    str(root / "models/ReasonIR-8B"),
    trust_remote_code=True
)

records = []
bins = {
    "<=512": 0,
    "513-1024": 0,
    "1025-2048": 0,
    "2049-4096": 0,
    ">4096": 0
}

with open(data, encoding="utf-8-sig") as f:
    for line in f:
        obj = json.loads(line)
        content = obj["content"]
        length = len(tokenizer.encode(content))

        records.append({
            "id": obj.get("id"),
            "length": length,
            "content": content
        })

        if length <= 512:
            bins["<=512"] += 1
        elif length <= 1024:
            bins["513-1024"] += 1
        elif length <= 2048:
            bins["1025-2048"] += 1
        elif length <= 4096:
            bins["2049-4096"] += 1
        else:
            bins[">4096"] += 1

print("\n===== 文档长度分布 =====")
for name, count in bins.items():
    print(f"{name}: {count} ({count/len(records)*100:.2f}%)")

print("\n===== 最长10篇文档 =====")

for item in sorted(records, key=lambda x: x["length"], reverse=True)[:10]:
    print("\n" + "=" * 60)
    print("ID:", item["id"])
    print("Token:", item["length"])
    print("开头:", item["content"][:500])
    print("结尾:", item["content"][-300:])
