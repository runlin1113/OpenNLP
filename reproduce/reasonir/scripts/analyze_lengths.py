import json
from pathlib import Path
from transformers import AutoTokenizer

root = Path("/workspace")
data = root / "data/track1_tempo/iota"

tokenizer = AutoTokenizer.from_pretrained(
    str(root / "models/ReasonIR-8B"),
    trust_remote_code=True
)

def analyze(name, field):
    lengths = []

    with open(data / name, encoding="utf-8-sig") as f:
        for line in f:
            obj = json.loads(line)
            text = obj[field]
            lengths.append(
                len(tokenizer.encode(text, add_special_tokens=True))
            )

    lengths.sort()

    def percentile(p):
        return lengths[min(int((len(lengths)-1)*p), len(lengths)-1)]

    print(f"\n{name}")
    print("数量:", len(lengths))
    print("平均长度:", round(sum(lengths)/len(lengths), 1))
    print("P50:", percentile(0.50))
    print("P90:", percentile(0.90))
    print("P95:", percentile(0.95))
    print("P99:", percentile(0.99))
    print("最大长度:", max(lengths))

analyze("documents.jsonl", "content")
analyze("examples_train.jsonl", "query")
analyze("examples_dev.jsonl", "query")
