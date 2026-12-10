import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


parser = argparse.ArgumentParser()
parser.add_argument("--domain", default="iota")
parser.add_argument("--batch-size", type=int, default=4)
parser.add_argument("--max-length", type=int, default=512)
parser.add_argument("--limit", type=int, default=0)
parser.add_argument("--top-k", type=int, default=100)
parser.add_argument("--output", required=True)
args = parser.parse_args()

ROOT = Path("/workspace")
MODEL = ROOT / "models/ReasonIR-8B"
DATA = ROOT / "data/track1_tempo" / args.domain
OUT = ROOT / args.output

OUT.mkdir(parents=True, exist_ok=False)

start = time.time()


def read_jsonl(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


print("=" * 60)
print("ReasonIR-8B RETECO Retrieval")
print("=" * 60)

print("GPU:", torch.cuda.get_device_name(0))
print("Domain:", args.domain)
print("Batch size:", args.batch_size)
print("Max length:", args.max_length)

documents = read_jsonl(DATA / "documents.jsonl")

if args.limit > 0:
    documents = documents[:args.limit]

doc_ids = [x["id"] for x in documents]
doc_texts = [x["content"] for x in documents]

assert len(doc_ids) == len(set(doc_ids))

print("Documents:", len(documents))

print("\nLoading ReasonIR-8B...")

model = SentenceTransformer(
    str(MODEL),
    trust_remote_code=True,
    device="cuda",
    model_kwargs={"torch_dtype": torch.bfloat16}
)

model.set_pooling_include_prompt(False)
model.max_seq_length = args.max_length
model.eval()

print("Model dtype:", next(model.parameters()).dtype)
print("Model loaded successfully!")

print("\nEncoding documents...")

doc_start = time.time()

with torch.inference_mode():
    doc_embeddings = model.encode(
        doc_texts,
        batch_size=args.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True
    )

doc_embeddings = np.asarray(
    doc_embeddings, dtype=np.float32
)

assert np.isfinite(doc_embeddings).all()

np.save(OUT / "document_embeddings.npy", doc_embeddings)

with open(OUT / "document_ids.json", "w") as f:
    json.dump(doc_ids, f)

print("Document embeddings:", doc_embeddings.shape)
print("Encoding seconds:", round(time.time() - doc_start, 2))

for split in ["train", "dev"]:

    print(f"\n===== {split.upper()} RETRIEVAL =====")

    examples = read_jsonl(
        DATA / f"examples_{split}.jsonl"
    )

    query_ids = [x["id"] for x in examples]
    queries = [x["query"] for x in examples]

    with torch.inference_mode():
        query_embeddings = model.encode(
            queries,
            batch_size=args.batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True
        )

    query_embeddings = np.asarray(
        query_embeddings, dtype=np.float32
    )

    scores = query_embeddings @ doc_embeddings.T

    assert np.isfinite(scores).all()

    output = OUT / f"run_1a_{split}.trec"

    with open(output, "w", encoding="utf-8") as f:

        for qid, row in zip(query_ids, scores):

            indices = sorted(
                range(len(doc_ids)),
                key=lambda i: (-float(row[i]), doc_ids[i])
            )[:args.top_k]

            for rank, idx in enumerate(indices, 1):

                score = float(row[idx])

                f.write(
                    f"{qid} Q0 {doc_ids[idx]} "
                    f"{rank} {score:.10f} reasonir8b\n"
                )

    print("Queries:", len(queries))
    print("Run saved:", output)

metadata = {
    "method": "ReasonIR-8B",
    "model_revision": "c3d0690370ff4a8c3d3882d8dfa85c43650034fa",
    "domain": args.domain,
    "documents": len(documents),
    "full_corpus": args.limit == 0,
    "batch_size": args.batch_size,
    "max_length": args.max_length,
    "top_k": args.top_k,
    "dtype": str(next(model.parameters()).dtype),
    "normalize_embeddings": True,
    "similarity": "cosine",
    "tie_break": "docid ascending",
    "elapsed_seconds": round(time.time() - start, 2)
}

with open(OUT / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\nTotal seconds:", metadata["elapsed_seconds"])
print("RETRIEVAL COMPLETED!")
