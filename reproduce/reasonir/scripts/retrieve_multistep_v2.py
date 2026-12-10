import json
import time
from pathlib import Path
from datetime import datetime

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path("/workspace")
DATA = ROOT / "data/track1_tempo/iota"
FULL = ROOT / "results/iota_full_20261127_160353"
MODEL_PATH = ROOT / "models/ReasonIR-8B"

OUT = ROOT / "results/iota_multistep_20261128_v2"
OUT.mkdir(parents=True, exist_ok=False)

BATCH_SIZE = 4
TOP_K = 100

start = time.time()

def read_jsonl(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]

print("=" * 65)
print("ReasonIR-8B MULTI-STEP RETRIEVAL")
print("=" * 65)

print("GPU:", torch.cuda.get_device_name(0))

# --------------------------------------------------
# 1. Load existing document embeddings
# --------------------------------------------------

print("\nLoading existing document embeddings...")

doc_embeddings = np.load(
    FULL / "document_embeddings.npy",
    mmap_mode="r"
)

with open(FULL / "document_ids.json", encoding="utf-8") as f:
    doc_ids = json.load(f)

assert len(doc_ids) == doc_embeddings.shape[0]
assert len(doc_ids) == len(set(doc_ids))

print("Documents:", len(doc_ids))
print("Embedding shape:", doc_embeddings.shape)

# --------------------------------------------------
# 2. Load model
# --------------------------------------------------

print("\nLoading ReasonIR-8B...")

model = SentenceTransformer(
    str(MODEL_PATH),
    trust_remote_code=True,
    device="cuda",
    model_kwargs={"torch_dtype": torch.bfloat16}
)

model.set_pooling_include_prompt(False)
model.max_seq_length = 512
model.eval()

print("Model loaded successfully!")

# --------------------------------------------------
# 3. Multi-step retrieval
# --------------------------------------------------

all_metadata = {}

for split in ["train", "dev"]:

    print(f"\n===== {split.upper()} MULTI-STEP RETRIEVAL =====")

    records = read_jsonl(DATA / f"steps_{split}.jsonl")

    query_ids = []
    step_texts = []
    step_owners = []
    step_gold = []

    for record in records:

        qid = record["id"]

        for step in record["steps"]:

            query_ids.append(qid)
            step_texts.append(record["query"] + "\n" + step["step_instruction"])
            step_owners.append(step["step"])
            step_gold.append(step["gold_ids"])

    print("Queries:", len(records))
    print("Total steps:", len(step_texts))

    # Encode only new step instructions
    with torch.inference_mode():
        embeddings = model.encode(
            step_texts,
            batch_size=BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True
        )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    assert np.isfinite(embeddings).all()

    # --------------------------------------------------
    # Max-score aggregation
    # --------------------------------------------------

    query_scores = {
        record["id"]: np.full(
            len(doc_ids), -np.inf, dtype=np.float32
        )
        for record in records
    }

    step_details = []

    for i, qid in enumerate(query_ids):

        scores = embeddings[i] @ doc_embeddings.T

        np.maximum(
            query_scores[qid],
            scores,
            out=query_scores[qid]
        )

        top_indices = np.argsort(-scores)[:TOP_K]

        step_details.append({
            "query_id": qid,
            "step": step_owners[i],
            "instruction": step_texts[i],
            "gold_ids": step_gold[i],
            "top_results": [
                {
                    "doc_id": doc_ids[int(idx)],
                    "score": float(scores[idx]),
                    "rank": rank + 1
                }
                for rank, idx in enumerate(top_indices)
            ]
        })

    # --------------------------------------------------
    # Save aggregated TREC run
    # --------------------------------------------------

    run_path = OUT / f"run_1a_{split}.trec"

    with open(run_path, "w", encoding="utf-8") as f:

        for qid in query_scores:

            scores = query_scores[qid]

            indices = sorted(
                range(len(doc_ids)),
                key=lambda i: (-float(scores[i]), doc_ids[i])
            )[:TOP_K]

            for rank, idx in enumerate(indices, 1):

                f.write(
                    f"{qid} Q0 {doc_ids[idx]} "
                    f"{rank} {float(scores[idx]):.10f} "
                    f"reasonir8b_multistep\n"
                )

    # Save individual step retrieval results
    with open(
        OUT / f"step_details_{split}.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            step_details,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("Run saved:", run_path)
    print("Step details saved.")

    all_metadata[split] = {
        "queries": len(records),
        "steps": len(step_texts)
    }

# --------------------------------------------------
# 4. Save metadata
# --------------------------------------------------

metadata = {
    "method": "ReasonIR-8B Multi-Step Retrieval V2 (Query + Step)",
    "model_revision": "c3d0690370ff4a8c3d3882d8dfa85c43650034fa",
    "domain": "iota",
    "document_embeddings": str(FULL / "document_embeddings.npy"),
    "aggregation": "max_similarity",
    "batch_size": BATCH_SIZE,
    "max_length": 512,
    "top_k": TOP_K,
    "normalize_embeddings": True,
    "similarity": "cosine",
    "splits": all_metadata,
    "elapsed_seconds": round(time.time() - start, 2)
}

with open(OUT / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\n" + "=" * 65)
print("MULTI-STEP RETRIEVAL COMPLETED!")
print("Output:", OUT)
print("Total seconds:", metadata["elapsed_seconds"])
print("=" * 65)
