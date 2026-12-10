import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


parser = argparse.ArgumentParser()
parser.add_argument("--domain", default="iota")
parser.add_argument("--batch-size", type=int, default=4)
parser.add_argument("--chunk-size", type=int, default=400)
parser.add_argument("--overlap", type=int, default=64)
parser.add_argument("--max-length", type=int, default=512)
parser.add_argument("--max-doc-tokens", type=int, default=8192)
parser.add_argument("--top-k", type=int, default=100)
parser.add_argument("--output", default="")
args = parser.parse_args()

assert args.chunk_size <= args.max_length - 2
assert 0 <= args.overlap < args.chunk_size
assert args.max_doc_tokens >= args.chunk_size

ROOT = Path("/workspace")
MODEL_PATH = ROOT / "models/ReasonIR-8B"
DATA = ROOT / "data/track1_tempo" / args.domain

if args.output:
    OUT = ROOT / args.output
else:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    OUT = ROOT / "results" / f"{args.domain}_chunked_{timestamp}"

OUT.mkdir(parents=True, exist_ok=False)

start = time.time()


def read_jsonl(path):
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_run(path, query_ids, doc_ids, scores):
    with open(path, "w", encoding="utf-8") as f:
        for qid, row in zip(query_ids, scores):
            indices = sorted(
                range(len(doc_ids)),
                key=lambda i: (-float(row[i]), doc_ids[i])
            )[:args.top_k]

            for rank, idx in enumerate(indices, 1):
                f.write(
                    f"{qid} Q0 {doc_ids[idx]} "
                    f"{rank} {float(row[idx]):.10f} reasonir8b_chunked\n"
                )


print("=" * 65)
print("ReasonIR-8B CHUNKED RETRIEVAL")
print("=" * 65)

print("GPU:", torch.cuda.get_device_name(0))
print("Domain:", args.domain)
print("Chunk size:", args.chunk_size)
print("Overlap:", args.overlap)
print("Max document tokens:", args.max_doc_tokens)
print("Batch size:", args.batch_size)

documents = read_jsonl(DATA / "documents.jsonl")

doc_ids = [x["id"] for x in documents]
doc_texts = [x["content"] for x in documents]

assert len(doc_ids) == len(set(doc_ids))

print("Documents:", len(documents))

print("\nLoading ReasonIR-8B...")

model = SentenceTransformer(
    str(MODEL_PATH),
    trust_remote_code=True,
    device="cuda",
    model_kwargs={"torch_dtype": torch.bfloat16}
)

model.set_pooling_include_prompt(False)
model.max_seq_length = args.max_length
model.eval()

tokenizer = model.tokenizer

print("Model loaded successfully!")
print("Model dtype:", next(model.parameters()).dtype)

# --------------------------------------------------
# 1. Encode queries
# --------------------------------------------------

query_data = {}

for split in ["train", "dev"]:
    examples = read_jsonl(DATA / f"examples_{split}.jsonl")

    query_ids = [x["id"] for x in examples]
    queries = [x["query"] for x in examples]

    with torch.inference_mode():
        embeddings = model.encode(
            queries,
            batch_size=args.batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True
        )

    query_data[split] = (
        query_ids,
        np.asarray(embeddings, dtype=np.float32)
    )

print("\nQueries encoded successfully!")

# --------------------------------------------------
# 2. Chunk documents
# --------------------------------------------------

print("\nChunking documents...")

stride = args.chunk_size - args.overlap

doc_scores = {
    split: np.full(
        (len(query_data[split][0]), len(documents)),
        -np.inf,
        dtype=np.float32
    )
    for split in ["train", "dev"]
}

chunk_batch = []
chunk_doc_indices = []

total_chunks = 0
truncated_docs = 0
truncated_tokens = 0
empty_docs = 0
processed_tokens = 0


def encode_batch():
    global total_chunks

    if not chunk_batch:
        return

    with torch.inference_mode():
        embeddings = model.encode(
            chunk_batch,
            batch_size=args.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        )

    embeddings = np.asarray(embeddings, dtype=np.float32)

    doc_indices = np.asarray(
        chunk_doc_indices, dtype=np.int64
    )

    for split in ["train", "dev"]:
        query_embeddings = query_data[split][1]

        scores = query_embeddings @ embeddings.T

        q_indices = np.arange(
            len(query_embeddings)
        )[:, None]

        d_indices = doc_indices[None, :]

        np.maximum.at(
            doc_scores[split],
            (q_indices, d_indices),
            scores
        )

    total_chunks += len(chunk_batch)
    chunk_batch.clear()
    chunk_doc_indices.clear()


for doc_index, content in enumerate(doc_texts):

    if not content or not content.strip():
        empty_docs += 1
        content = " "

    token_ids = tokenizer.encode(
        content,
        add_special_tokens=False
    )

    original_length = len(token_ids)

    if original_length > args.max_doc_tokens:
        truncated_docs += 1
        truncated_tokens += original_length - args.max_doc_tokens
        token_ids = token_ids[:args.max_doc_tokens]

    processed_tokens += len(token_ids)

    # Ensure even an empty document has one chunk
    if not token_ids:
        token_ids = tokenizer.encode(
            " ",
            add_special_tokens=False
        )

    for start_idx in range(0, len(token_ids), stride):

        chunk_ids = token_ids[
            start_idx:start_idx + args.chunk_size
        ]

        if not chunk_ids:
            break

        chunk_text = tokenizer.decode(
            chunk_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )

        chunk_batch.append(chunk_text)
        chunk_doc_indices.append(doc_index)

        if len(chunk_batch) >= args.batch_size * 8:
            encode_batch()

        if start_idx + args.chunk_size >= len(token_ids):
            break

    if (doc_index + 1) % 500 == 0:
        print(
            f"Processed documents: {doc_index + 1}/{len(documents)}"
        )

encode_batch()

print("\nChunking and encoding completed!")
print("Total chunks:", total_chunks)
print("Processed tokens:", processed_tokens)
print("Truncated documents:", truncated_docs)
print("Truncated tokens:", truncated_tokens)
print("Empty documents:", empty_docs)

# --------------------------------------------------
# 3. Save retrieval results
# --------------------------------------------------

for split in ["train", "dev"]:

    query_ids = query_data[split][0]
    scores = doc_scores[split]

    assert np.isfinite(scores).all()

    output = OUT / f"run_1a_{split}.trec"

    write_run(output, query_ids, doc_ids, scores)

    print(f"\n{split.upper()} retrieval saved:")
    print(output)

# --------------------------------------------------
# 4. Save metadata
# --------------------------------------------------

metadata = {
    "method": "ReasonIR-8B Chunked Retrieval",
    "model_revision": "c3d0690370ff4a8c3d3882d8dfa85c43650034fa",
    "domain": args.domain,
    "documents": len(documents),
    "chunk_size": args.chunk_size,
    "overlap": args.overlap,
    "max_length": args.max_length,
    "max_doc_tokens": args.max_doc_tokens,
    "total_chunks": total_chunks,
    "processed_tokens": processed_tokens,
    "truncated_documents": truncated_docs,
    "truncated_tokens": truncated_tokens,
    "empty_documents": empty_docs,
    "batch_size": args.batch_size,
    "top_k": args.top_k,
    "aggregation": "maximum chunk similarity per document",
    "similarity": "cosine",
    "dtype": str(next(model.parameters()).dtype),
    "elapsed_seconds": round(time.time() - start, 2)
}

with open(OUT / "metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print("\n" + "=" * 65)
print("CHUNKED RETRIEVAL COMPLETED!")
print("Output directory:", OUT)
print("Total seconds:", metadata["elapsed_seconds"])
print("=" * 65)
