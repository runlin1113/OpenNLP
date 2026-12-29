import json
import time
import numpy as np
import torch
from pathlib import Path
from sentence_transformers import SentenceTransformer

start = time.perf_counter()

cache = Path("/cache")
out = Path("/output")

queries = [
    json.loads(x)
    for x in (out/"examples_new.jsonl").read_text().splitlines()
    if x.strip()
]

assert len(queries) == 3

print("Loading document embeddings...")

arr = np.load(
    cache/"document_embeddings.npy",
    mmap_mode="r"
)

ids = np.asarray(
    json.loads((cache/"document_ids.json").read_text()),
    dtype=str
)

assert arr.shape == (9680, 4096)
assert len(ids) == len(set(ids)) == 9680

print("Documents:", len(ids))
print("Loading ReasonIR-8B...")

model = SentenceTransformer(
    "/model",
    trust_remote_code=True,
    device="cuda",
    model_kwargs={"torch_dtype":torch.bfloat16}
)

model.set_pooling_include_prompt(False)
model.max_seq_length = 512
model.eval()

assert model.default_prompt_name is None
assert model.get_sentence_embedding_dimension() == 4096

loaded = time.perf_counter()

print("Model loaded.")
print("Encoding queries...")

rows = []

for q in queries:
    with torch.inference_mode():
        vec = model.encode(
            [q["query"]],
            batch_size=4,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False
        )[0]

    vec = np.asarray(vec,dtype=np.float32)
    scores = arr @ vec

    assert np.isfinite(scores).all()

    order = np.lexsort((ids,-scores))[:100]

    for rank,i in enumerate(order,1):
        rows.append(
            f'{q["id"]} Q0 {ids[i]} {rank} '
            f'{scores[i]:.10f} ReasonIR_unlabeled\n'
        )

    print(f'Query {q["id"]}: Top100 PASS')

assert len(rows) == 300

(out/"run_new.trec").write_text("".join(rows))

report = {
    "domain":"iota",
    "backend":"ReasonIR-8B",
    "queries":len(queries),
    "documents":len(ids),
    "rows":len(rows),
    "top_k":100,
    "query_max_length":512,
    "document_max_length":512,
    "document_cache_reused":True,
    "query_cache_reused":False,
    "qrels_used":False,
    "model_loading_and_setup_seconds":round(loaded-start,3),
    "retrieval_seconds":round(time.perf_counter()-loaded,3),
    "total_seconds":round(time.perf_counter()-start,3),
    "peak_gpu_allocated_gib":round(
        torch.cuda.max_memory_allocated()/1024**3,3
    )
}

(out/"runtime.json").write_text(
    json.dumps(report,indent=2)
)

print(json.dumps(report,indent=2))
print("RESULT: PASS")
