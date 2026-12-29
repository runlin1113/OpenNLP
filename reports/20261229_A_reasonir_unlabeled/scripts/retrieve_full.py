import json
import time
import hashlib
import numpy as np
import torch
from pathlib import Path
from sentence_transformers import SentenceTransformer

start = time.perf_counter()

root = Path("/output")
cache = Path("/cache")

domains = (
    "bitcoin cardano economics genealogy history hsm "
    "iota law monero politics quant travel workplace"
).split()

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

assert model.get_sentence_embedding_dimension()==4096
assert model.default_prompt_name is None

loaded = time.perf_counter()

print(f"Model loaded: {loaded-start:.2f}s")

reports = []
total_queries = 0
total_rows = 0
total_docs = 0

for domain in domains:
    t = time.perf_counter()

    folder = root/domain

    print(f"\n===== {domain} =====")

    queries = [
        json.loads(x)
        for x in (folder/"examples_new.jsonl").read_text().splitlines()
        if x.strip()
    ]

    assert all(set(q)=={"id","query"} for q in queries)
    assert len(queries)==len({q["id"] for q in queries})

    arr = np.load(
        cache/domain/"document_embeddings.npy",
        mmap_mode="r"
    )

    ids = np.asarray(
        json.loads(
            (cache/domain/"document_ids.json").read_text()
        ),dtype=str
    )

    assert arr.shape==(len(ids),4096)
    assert len(set(ids))==len(ids)
    assert len(ids)>=100

    print("Documents:",len(ids))
    print("Queries:",len(queries))

    rows = []

    for i,q in enumerate(queries,1):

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

        assert len(set(ids[order]))==100

        for rank,j in enumerate(order,1):
            rows.append(
                f'{q["id"]} Q0 {ids[j]} {rank} '
                f'{scores[j]:.10f} ReasonIR_unlabeled\n'
            )

        if i%10==0 or i==len(queries):
            print(f"Progress: {i}/{len(queries)}")

    assert len(rows)==len(queries)*100

    run = folder/"run_new.trec"
    run.write_text("".join(rows))

    elapsed = time.perf_counter()-t

    entry = {
        "domain":domain,
        "documents":len(ids),
        "queries":len(queries),
        "rows":len(rows),
        "seconds":round(elapsed,3),
        "sha256":hashlib.sha256(run.read_bytes()).hexdigest(),
        "status":"PASS"
    }

    reports.append(entry)

    (folder/"runtime.json").write_text(
        json.dumps(entry,indent=2)
    )

    total_queries += len(queries)
    total_rows += len(rows)
    total_docs += len(ids)

    print(f"PASS: {len(rows)} rows, {elapsed:.2f}s")

    del arr,ids

assert total_queries==519
assert total_rows==51900
assert total_docs==1167159

report = {
    "backend":"ReasonIR-8B",
    "domains":len(domains),
    "documents":total_docs,
    "queries":total_queries,
    "rows":total_rows,
    "top_k":100,
    "query_max_length":512,
    "document_max_length":512,
    "document_cache_reused":True,
    "query_cache_reused":False,
    "qrels_used":False,
    "model_loading_seconds":round(loaded-start,3),
    "retrieval_seconds":round(time.perf_counter()-loaded,3),
    "total_seconds":round(time.perf_counter()-start,3),
    "peak_gpu_allocated_gib":round(
        torch.cuda.max_memory_allocated()/1024**3,3
    ),
    "status":"PASS",
    "domain_results":reports
}

(root/"runtime.json").write_text(
    json.dumps(report,indent=2)
)

print("\n"+"="*60)
print("DOMAINS:",len(domains))
print("DOCUMENTS:",total_docs)
print("QUERIES:",total_queries)
print("ROWS:",total_rows)
print("TOTAL SECONDS:",report["total_seconds"])
print("PEAK GPU GiB:",report["peak_gpu_allocated_gib"])
print("RESULT: PASS")
