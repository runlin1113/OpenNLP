"""Reproduce the frozen MiniLM scores for a new split, offline."""
import gzip
import os
import json
import sys
import time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from .inputs import R, OUT, DOMAINS, inputs


def run(split):
    start = time.perf_counter()
    torch.manual_seed(20261221)
    snapshot = os.environ.get('RETECO_MINILM') or R / 'model_snapshot'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(snapshot, local_files_only=True).to(device).eval()
    OUT.mkdir(exist_ok=True, parents=True)
    tmp = OUT / f'{split}.ce.tmp'
    count = 0
    with torch.inference_mode(), gzip.open(tmp, 'wt', encoding='utf8') as f:
        for domain in DOMAINS:
            for q, query, ids, docs, _ in inputs(split, domain):
                for i in range(0, 100, 64):
                    chunk = [s[:2000] for s in docs[i:i+64]]
                    x = tok([query]*len(chunk), chunk, padding=True, truncation=True,
                            max_length=512, return_tensors='pt').to(device)
                    scores = model(**x).logits.flatten().cpu().tolist()
                    for j, score in enumerate(scores, i):
                        f.write(json.dumps(dict(domain=domain, qid=q, docid=ids[j],
                                                base_rank=j+1, ce_score=score), allow_nan=False)+'\n')
                        count += 1
            print(domain, count, round(time.perf_counter()-start, 2), flush=True)
    tmp.replace(OUT / f'{split}.ce.gz')
    stats = dict(pairs=count, seconds=time.perf_counter()-start, torch=torch.__version__, device=device,
                 peak_bytes=torch.cuda.max_memory_allocated() if device == 'cuda' else None)
    (OUT / f'{split}.neural.json').write_text(json.dumps(stats, indent=2))


if __name__ == '__main__':
    run(sys.argv[1])
