import json
import subprocess
import math
from pathlib import Path
from collections import defaultdict

repo = Path.home()/"projects/OpenNLP"
root = Path("unlabeled_drill")
rev = "5fb710288e24951f399ef7b86dc344110faf3131"
base = "results/reasonir/supplement_20261210/dev_q512_d512"

domains = (
    "bitcoin cardano economics genealogy history hsm "
    "iota law monero politics quant travel workplace"
).split()

def parse(text):
    data = defaultdict(list)
    for line in text.splitlines():
        if not line.strip():
            continue
        qid, _, docid, rank, score, tag = line.split()
        assert math.isfinite(float(score))
        data[qid].append((int(rank), docid, float(score)))

    for qid in data:
        data[qid].sort()
        assert len(data[qid]) == 100
        assert [x[0] for x in data[qid]] == list(range(1,101))
        assert len({x[1] for x in data[qid]}) == 100
    return data

summary = []
differences = []

total_q = 0
total_rows = 0
same_rank = 0
same_set = 0
same_score = 0
same_query = 0
max_diff = 0.0

for domain in domains:
    rel = f"{base}/{domain}/run_1a_dev.trec"

    old_text = subprocess.check_output(
        ["git","-C",str(repo),"show",f"{rev}:{rel}"],
        text=True
    )

    new_text = (
        root/"full"/domain/"run_new.trec"
    ).read_text()

    old = parse(old_text)
    new = parse(new_text)

    assert set(old)==set(new), f"Query mismatch: {domain}"

    rank_ok = 0
    set_ok = 0
    score_ok = 0
    query_ok = 0
    local_max = 0.0

    for qid in old:
        a,b = old[qid],new[qid]

        ad = [x[1] for x in a]
        bd = [x[1] for x in b]

        if set(ad)==set(bd):
            set_ok += 1

        if a==b:
            query_ok += 1

        for x,y in zip(a,b):
            if x[1]==y[1]:
                rank_ok += 1

            delta = abs(x[2]-y[2])
            local_max = max(local_max,delta)

            if x[2]==y[2]:
                score_ok += 1

            if x!=y:
                differences.append({
                    "domain":domain,
                    "qid":qid,
                    "rank":x[0],
                    "old_doc":x[1],
                    "new_doc":y[1],
                    "old_score":x[2],
                    "new_score":y[2]
                })

    rows = len(old)*100
    total_q += len(old)
    total_rows += rows
    same_rank += rank_ok
    same_set += set_ok
    same_score += score_ok
    same_query += query_ok
    max_diff = max(max_diff,local_max)

    summary.append({
        "domain":domain,
        "queries":len(old),
        "rows":rows,
        "identical_queries":query_ok,
        "identical_candidate_sets":set_ok,
        "same_rank_documents":rank_ok,
        "same_rank_scores":score_ok,
        "max_rank_score_difference":local_max
    })

    print(f"{domain:15s} "
          f"Rank={rank_ok}/{rows} "
          f"Score={score_ok}/{rows} "
          f"Set={set_ok}/{len(old)}")

assert total_q==519
assert total_rows==51900

report = {
    "reference_commit":rev,
    "reference_config":"dev_q512_d512",
    "domains":len(domains),
    "queries":total_q,
    "rows":total_rows,
    "identical_queries":same_query,
    "identical_candidate_sets":same_set,
    "same_rank_documents":same_rank,
    "same_rank_scores":same_score,
    "max_rank_score_difference":max_diff,
    "differences":len(differences),
    "status":"PASS" if not differences else "REVIEW",
    "domain_results":summary
}

out = root/"validation"

(out/"history_comparison.json").write_text(
    json.dumps(report,indent=2)
)

(out/"history_differences.json").write_text(
    json.dumps(differences,indent=2)
)

print("="*65)
print("DOMAINS:",len(domains))
print("QUERIES:",total_q)
print("ROWS:",total_rows)
print("Identical queries:",same_query,"/",total_q)
print("Identical candidate sets:",same_set,"/",total_q)
print("Identical rank documents:",same_rank,"/",total_rows)
print("Identical rank scores:",same_score,"/",total_rows)
print("Maximum score difference:",max_diff)
print("Differences:",len(differences))
print("RESULT:",report["status"])
