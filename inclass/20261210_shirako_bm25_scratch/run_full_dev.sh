#!/usr/bin/env bash
# 在真实 RETECO v1.1 dev 上跑全 13 域「从零 BM25」，并用官方 scorer 出权威分数。
#
# 用法（Git Bash，先 cd 到本脚本所在目录或任意位置均可）：
#   PY_EVAL="<装了 pytrec_eval 的 python 可执行文件路径>" bash run_full_dev.sh
#   （不设置 PY_EVAL 时默认用当前 PATH 里的 python，需自行确保已装 pytrec_eval）
# PY     : 跑 run_bm25.py 的解释器（标准库即可）
# PY_EVAL: 跑官方 score_runs.py / evaluate.py 的解释器（需装 pytrec_eval）
#
# 说明：全部用相对路径，避免 Git Bash 的 /c/... 路径被 Windows 原生 Python 误读。
# 已存在且非空的 run 文件会跳过，可断点续跑。
set -u
cd "$(dirname "$0")" || exit 1
PY="${PY:-python}"
PY_EVAL="${PY_EVAL:-$PY}"
DATA="../reteco_data"
RUNS="../my_runs_dev"
SCORER="../RETECO_starter/starter_kit/score_runs.py"
RESULTS="results"
DOMAINS="bitcoin cardano economics genealogy history hsm iota law monero politics quant travel workplace"
mkdir -p "$RESULTS"

echo "[1/3] from-scratch BM25, 13 domains (one process per domain)"
for d in $DOMAINS; do
  run_file="$RUNS/track1_tempo/$d/run_1a_dev.trec"
  if [ -s "$run_file" ]; then
    printf "  %-12s SKIP (run already exists)\n" "$d"
    continue
  fi
  printf "  %-12s " "$d"
  "$PY" run_bm25.py --data "$DATA" --out "$RUNS" --split dev \
    --domains "$d" --no-hash \
    --manifest "$RUNS/manifest_${d}_dev.json" 2>&1 \
    | grep -E "^\[done\]" || { echo "FAILED $d"; exit 1; }
done

echo "[2/3] official score_runs.py (authoritative)"
"$PY_EVAL" "$SCORER" --data "$DATA" --runs "$RUNS" --subtrack 1a --split dev \
  > "$RESULTS/20261210_shirako_official_score_dev.json" || { echo "scorer failed"; exit 1; }

echo "[3/3] cross-check with local evaluate.py"
"$PY_EVAL" evaluate.py --data "$DATA" --runs "$RUNS" \
  --subtrack 1a --split dev --official-score-runs "$SCORER" \
  --json-out "$RESULTS/20261210_shirako_crosscheck_dev.json" \
  --md-out "$RESULTS/20261210_shirako_score_dev.md" \
  > "$RESULTS/20261210_shirako_crosscheck_stdout.json" || { echo "crosscheck failed"; exit 1; }

"$PY" -c "
import json
d = json.load(open('results/20261210_shirako_official_score_dev.json', encoding='utf-8'))
for k, v in sorted(d['per_domain'].items()):
    print('  {:12s} {:.4f}  topics={}'.format(k, v['ndcg_cut_10'], v['topics']))
print('  {:12s} {:.4f}'.format('MACRO', d['macro_ndcg_cut_10']))
"
echo "DONE"
