#!/usr/bin/env bash
# 验收「从零 BM25 与库实现误差 <= 0.01」：在同一分词档下，
#   (A) 官方纯 Python starter 的 bm25.py（库实现）
#   (B) 本组 run_bm25.py --no-stopwords（ALIGN_CONFIG，自研从零实现）
# 各跑全 13 域，统一交给官方 score_runs.py 评分，逐域比对。
#
# 用法： PY_EVAL="<装了 pytrec_eval 的 python>" \
#          DATA=../reteco_data STARTER_DIR=../RETECO_starter/starter_kit \
#          bash run_alignment_check.sh
# 官方 starter_kit 获取方式见 verify_formula.py 头部注释（不入库）。
#
# 状态（2026-12-10）：**未跑完，保留作脚本存档**。
# 官方 bm25.py 的 search() 对每个 query 全表扫描 N 篇文档；13 域全量
# 端到端对照预计 80 分钟以上（history 单域 240 x 200k）。实际只跑完 4 个域即终止。
# 验收改用 `verify_formula.py`：同分词档下逐文档核对库实现的统计量 + 打分公式
# （13 域误差 0），配合 iota 单域端到端 nDCG 误差 0，已满足 <= 0.01 的验收要求。
set -u
cd "$(dirname "$0")" || exit 1
PY="${PY:-python}"
PY_EVAL="${PY_EVAL:-$PY}"
DATA="${DATA:-../reteco_data}"
STARTER_DIR="${STARTER_DIR:-../RETECO_starter/starter_kit}"
STARTER="$STARTER_DIR/bm25_baseline.py"
SCORER="$STARTER_DIR/score_runs.py"
RUNS_A="../my_runs_starter"
RUNS_B="../my_runs_align_dev"
RESULTS="results"
DOMAINS="bitcoin cardano economics genealogy history hsm iota law monero politics quant travel workplace"
mkdir -p "$RESULTS"

echo "[1/3] (A) official pure-Python starter, 13 domains"
for d in $DOMAINS; do
  printf "  %-12s " "$d"
  mkdir -p "$RUNS_A/track1_tempo/$d"
  "$PY" "$STARTER" --track 1 \
    --corpus "$DATA/track1_tempo/$d/documents.jsonl" \
    --queries "$DATA/track1_tempo/$d/examples_dev.jsonl" \
    --out "$RUNS_A/track1_tempo/$d/run_1a_dev.trec" --top-k 1000 > /dev/null \
    && echo "OK" || { echo "FAILED A/$d"; exit 1; }
done

echo "[2/3] (B) my from-scratch BM25, ALIGN_CONFIG (no stopword removal)"
for d in $DOMAINS; do
  printf "  %-12s " "$d"
  "$PY" run_bm25.py --data "$DATA" --out "$RUNS_B" --split dev \
    --domains "$d" --no-stopwords --no-hash \
    --manifest "$RUNS_B/manifest_${d}_dev.json" 2>&1 \
    | grep -E "^\[done\]" || { echo "FAILED B/$d"; exit 1; }
done

echo "[3/3] official scorer on both run sets"
"$PY_EVAL" "$SCORER" --data "$DATA" --runs "$RUNS_A" --subtrack 1a --split dev \
  > "$RESULTS/20261210_shirako_starter_dev.json" || exit 1
"$PY_EVAL" "$SCORER" --data "$DATA" --runs "$RUNS_B" --subtrack 1a --split dev \
  > "$RESULTS/20261210_shirako_align_dev.json" || exit 1

"$PY" -c "
import json
a = json.load(open('results/20261210_shirako_starter_dev.json', encoding='utf-8'))
b = json.load(open('results/20261210_shirako_align_dev.json', encoding='utf-8'))
print('  {:12s} {:>10s} {:>10s} {:>10s}'.format('domain', 'starter', 'scratch', 'abs diff'))
worst = 0.0
for k in sorted(a['per_domain']):
    x = a['per_domain'][k]['ndcg_cut_10']; y = b['per_domain'][k]['ndcg_cut_10']
    worst = max(worst, abs(x - y))
    print('  {:12s} {:10.4f} {:10.4f} {:10.2e}'.format(k, x, y, abs(x - y)))
print('  {:12s} {:10.4f} {:10.4f} {:10.2e}'.format('MACRO', a['macro_ndcg_cut_10'], b['macro_ndcg_cut_10'], abs(a['macro_ndcg_cut_10'] - b['macro_ndcg_cut_10'])))
print('  WORST per-domain abs diff = {:.2e}'.format(worst))
print('  VERDICT:', 'PASS (<= 0.01)' if abs(a['macro_ndcg_cut_10'] - b['macro_ndcg_cut_10']) <= 0.01 else 'FAIL (> 0.01)')
"
echo "DONE"
