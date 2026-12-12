#!/usr/bin/env bash
# 组件级消融：IDF 加权平均池化（唯一改变因素 = 文档池化方式）
#
# 与 run_all_glove.sh 的主档完全一致，仅 --pooling idf；查询侧仍为平均池化，
# 与组员 B 的 idf_weighted_document_pass 公式一致：
#   idf(t) = ln((N+1)/(df(t)+1)) + 1
#   doc_vec = sum(count(t)*idf(t)*E[t]) / sum(count(t)*idf(t))
#
# 用法（Git Bash，先 cd 到脚本目录）：
#   PY="<numpy python>" PY_EVAL="<pytrec_eval python>" B="<工作区绝对路径>" \
#     JOBS=4 bash run_idf_ablation.sh
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python}"
PY_EVAL="${PY_EVAL:-python}"
B="${B:-C:/Users/shirako/WorkBuddy/2026-12-10-10-39-07}"
DATA="${DATA:-$B/reteco_data}"
GLOVE="${GLOVE:-$B/glove_data/glove.6B.100d.txt.gz}"
OUT="${OUT:-$B/runs_merged_b_idf}"
CACHE="${CACHE:-$B/glove_cache_merged}"
STARTER="${STARTER:-$B/RETECO_starter/starter_kit/score_runs.py}"
JOBS="${JOBS:-4}"
DOMAINS="bitcoin cardano economics genealogy history hsm iota law monero politics quant travel workplace"

mkdir -p "$OUT" "$OUT/scores" "$CACHE"
echo "[config] PY=$PY DATA=$DATA GLOVE=$GLOVE OUT=$OUT JOBS=$JOBS"

pids=()
for d in $DOMAINS; do
  "$PY" "$HERE/glove_retrieval.py" --glove "$GLOVE" --data "$DATA" \
    --out "$OUT/deep_idf" --split dev --domains "$d" --pooling idf \
    --cache-dir "$CACHE" --no-hash \
    --manifest "$OUT/deep_idf/manifest_${d}_dev.json" \
    > "$OUT/deep_idf/log_${d}_dev.txt" 2>&1 &
  pids+=("$!")
  if [ "${#pids[@]}" -ge "$JOBS" ]; then
    wait "${pids[@]}" || { echo "FAILED batch"; exit 1; }
    pids=()
  fi
done
if [ "${#pids[@]}" -gt 0 ]; then
  wait "${pids[@]}" || { echo "FAILED batch"; exit 1; }
fi
for d in $DOMAINS; do
  f="$OUT/deep_idf/track1_tempo/$d/run_1a_dev.trec"
  [ -s "$f" ] || { echo "MISSING run: $f"; tail -20 "$OUT/deep_idf/log_${d}_dev.txt"; exit 1; }
  printf "  %-12s %s lines\n" "$d" "$(wc -l < "$f")"
done

echo "[2/3] top-100 main runs + format check"
"$PY" "$HERE/make_top100.py" --src "$OUT/deep_idf" --dst "$OUT/top100_idf" \
  --split dev --report "$OUT/format_top100_idf.json" || exit 1

echo "[3/3] dual-protocol scoring"
"$PY" "$HERE/score_file_rank.py" --data "$DATA" --runs "$OUT/top100_idf" \
  --split dev --json-out "$OUT/scores/file_rank_idf_dev.json" \
  --md-out "$OUT/scores/file_rank_idf_dev.md" || exit 1
if [ -f "$STARTER" ]; then
  "$PY_EVAL" "$STARTER" --data "$DATA" --runs "$OUT/top100_idf" \
    --subtrack 1a --split dev > "$OUT/scores/official_idf_dev.json" || exit 1
else
  echo "WARN: $STARTER not found, skip official scorer"
fi

echo "IDF ABLATION DONE. Results in $OUT"
