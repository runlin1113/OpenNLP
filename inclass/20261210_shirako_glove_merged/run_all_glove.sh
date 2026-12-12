#!/usr/bin/env bash
# 全量复现：组员 B 的 GloVe 平均池化稠密检索
#
# 产出（与组员 A 的目录/口径一一对应）：
#   <OUT>/deep_dev, deep_train, deep_ablation      top-1000 深候选（本地，不入库）
#   <OUT>/top100_dev, top100_train, top100_ablation  top-100 主 run（入库）
#   <OUT>/scores_*                                  组内 file_rank + 官方 scorer 结果
#
# 依赖：
#   * PY      : 装了 numpy + scipy 的 Python（文档向量化）
#   * PY_EVAL : 装了 pytrec_eval 的 Python（官方 starter_kit/score_runs.py）
#   * 数据    : RETECO v1.1，由 inclass A 目录的 download_corpus.sh 下载
#   * 词向量  : GloVe 6B 100d（word2vec text，.gz/.txt 均可），见 README 的下载命令
#   * 官方 scorer: RETECO starter_kit（不入库）
#
# 用法：
#   PY="<numpy python>" PY_EVAL="<pytrec_eval python>" \
#   DATA=../../reteco_data GLOVE=../../glove_data/glove.6B.100d.txt.gz \
#   STARTER=../../RETECO_starter/starter_kit/score_runs.py \
#   OUT=../../runs_glove CACHE=../../glove_cache JOBS=4 bash run_all_glove.sh
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PY:-python}"
PY_EVAL="${PY_EVAL:-python}"
DATA="${DATA:-$HERE/../../reteco_data}"
GLOVE="${GLOVE:-$HERE/../../glove_data/glove.6B.100d.txt.gz}"
OUT="${OUT:-$HERE/../../runs_glove}"
CACHE="${CACHE:-$HERE/../../glove_cache}"
STARTER="${STARTER:-$HERE/../../RETECO_starter/starter_kit/score_runs.py}"
JOBS="${JOBS:-4}"
DOMAINS="bitcoin cardano economics genealogy history hsm iota law monero politics quant travel workplace"

mkdir -p "$OUT" "$CACHE"
echo "[config] PY=$PY  DATA=$DATA  GLOVE=$GLOVE  JOBS=$JOBS"

# 并行跑若干域；缓存文件按「域名 + 配置指纹」区分，不同进程互不覆盖。
run_parallel() {
  local split="$1" extra="$2" sub="$3"; shift 3
  local pids=() d
  mkdir -p "$OUT/$sub"
  for d in "$@"; do
    "$PY" "$HERE/glove_retrieval.py" --glove "$GLOVE" --data "$DATA" \
      --out "$OUT/$sub" --split "$split" --domains "$d" \
      --cache-dir "$CACHE" $extra --no-hash \
      --manifest "$OUT/$sub/manifest_${d}_${split}.json" \
      > "$OUT/$sub/log_${d}_${split}.txt" 2>&1 &
    pids+=("$!")
    if [ "${#pids[@]}" -ge "$JOBS" ]; then
      wait "${pids[@]}" || { echo "FAILED batch ($split/$sub)"; exit 1; }
      pids=()
    fi
  done
  if [ "${#pids[@]}" -gt 0 ]; then
    wait "${pids[@]}" || { echo "FAILED batch ($split/$sub)"; exit 1; }
  fi
  for d in "$@"; do
    local f="$OUT/$sub/track1_tempo/$d/run_1a_${split}.trec"
    [ -s "$f" ] || { echo "MISSING run: $f"; tail -20 "$OUT/$sub/log_${d}_${split}.txt"; exit 1; }
    printf "  %-12s %s lines\n" "$d" "$(wc -l < "$f")"
  done
}

# 0) 先用最小域 iota 预热 GloVe 词表缓存，避免多进程同时写同一个 pkl
echo "[0/5] warm up (iota) -> GloVe vocab cache"
"$PY" "$HERE/glove_retrieval.py" --glove "$GLOVE" --data "$DATA" \
  --out "$OUT/warmup" --split dev --domains iota \
  --cache-dir "$CACHE" --no-hash > "$OUT/warmup.log" 2>&1 || {
    cat "$OUT/warmup.log"; exit 1; }

# 1) 主档 train（首次向量化，生成每域文档向量缓存）
echo "[1/5] main config / train / 13 domains"
run_parallel train "" deep_train $DOMAINS

# 2) 主档 dev（文档向量缓存命中，只做 query 编码与检索）
echo "[2/5] main config / dev / 13 domains (cached doc vectors)"
run_parallel dev "" deep_dev $DOMAINS

# 3) 消融档 dev：唯一改变因素 = 关闭停用词过滤（与组员 A 同一控制变量）
echo "[3/5] ablation (no stopword removal) / dev / 13 domains"
run_parallel dev "--no-stopwords" deep_ablation $DOMAINS

# 4) top-100 主 run（规范要求；top-1000 深候选留在 deep_* 本地）
echo "[4/5] top-100 main runs + format check"
for pair in "deep_dev:top100_dev:dev" "deep_train:top100_train:train" "deep_ablation:top100_ablation:dev"; do
  IFS=: read -r src dst split <<< "$pair"
  "$PY" "$HERE/make_top100.py" --src "$OUT/$src" --dst "$OUT/$dst" \
    --split "$split" --report "$OUT/format_${dst}.json" || exit 1
done

# 5) 双口径评分：组内 file_rank（权威）+ 官方 score_runs.py（交叉校验）
echo "[5/5] scoring (file_rank + official score_runs.py)"
mkdir -p "$OUT/scores"
for pair in "top100_dev:dev:main_dev" "top100_train:train:main_train" "top100_ablation:dev:ablation_dev"; do
  IFS=: read -r runs split label <<< "$pair"
  "$PY" "$HERE/score_file_rank.py" --data "$DATA" --runs "$OUT/$runs" \
    --split "$split" --json-out "$OUT/scores/file_rank_${label}.json" \
    --md-out "$OUT/scores/file_rank_${label}.md" || exit 1
  if [ -f "$STARTER" ]; then
    "$PY_EVAL" "$STARTER" --data "$DATA" --runs "$OUT/$runs" \
      --subtrack 1a --split "$split" > "$OUT/scores/official_${label}.json" || exit 1
  else
    echo "  WARN: $STARTER not found, skip official scorer"
  fi
done

echo "ALL DONE. Results in $OUT"
