#!/usr/bin/env bash
# 课内方法组 · 从零 BM25 全量复现入口
#
# 组内规范（组员阅读/README.md）：
#   * 13 领域 train(1211) + dev(519) 全量，不删失败查询、缺失计零
#   * 主 run 保存 top-100；top-1000 深候选另存
#   * 六列 TREC，rank 从 1，score 随 rank 不增加
#   * 结果目录按「日期_成员_方法_配置」区分，配置变化新建目录
#
# 用法（Git Bash，先 cd 到本脚本所在目录）：
#   DATA=../reteco_data OUT=../runs_full PY_EVAL="<装了 pytrec_eval 的 python>" \
#     bash run_all.sh
#
# 说明：脚本内部一律使用相对路径，避免 Git Bash 的 /c/... 被 Windows 原生
# Python 误读。DATA 需已由 download_corpus.sh 下载（原始语料不入库）。
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE" || exit 1

DATA="${DATA:-../reteco_data}"
OUT="${OUT:-../runs_full}"
PY="${PY:-python}"                 # 跑 BM25：标准库即可
PY_EVAL="${PY_EVAL:-python}"       # 跑官方 scorer：需 pytrec_eval
STARTER="${STARTER:-../RETECO_starter/starter_kit/score_runs.py}"
DOMAINS="bitcoin cardano economics genealogy history hsm iota law monero politics quant travel workplace"

if [ ! -d "$DATA/track1_tempo" ]; then
  echo "ERROR: 未找到 $DATA/track1_tempo，请先运行 bash download_corpus.sh \"$DATA/track1_tempo\"" >&2
  exit 1
fi
mkdir -p "$OUT"

echo "================================================================"
echo "[1/5] 从零 BM25：train + dev，13 域，top-1000 深候选"
echo "================================================================"
for split in train dev; do
  for d in $DOMAINS; do
    printf "  %-6s %-12s " "$split" "$d"
    "$PY" run_bm25.py --data "$DATA" --out "$OUT/deep_$split" --split "$split" \
      --domains "$d" --top-k 1000 --no-hash \
      --manifest "$OUT/deep_$split/manifest_${d}_${split}.json" 2>&1 \
      | grep -E "^\[done\]" || { echo "FAILED $split/$d"; exit 1; }
  done
done

echo "================================================================"
echo "[2/5] 裁剪为组内要求的 top-100 主 run（深候选另存在 deep_*）"
echo "================================================================"
for split in train dev; do
  "$PY" make_top100.py --src "$OUT/deep_$split" --dst "$OUT/top100_$split" \
    --split "$split" --top 100 \
    --report "$OUT/top100_${split}_format_check.json" || exit 1
done

echo "================================================================"
echo "[3/5] 组内 file_rank 口径评分（总体 / 分域 / 逐查询）"
echo "================================================================"
for split in train dev; do
  "$PY" score_file_rank.py --data "$DATA" --runs "$OUT/top100_$split" --split "$split" \
    --json-out "$OUT/score_file_rank_${split}.json" \
    --md-out "$OUT/score_file_rank_${split}.md" || exit 1
done

echo "================================================================"
echo "[4/5] 官方 score_runs.py 交叉校验（若 starter kit 存在）"
echo "================================================================"
if [ -f "$STARTER" ]; then
  for split in train dev; do
    "$PY_EVAL" "$STARTER" --data "$DATA" --runs "$OUT/top100_$split" \
      --subtrack 1a --split "$split" > "$OUT/official_score_${split}.json" \
      && echo "  $split -> $OUT/official_score_${split}.json"
  done
else
  echo "  SKIP: 未找到 $STARTER（可跳过，file_rank 口径已是组内权威口径）"
fi

echo "================================================================"
echo "[5/5] 消融：关闭停用词过滤（唯一改变因素，dev 13 域）"
echo "================================================================"
for d in $DOMAINS; do
  printf "  %-12s " "$d"
  "$PY" run_bm25.py --data "$DATA" --out "$OUT/ablation_no_stopwords_deep" \
    --split dev --domains "$d" --top-k 1000 --no-stopwords --no-hash \
    --manifest "$OUT/ablation_no_stopwords_deep/manifest_${d}_dev.json" 2>&1 \
    | grep -E "^\[done\]" || { echo "FAILED ablation/$d"; exit 1; }
done
"$PY" make_top100.py --src "$OUT/ablation_no_stopwords_deep" \
  --dst "$OUT/ablation_no_stopwords_top100" --split dev --top 100 \
  --report "$OUT/ablation_no_stopwords_format_check.json" || exit 1
"$PY" score_file_rank.py --data "$DATA" --runs "$OUT/ablation_no_stopwords_top100" \
  --split dev --json-out "$OUT/score_file_rank_ablation_no_stopwords_dev.json" \
  --md-out "$OUT/score_file_rank_ablation_no_stopwords_dev.md" || exit 1

echo "================================================================"
echo "DONE. 产物在 $OUT"
echo "  主 run      : top100_train / top100_dev"
echo "  深候选      : deep_train / deep_dev（top-1000，可重建，不入库）"
echo "  评分        : score_file_rank_*.json / official_score_*.json"
echo "  消融        : ablation_no_stopwords_top100 / score_file_rank_ablation_*"
echo "================================================================"
