#!/usr/bin/env bash
# 下载 RETECO v1.1 Track 1（13 域）train + dev 评测所需文件。
#
# 数据版本（组内硬约束，见 组员阅读/README.md）：
#   repo_id  = DataScience-UIBK/RETECO-SemEval2027
#   revision = c21e10ba8aa60eaa201f60fc4604364469c5ec17
#   dev 519 条 / train 1211 条查询，13 领域，共 1,167,159 篇文档
#
# 用法： bash download_corpus.sh [目标目录，默认 ./reteco_data/track1_tempo]
# 说明：
#   * 走 hf-mirror.com 镜像；本机 Windows Schannel 需 --ssl-no-revoke
#     （否则报 CRYPT_E_REVOCATION_OFFLINE），且需在可直连外网的环境运行。
#   * 只下 Track 1 所需文件（documents + train/dev 的 examples/qrels），约 2.7 GB；
#     原始语料不入库（仓库规范 §3.4「大文件外链」）。
#   * 已存在且非空的文件会跳过，可断点续跑。
set -u

ROOT="${1:-./reteco_data/track1_tempo}"
BASE="https://hf-mirror.com/datasets/DataScience-UIBK/RETECO-SemEval2027/resolve/main/track1_tempo"
DOMAINS="bitcoin cardano economics genealogy history hsm iota law monero politics quant travel workplace"
SMALL="examples_dev.jsonl qrels_dev.txt examples_train.jsonl qrels_train.txt"
mkdir -p "$ROOT"

echo "[1/3] small files (train + dev 的 examples / qrels)"
for d in $DOMAINS; do
  mkdir -p "$ROOT/$d"
  for f in $SMALL; do
    if [ -s "$ROOT/$d/$f" ]; then continue; fi
    curl --ssl-no-revoke -sSL --max-time 300 --retry 3 --retry-delay 2 \
      -o "$ROOT/$d/$f" "$BASE/$d/$f" &
  done
done
wait

echo "[2/3] documents.jsonl (6 parallel downloads, ~2.86 GB)"
# 不用 xargs：本环境里 CODEBUDDY_MCP_CONFIG 等环境变量过大，
# xargs 会报 "environment is too large for exec"。改用 bash 自带后台任务分批。
batch=0
for d in $DOMAINS; do
  if [ -s "$ROOT/$d/documents.jsonl" ]; then
    echo "  SKIP $d (already present)"
    continue
  fi
  (
    curl --ssl-no-revoke -sSL --max-time 1800 --retry 3 --retry-delay 3 \
      -o "$ROOT/$d/documents.jsonl" "$BASE/$d/documents.jsonl"
    printf "  DONE %-12s size=%s\n" "$d" \
      "$(wc -c < "$ROOT/$d/documents.jsonl" 2>/dev/null || echo 0)"
  ) &
  batch=$((batch + 1))
  if [ "$batch" -ge 6 ]; then wait; batch=0; fi
done
wait

echo "[3/3] verify"
ok=1
TOT_EX_DEV=0; TOT_QR_DEV=0; TOT_EX_TR=0; TOT_QR_TR=0
for d in $DOMAINS; do
  docs=$(wc -c < "$ROOT/$d/documents.jsonl" 2>/dev/null || echo 0)
  exd=$(wc -l < "$ROOT/$d/examples_dev.jsonl" 2>/dev/null || echo 0)
  qrd=$(wc -l < "$ROOT/$d/qrels_dev.txt" 2>/dev/null || echo 0)
  ext=$(wc -l < "$ROOT/$d/examples_train.jsonl" 2>/dev/null || echo 0)
  qrt=$(wc -l < "$ROOT/$d/qrels_train.txt" 2>/dev/null || echo 0)
  printf "  %-12s documents=%-12s dev(ex/rel)=%-4s/%-5s train(ex/rel)=%-4s/%-5s\n" \
    "$d" "$docs" "$exd" "$qrd" "$ext" "$qrt"
  TOT_EX_DEV=$((TOT_EX_DEV + exd)); TOT_QR_DEV=$((TOT_QR_DEV + qrd))
  TOT_EX_TR=$((TOT_EX_TR + ext)); TOT_QR_TR=$((TOT_QR_TR + qrt))
  [ "$docs" -gt 1000 ] || ok=0
  [ "$exd" -gt 0 ] && [ "$qrd" -gt 0 ] && [ "$ext" -gt 0 ] && [ "$qrt" -gt 0 ] || ok=0
done
printf "  TOTAL dev(ex/rel)=%s/%s  train(ex/rel)=%s/%s\n" "$TOT_EX_DEV" "$TOT_QR_DEV" "$TOT_EX_TR" "$TOT_QR_TR"
[ "$TOT_EX_DEV" -eq 519 ] && [ "$TOT_EX_TR" -eq 1211 ] || { echo "WARN: query count differs from v1.1 (dev 519 / train 1211)"; ok=0; }
if [ "$ok" -eq 1 ]; then echo "ALL OK"; else echo "SOME FILES MISSING - rerun this script"; exit 1; fi
