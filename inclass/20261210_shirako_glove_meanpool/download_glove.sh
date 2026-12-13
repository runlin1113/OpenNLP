#!/usr/bin/env bash
# 下载 GloVe 6B / 100d 预训练词向量（word2vec text，无 header）
#
# 用法： bash download_glove.sh [目标目录，默认 ./glove_data]
# 说明：
#   * 走 hf-mirror.com 镜像；Windows Schannel 需 --ssl-no-revoke
#     （否则报 CRYPT_E_REVOCATION_OFFLINE），且需在可直连外网的环境运行。
#   * 文件 134,409,071 字节 / 400,000 行 / 100 维，sha256 见下方。
#   * 词向量不入库（仓库规范：大文件用下载脚本重建）。
set -u

DEST="${1:-./glove_data}"
FILE="glove.6B.100d.txt.gz"
URL="https://hf-mirror.com/datasets/SLU-CSCI4750/glove.6B.100d.txt/resolve/main/${FILE}"
EXPECTED_SHA256="22d27d5f0080da2a57f48e6691af7b18aa39e96a54ef6fad02d9456a117239e1"
EXPECTED_BYTES=134409071

mkdir -p "$DEST"
if [ -s "$DEST/$FILE" ]; then
  echo "[skip] $DEST/$FILE already present"
else
  echo "[download] $URL"
  curl --ssl-no-revoke -sSL --max-time 1800 --retry 2 --retry-delay 3 \
    -o "$DEST/$FILE" "$URL" || { echo "DOWNLOAD FAILED"; exit 1; }
fi

echo "[verify] gzip integrity"
gzip -t "$DEST/$FILE" || { echo "GZIP CORRUPT"; exit 1; }

ACTUAL_BYTES=$(wc -c < "$DEST/$FILE")
ACTUAL_SHA=$(sha256sum "$DEST/$FILE" | cut -d' ' -f1)
echo "  bytes  = $ACTUAL_BYTES (expected $EXPECTED_BYTES)"
echo "  sha256 = $ACTUAL_SHA"
[ "$ACTUAL_BYTES" -eq "$EXPECTED_BYTES" ] || { echo "SIZE MISMATCH"; exit 1; }
[ "$ACTUAL_SHA" = "$EXPECTED_SHA256" ] || { echo "SHA256 MISMATCH"; exit 1; }

echo "[verify] first line (no header expected)"
gzip -cd "$DEST/$FILE" | head -1 | cut -c1-100
echo "ALL OK -> $DEST/$FILE"
