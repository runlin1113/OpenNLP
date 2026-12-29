# 两个主对照的 dev run（gzip）

`threshold_demote/` 与 `mmr/` 是 P4 预注册流程选出的两个主对照在官方 dev 划分上的 TREC run（13 域 × 519 题，每题目 100 个候选，`101-rank` 分数保持顺序）。

- 生成脚本：`../../run_controls.py`（选中配置见 `../../evidence/controls_selected.json`）。
- 解压后的 SHA-256 逐文件登记在 `../../evidence/hashes.txt`（`runs/<name>/<domain>/run_1a_dev.trec`）；26/26 已核对。
- 用 pinned 评分器复核：

```bash
mkdir -p /tmp/p4p5_score/track1_tempo
for d in threshold_demote mmr; do
  rm -rf /tmp/p4p5_score/track1_tempo/* && mkdir -p /tmp/p4p5_score/track1_tempo
  for f in runs/$d/*/run_1a_dev.trec.gz; do
    dom=$(basename "$(dirname "$f")"); mkdir -p /tmp/p4p5_score/track1_tempo/$dom
    gzip -dc "$f" > /tmp/p4p5_score/track1_tempo/$dom/run_1a_dev.trec
  done
  python baseline/vendor/score_runs.py --data <.../reteco_data> --runs /tmp/p4p5_score --subtrack 1a --split dev
done
```

预期：`threshold_demote` 宏平均 0.3667875959273222，`mmr` 宏平均 0.34571312304582136（与 `../../evidence/official_dev_scores.json` 一致）。

其余对照（`threshold_demote_pub`、`mmr_pub`、`mmr_4gram`）与两个 NoContext 基准 run 不重复提交，可由 `run_controls.py` 原样重生成；其哈希同样登记在 `evidence/hashes.txt`。
