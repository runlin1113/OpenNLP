# PR #3 逐项处置

PR #3 已 closed 未合并；源 fork `jiangqianhua/OpenNLP` 分支 `feat/inclass-memberb-glove100`
仍存在，head `044751b344ea0f58dc36b95e7f1dfc182e8eeedf`。以下 145 个新增文件全部取自该 head，
**没有从 PR #2 或 main 猜测补齐**。

| PR #3 路径 | 数量 | 处置 | 复核证据 |
|---|---:|---|---|
| `inclass/glove_dense/retrieve.py`（稀疏词频 CSR × GloVe 平均池化 / IDF 加权、TREC 写出） | 1 | 原样保留，独立实现 | SHA 见 `artifacts/manifest_pr3.json`；集成树字节一致 |
| `inclass/glove_dense/preprocess.py` | 1 | 原样保留；**不与 PR #2 的 `preprocess.py` 合并** | PR2 `e76a18f7…` vs PR3 `40f16821…` |
| `inclass/glove_dense/score.py` | 1 | 原样保留；本地评分器，非主指标 | 与官方 scorer 的交叉验证见下 |
| `inclass/glove_dense/download_data.py`、`download_model.py`、`build_evidence.py` | 3 | 原样保留 | revision 与模型版本在 evidence JSON 中 |
| `inclass/glove_dense/test_pipeline.py` | 1 | 原样保留并实跑 | 4/4 OK，见 `TEST_LOG.md` |
| `inclass/glove_dense/stopwords_en.txt`、`requirements.txt` | 2 | 原样保留 | 停用词表 SHA `f6d00595…`，与 PR2 merged 同源 |
| `inclass/glove_dense/README.md`、`方法报告.md` | 2 | 原样保留 | 内容标明实现边界与局限 |
| `inclass/glove_dense/official_verification/score_runs.py` | 1 | 原样保留；另复制为唯一公共副本 `integration/official/score_runs.py` | SHA256 `30d8c28e…` 与 PR #2 期待值一致 |
| `inclass/glove_dense/official_verification/official_score_check.json` | 1 | 原样保留 | 19 组官方 scorer 重评分的参照之一 |
| `results/20261205_memberB_glove100_evidence.json` | 1 | 原样保留 | 数据 revision `c21e10ba…`；输入哈希与本地 v1.1 数据 65/65 匹配 |
| `results/20261205_memberB_glove100_mean/`（26 trec + 诊断 TSV + 评分/登记/run.log） | 60 | 原样保留，标为「独立实现」 | 26 run 校验通过；官方 scorer 重评分 dev/train 与原报告 delta 0 |
| `results/20261205_memberB_glove100_idf_weighted/`（同上结构） | 60 | 原样保留，标为「独立实现的组件消融」 | 同上；不与 PR2 的 IDF 消融合并 |
| `results/20261205_memberB_glove100_mean_iota_smoke/` | 10 | 原样保留，标为 **1 域 smoke，不是 13 域主结果** | 2 run、dev 0.231934… / train 0.066315… |
| `.gitignore`、`README.md`、`showcase.html`、`方法手册.md`、`组员阅读/*` | 8 | PR #3 未修改这些路径；集成采用 main 版本，其中 `README.md`、`方法手册.md` 采用 PR #2 的 v1.1 锚点 | `git diff --name-status main pr3-head` 显示 modified=0 |

## 凭证 / 权重 / 缺失项

- 未发现 token、密钥、密码、私钥或模型权重文件；文件名与文本扫描均无命中（`*.pyc` 由 PR #3 第二笔提交移除）。
- GloVe 6B 100d 词向量未入库，由 `download_model.py` 获取；这属于可重建依赖，不是缺失证据。
- 语料 / qrels 未入库，由 `download_data.py` 获取；本地 v1.1 数据与两边记录的输入哈希全部一致，因此没有无法取得的必要数据。
- PR #3 无评论/附件；PR head 本身没有 IOTA 参考 run。该待办仍标为未完成，未代做、未写成通过。
