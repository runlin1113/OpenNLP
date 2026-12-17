# PR #2 × PR #3 集成分支（供 review，不合并 main）

本目录只记录**集成分支 `integration/pr2-pr3`** 的证据与复用命令。原始实现、结果、报告仍保留在
各自目录，未移动、未覆盖、未重写：

- `inclass/20261210_shirako_*` / `results/20261210_shirako_*` —— PR #2（shirako，课内方法组 A+B）
- `inclass/glove_dense/` / `results/20261205_memberB_*` —— PR #3（jiangqianhua，独立第二实现；原 PR 已 closed 未合并）
- `integration/official/score_runs.py` —— 唯一指定的公共官方评分器副本

## 审查入口

| 文档 | 内容 |
|---|---|
| `PR_STATUS_REVIEW.md` | **PR #1/#2/#3 正式状态与复核结论同步**（2026-12-17 API 实测） |
| `COMMIT_MAP.md` | PR #2 / PR #3 / 集成分支 commit 对照与引用来源 |
| `CONFLICT_MATRIX.md` | 同路径冲突、重复内容、口径冲突及逐项处置 |
| `PR3_DISPOSITION.md` | PR #3 每项代码 / 数据 / run / 文档的去向 |
| `RESULTS_TABLE.md` | 主结果、历史结果、独立实现结果；明确不跨实现算差值 |
| `TEST_LOG.md` | 依赖、命令、退出码、单测数 |
| `FILE_HASH_RECONCILIATION.md` | 合并前后文件与 SHA256 对账 |
| `LEAKAGE_CHECK.md` | 时间字段 / 数据划分 / qrels 泄漏与结论表述检查 |
| `EXPERIMENT_REGISTER.json` | 机器可读的 run 集合登记 |
| `PROVENANCE.md` | scorer / 数据 revision / 环境 / 复现链 |
| `UNRESOLVED.md` | 未决项及对论文的影响 |
| `artifacts/` | 三方清单、冲突矩阵、run 校验、重评分原始输出 |

## 一句话状态

同路径冲突 **0**；PR #3 源分支与 head SHA 可取得；223 份 TREC run 校验通过；
19 组（16 个 run 集）“官方 scorer 重评分 vs 原报告” **macro 与逐领域差值均为 0**；
12 个单测通过。**未决项见 `UNRESOLVED.md`，本分支不自行合并 main。**
