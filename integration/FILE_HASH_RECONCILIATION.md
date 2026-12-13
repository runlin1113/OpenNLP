# 合并前后文件与 SHA256 对账

## 三方基线清单

| 版本 | HEAD | 文件数 | 总字节 | 工作区状态 |
|---|---|---:|---:|---|
| main | `941b1b9aa289` | 8 | 2,090,506 | clean（重签出后） |
| PR #2 head | `cc46687b7ec8` | 342 | 71,364,059 | clean |
| PR #3 head | `044751b344ea` | 153 | 52,007,953 | clean |
| 集成分支（两次 merge 后，证据文件之前） | `98264010c9e3` | 487 | 121,281,506 | clean |
| 集成分支（含证据提交） | 证据提交 SHA 见 PR 页 | 508 | 123,938,647 | clean |

原始逐文件哈希见 `artifacts/manifest_main.json`、`manifest_pr2.json`、`manifest_pr3.json`、
`manifest_integration.json`、`manifest_integration_final.json`（含 git blob SHA 与文件类别）。

## 合并瞬间对账（merge commits，未加证据文件）

- 源文件中**消失**的数量：`0`。
- 源文件中**改变**的数量：`0`（487 个文件逐一与权威源比对 SHA256：来自 PR #2 的取 PR #2 值，
  否则取 PR #3，否则取 main；不一致数 `0`）。
- 非预期的**新增**数量：`0`。487 = 342（PR #2 树） + 145（PR #3 新增）。
- 同路径冲突：`0`；`git merge` 无冲突标记。

## 证据提交引入的增量（25 个路径）

| 决策编号 | 文件 | 变更 | 说明 |
|---|---|---|---|
| D1 | `README.md` | 修改 | 增加集成分支入口与目录条目；不改任何数字 |
| D2 | `方法手册.md` | 修改 | §1.3 后增加集成说明：三套 GloVe 口径不可混算、公共 scorer 哈希 |
| D3 | `integration/README.md` 等 11 份文档 | 新增 | 审查入口、commit 对照、冲突矩阵、PR #3 处置、结果表、文件哈希对账、测试记录、泄漏检查、PROVENANCE、未决项、实验登记 |
| D4 | `integration/official/score_runs.py` | 新增 | 官方 scorer 唯一公共副本，字节同 PR #3 原文件（SHA `30d8c28e…`） |
| D5 | `integration/verification/{validate_runs,rescore_all}.py` | 新增 | 只读验证脚本，不修改任何 run |
| D6 | `artifacts/` 下 9 份 JSON | 新增 | 三方清单、冲突矩阵、run 校验、重评分、CLI 示例 |

证据提交以外没有任何 `.trec`、评分 JSON、实验登记、方法报告、结果表或 PROVENANCE 被改动；
因此历史 run 无需重跑，只需哈希校验——已由 `run_validation.json` 的 223 条 SHA256 完成。

## 重复文件去重决定

未执行任何去重。唯一跨实现字节相同的 `stopwords_en.txt`（`f6d00595…`）保留 3 份；
同路径字节相同的 6 组模板 / 网页文件保持原样。按任务要求，去重需组长同意并记录原路径与哈希。
