# PROVENANCE / 可复现链

## 版本与来源

| 项 | 值 |
|---|---|
| 集成分支 | `integration/pr2-pr3`，基线 `main = 941b1b9aa28987b9a55c533b641e30d261134213` |
| PR #2 head | `cc46687b7ec810f5f534c9b46b5ff33f1aa9422c`（open，base=`main`，head repo 同主仓） |
| PR #3 head | `044751b344ea0f58dc36b95e7f1dfc182e8eeedf`（closed 未合并；fork `jiangqianhua/OpenNLP` 分支同名且 SHA 一致） |
| 集成分支 merge commits | `039617f87691236d0cb4612a7cebf88f3fd5214d`（PR #2）、`98264010c9e366f0c04d7c9acba41711d3d51349`（PR #3） |
| 官方 scorer | `integration/official/score_runs.py`，SHA256 `30d8c28e9fd1377011c3b886c1faefc409c8cfc07db8b39d81eb5f8291671e54`；与 PR #3 内 `official_verification/score_runs.py` 字节相同；与 PR #2 统一凭证登记的哈希一致 |
| 数据 | `DataScience-UIBK/RETECO-SemEval2027` v1.1，revision `c21e10ba8aa60eaa201f60fc4604364469c5ec17`（HF API 实测） |
| 输入校验 | 65 个 train/dev 数据文件（13 域 × 5 类）SHA256 与 PR #2 `…_input_sha256.json` 65/65 一致；PR #3 evidence 的 dataset.files 同源 |
| 本地数据路径 | 本机 `C:/Users/Administrator/WorkBuddy/2026-11-16-01-27-42/reteco/data/reteco_data`（reviewer 需自行下载，勿硬编码） |

## 哈希清单

- `artifacts/manifest_main.json` / `manifest_pr2.json` / `manifest_pr3.json` / `manifest_integration.json`：
  每个文件的路径、字节数、SHA256、git blob SHA、是否二进制、类别，以及该 worktree 的 `git status`。
- `artifacts/conflict_matrix.json`：两侧相对 main 的变更状态、同路径冲突、同名重复、大文件 / 二进制清单。
- `artifacts/run_validation.json`：223 份 run 的逐文件 SHA256、格式、qid 覆盖、域 / split、校验计数。
- `artifacts/rescoring.json`：19 组官方 scorer 重评分结果、原报告值、逐域与 macro 差值、格式计数。
- `EXPERIMENT_REGISTER.json`：19 个 run×split 条目，含 run 文件哈希串联值。

## 复现顺序

1. 新克隆 → `git checkout integration/pr2-pr3`；按 `TEST_LOG.md` 装依赖。
2. 下载 v1.1 数据；用 `manifest_pr2.json` 中的 65 个输入哈希核对。
3. `python integration/verification/validate_runs.py --data <data> --out <tmp>/val.json`。
4. `python integration/verification/rescore_all.py --data <data> --out <tmp>/rescore.json`。
5. 逐目录跑 3 个 `test_pipeline.py`。
6. 用 `artifacts/rescoring.json` 与 `RESULTS_TABLE.md` 逐项比对；任何不等于 0 的差值都需先解释再写报告。

## 边界声明

本分支的集成动作是 `merge --no-ff × 2` + 新增 `integration/` 文档与验证脚本。
没有重写历史、没有改任何 run、评分文件、实验登记、方法报告或结果表；
PR #3 的实现与结果保持独立，不因集成而变成 PR #2 的一部分。
