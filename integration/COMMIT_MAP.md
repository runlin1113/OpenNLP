# Commit 对照表

## 引用来源（核查时间 2026-12-14）

| 对象 | 值 |
|---|---|
| `main` HEAD | `941b1b9aa28987b9a55c533b641e30d261134213` |
| PR #2 状态 | open / 未 merged / mergeable=clean，作者 shirako06 |
| PR #2 head | `cc46687b7ec810f5f534c9b46b5ff33f1aa9422c`，分支 `feat/inclass-shirako-bm25`，head repo `runlin1113/OpenNLP` |
| PR #2 父提交（首笔之前） | `941b1b9aa28987b9a55c533b641e30d261134213` |
| PR #3 状态 | **closed / 未 merged**（2026-12-10T06:08:13Z），标题前缀 `[HOLD 暂缓-待协同项完成后重开]` |
| PR #3 head | `044751b344ea0f58dc36b95e7f1dfc182e8eeedf`，分支 `feat/inclass-memberb-glove100` |
| PR #3 源 fork | `jiangqianhua/OpenNLP`，`git ls-remote` 显示该分支仍存在且指向同一 SHA |
| PR #3 父提交（首笔之前） | `941b1b9aa28987b9a55c533b641e30d261134213` |
| 集成分支 HEAD（证据提交前） | `98264010c9e366f0c04d7c9acba41711d3d51349` |
| 共同 merge-base | 两个 PR 都从同一 `main` commit 分出 |

PR #3 未被假定为开放：状态取自 GitHub PR API，源分支另用 `git ls-remote` 二次核验；
`refs/pull/3/head` 与 fork 分支指向同一 SHA，附件/评论为空（无额外附件可缺失）。

## 映射规则

采用 `git merge --no-ff`，**没有 cherry-pick、没有 force push、没有 reset、没有路径级覆盖**。
因此原 commit SHA 在集成分支中逐字保留，映射是恒等映射；新增的只有两个 merge commit
与最后的证据提交。

| 来源 | 原 commit SHA | 主题 | 集成分支中的 SHA |
|---|---|---|---|
| PR #2 | `64aebcf3671e9fa54b52132d4a2ba1f9d63b2c2c` | 从零 BM25 全量 train/dev + 停用词消融 | 同左 |
| PR #2 | `2fb5a793aaf56c1af852f5146ecb8628a947f2a1` | 清理 pycache，补哈希索引与 .gitignore | 同左 |
| PR #2 | `1d46805e1ed1afe13877725805d7c1db2d0b226d` | GloVe 平均池化全量 train/dev | 同左 |
| PR #2 | `089320ac69f8c85ffe9919a3c9eb1175fecc1aff` | 登记分支名与输出哈希范围修正 | 同左 |
| PR #2 | `5a06f083603937f38c8e2911ecb5db23105f9853` | 合并口径重跑 A+B + IOTA 自检 + IDF 消融 | 同左 |
| PR #2 | `dad9dea4facebf9a7e00c3a90e1bbccf1b4d44a6` | 回填合并口径提交哈希 | 同左 |
| PR #2 | `15870aea7c162311532f6ab244cf8cea2c6759d0` | 修正 PROVENANCE 中被 shell 吞掉的哈希 | 同左 |
| PR #2 | `fa04f98c2fa7f432421c3e26da564989fd6190e7` | 补课内方法盘点表 | 同左 |
| PR #2 | `7a2843851cf18d7658bec38b7070bce41ab24d92` | v1.1 锚点 + 4 单测 + 统一实验凭证 | 同左 |
| PR #2 | `cc46687b7ec810f5f534c9b46b5ff33f1aa9422c` | 回填统一凭证引入提交哈希（PR #2 head） | 同左 |
| PR #3 | `82479dcfd1ba9f87544d8dc05bec887711db0f3b` | GloVe dense 基线首版 | 同左 |
| PR #3 | `89ea46be346493c7623a97caf8d16cfee46fb2dc` | 忽略 Python 缓存、移除 pyc | 同左 |
| PR #3 | `0b0624eac705db3a0e00a5d903710f3e485a1b22` | 归属改为 jiangqianhua | 同左 |
| PR #3 | `044751b344ea0f58dc36b95e7f1dfc182e8eeedf` | 官方 scorer 交叉验证（PR #3 head） | 同左 |

集成分支新增：

| 新 commit | 说明 |
|---|---|
| `039617f87691236d0cb4612a7cebf88f3fd5214d` | `integration: incorporate PR #2 (inclass A+B BM25/GloVe, v1.1 anchors)`，父提交 `main` + `pr2-head` |
| `98264010c9e366f0c04d7c9acba41711d3d51349` | `integration: incorporate PR #3 (jiangqianhua GloVe dense, closed PR head)`，父提交上一行 + `pr3-head` |
| 证据提交 | 本目录文档、公共 scorer 副本、验证脚本与 artifacts（SHA 见 PR 页面） |

复核命令：

```bash
git log --reverse --format='%H %s' 941b1b9..cc46687   # PR #2 原提交
git log --reverse --format='%H %s' 941b1b9..044751b   # PR #3 原提交
git log --first-parent --format='%H %s' 941b1b9..HEAD # 集成分支主干
git merge-base --is-ancestor <原SHA> HEAD && echo retained
```
