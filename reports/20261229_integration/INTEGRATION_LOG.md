# 整合分支记录（integration/release-20261229）

**基线**　`fix/release-phase1-followup` @ `e70acc1`（PR #7 头提交）
**目标**　把 PR #7、成员 B、成员 C 的交付合到一个可复核的候选版本，不改算法结论、不改发布模型与发布证据。
**提交到**　`origin/integration/release-20261229`，PR 指向 `feat/main-reranker-release-20261223`，**待 B/C/D 审核，不直接合并**。

**PR 状态**　PR #8 <https://github.com/runlin1113/OpenNLP/pull/8>（open，可合并，无冲突）；已请求 `shirako06`、`KalokLee1226` 审核。作者 `runlin1113` 不能自审，需至少 1 名非作者 approve 后再合并。

## 1 合并顺序与结果

| 序 | 提交 | 内容 | 冲突 |
|---|---|---|---|
| 0 | `e70acc1` | 基线：发布线 `fd124e0` + PR #7 的 3 个文档/核验提交 | — |
| 1 | `56a8e5a` | `git merge --no-ff origin/feat/member-B-retrieval-unlabeled` | `docs/TEAM_HANDOFF.csv` |
| 2 | `1d8e8b8` | `git merge --no-ff origin/feat/member-C-reranking-experiments` | `docs/TEAM_HANDOFF.csv` |
| 3 | 见 git 历史 | `rerank/run.ps1` PowerShell 5.1 子进程 stderr 修复 | 无 |
| 4 | 见 git 历史 | `reports/20261229_integration/`（审计、测试与复现证据） | 无 |

合并对象均为远端分支当前头提交，未改写任何人的提交历史，未使用 cherry-pick、rebase、force。

## 2 冲突处理

两次合并各只有一处文本冲突：`docs/TEAM_HANDOFF.csv`（UTF-8 BOM、CRLF、10 列）。

- 冲突原因：B、C 各自基于 `fd124e0` 改了不同任务行的“实际负责人 / 状态 / 提交号 / 证据位置”；发布线在 PR #7 里同时改了 A、D 的已验收状态。
- 解决规则：按 `(角色, 任务)` 行对齐，逐字段合并——对方字段非空且本方为空时取对方；双方非空且不同时，若本方仍是占位值 `待验收` 则取对方的进度描述，否则保留本方（即 A、D 已验收状态不被旧基线覆盖）。其余字段不动。
- 结果：A、D 的已验收记录保留；B 两行、C 两行写入各自自报的完成度；未改动任何任务的验收人，也未把“待验收”改为“已验收”——验收仍由 D 判定。

B、C 分支里 `reports/release/rules.md`、`rerank/QUICKSTART.md`、`rerank/requirements.txt`、`reports/release/release_manifest.json` 仍是 `fd124e0` 的旧内容；由于它们在该基线之后未改这些文件，三方合并自动保留 `fix` 分支（PR #7）的修正版本。合并后已逐文件核对：两条新增规则措辞、Python 3.12 说明、manifest 中 156 文件与 MiniLM 6 文件校验记录均在。

## 3 对 `rerank/run.ps1` 的修复

**现象**　按 `rerank/QUICKSTART.md` 在 Windows PowerShell 5.1 运行 `rerank/run.ps1`，在 `rerank.neural` 步中止并报 `NativeCommandError`。单独执行同一条 Python 命令退出码为 0；stderr 只有 `transformers` 的 `Loading weights` 进度条。原因是 `$ErrorActionPreference = 'Stop'` 下 PowerShell 5.1 把原生命令写入 stderr 的记录当作终止错误。

**修复**　新增 `Invoke-NativeStep`：仅在调用子进程期间把 `$ErrorActionPreference` 设为 `Continue`，调用结束恢复为 `Stop`，并以 `$LASTEXITCODE` 判定失败（失败信息仍带阶段名与退出码）。三个子步骤（neural / features / infer）统一改走该封装。不改参数、环境变量、输出路径或任何推理逻辑。

**验证**　修复后重新以新输出目录运行 `rerank/run.ps1 -Split dev`，`EXIT=0`，完整产出 13 域 run 与 `dev.npz`；与修复前手动分步跑出的结果比对：TREC run 逐字节相同，`dev.npz` 相同，`dev.ce.gz` 解压后的内容 SHA-256 相同（仅 gzip 头时间戳不同）。详见 `REPRO_MAIN_DEV.md` §4。

**影响范围**　仅 `rerank/run.ps1`。发布模型、特征、评分器、`rerank/release/`、`rerank/evidence/20261223/` 均未触碰；`rerank.test_release` 哈希校验仍通过。

## 4 合并后的目录增量

相对 `origin/main`（`941b1b9`）：

| 来源 | 目录/文件 |
|---|---|
| 发布线 | `baseline/`、`rerank/`、`reports/release/`、`reports/evaluation/`、`paper/`、`docs/`、`data/metadata/` |
| PR #7 | `reports/release/` 主备与核验更新、`docs/TEAM_HANDOFF.csv` |
| B | `reports/20261228_B_retrieval/` |
| C | `reports/20261228_C_reranking/`、`rerank/controls.py`、`rerank/learn.py`（`num_leaves` 参数化）、`rerank/test_controls.py`、`rerank/test_fair_protocol.py` |
| 本次 | `reports/20261229_integration/`、`rerank/run.ps1`（1 处函数封装） |

## 5 审核建议（给 B / C / D）

1. **D**：复核 `docs/TEAM_HANDOFF.csv` 合并结果是否保持验收口径；复核 `reports/20261229_integration/evidence/` 的复现证据是否可作为 C4/C5 的独立复现记录；对 `run.ps1` 的修改做一次干净环境复跑。
2. **C**：确认 `rerank/learn.py` 的 `num_leaves` 参数化与发布模型逐位一致（`test_release` 已通过），确认 `run.ps1` 修复不影响 `run_fair_search.py`。
3. **B**：确认 `retrieve.py` 在合并树上 6 项单测通过（本机已跑，见 `TEST_REPORT.md`）；确认后续 `reasonir` 后端演练的安排。
4. 三人无异议后，由非作者 review 并合并；合并前本分支不替代 `feat/main-reranker-release-20261223`。
