# 远程仓库变更审计（2026-12-29）

**审计对象**　`https://github.com/runlin1113/OpenNLP`（克隆到本次工作区 `OpenNLP/`）
**上次本地快照**　2026-12-19，`integration/pr2-pr3` @ `6d7acb4`（见工作区 `2026-11-16-01-27-42/opennlp-integration/repo`）
**审计人**　组长 / 成员 A（runlin1113）

## 1 远程现状

`main` 仍停在 `941b1b9`（2026-11-25，仅 README、方法手册、showcase 和组员阅读）。12 月的全部系统工作集中在发布线 `feat/main-reranker-release-20261223` 及其派生分支，`main` 尚未合并任何系统提交。

| 分支 | HEAD | 提交日期 | 与发布线关系 | PR / 状态 |
|---|---|---|---|---|
| `main` | `941b1b9` | 11-25 | — | 基线 |
| `feat/main-reranker-release-20261223` | `fd124e0` | 12-26 | 发布线，含 PR #5、#6 | 系统发布分支 |
| `fix/release-phase1-followup` | `e70acc1` | 12-28 | 发布线 +3 提交 | **PR #7 open**，可合并，无 reviewer |
| `feat/release-management` | `017ed3b` | 12-24 | 已并入发布线 | PR #5 已合并 |
| `feat/member-B-retrieval-unlabeled` | `1e3e4d3` | 12-28 | 基于 `fd124e0` | **无 PR** |
| `feat/member-C-reranking-experiments` | `35b9a16` | 12-28 | 基于 `fd124e0` | **无 PR** |
| `feat/reasonir` | `5fb7102` | 12-10 | 独立特性分支 | PR #1 open |
| `feat/inclass-shirako-bm25` | `cc46687` | 12-13 | 独立特性分支 | PR #2 open |
| `integration/pr2-pr3` | `6d7acb4` | 12-17 | 早期集成分支 | PR #4 open，12-19 后无更新 |

PR 列表中 #3 已关闭未合并；`#1/#2/#4` 是 12 月上中旬的课内方法、ReasonIR 与早期集成，仍搁置在旧的 `main` 基线上。当前发布线的实际入口是 PR #5、#6（已合并）和 PR #7（待审）。

## 2 自 12-19 以来新增的内容

### 2.1 发布线（PR #5、#6 与 12-23 主系统提交）

发布线从 `main` 重建了目录：`baseline/`（官方 BM25 复现与固定评分器）、`rerank/`（Main 重排系统、发布模型与证据）、`reports/release/`、`reports/evaluation/`、`paper/`（英文初稿与表格）、`docs/`（四人任务书、路线图）。相对 `origin/main` 为 109 个文件、+25 105 行。

| 模块 | 关键产物 | 证据/数值 |
|---|---|---|
| 主系统代码 | `rerank/system.py`、`features.py`、`learn.py`、`neural.py`、`inputs.py`、`run.ps1` | 23 特征、LightGBM LambdaRank、三模型平均 |
| 发布模型 | `rerank/release/Main_2026122{3,4,5}.txt`、`index.json` | 3 个模型各 160 棵树，SHA-256 已登记 |
| 发布证据 | `rerank/evidence/20261223/` | dev：Source 0.299612 / R3 0.325195 / NoContext 0.334377 / Main 0.411301 |
| 基线与评分 | `baseline/vendor/score_runs.py`、`baseline/score.py` | 评分器 SHA-256 `30d8c28e…` |
| 成员 D 复核 | `reports/evaluation/`（`evaluate.py`、`bootstrap.py`、`validate_submission.py`） | 12 项复算 PASS；验包器 18 项单测；初稿 11 页 |
| 发布管理 | `reports/release/release_manifest.json`、`rules.md`、`release_log.md`、`fallback.md` | 阶段一 manifest 与主备方案 |

### 2.2 `fix/release-phase1-followup`（PR #7，3 个提交）

`2148ebd` 回应 D 的审核反馈并更新阶段一交接；`d5947f9` 核验 156 个 RETECO 数据文件并补写主备方案；`e70acc1` 核验 MiniLM 固定快照 6 个文件哈希。另修正 D 指出的两处规则措辞（外部语料不得替换/扩充官方语料；隐藏标签不得分享）与 Python 3.12 环境说明。

### 2.3 成员 B 分支（2 个提交，未开 PR）

新增 `reports/20261228_B_retrieval/`：无标签首阶段召回入口 `retrieve.py`（`--backend bm25` 已实跑，`--backend reasonir` 缺模型/索引会明确报错）、课内 BM25 备用后端、配置、单测 6 项、审计表、资源表与交接说明。

- 实跑结果：iota 3 题 300 行；dev 全域 13 域 519 题 51 900 行；0 漏题、0 重复、0 未知 ID、0 非法 rank、0 非有限分数；CPU BM25 491.988 s，0 重试。
- **未运行**：ReasonIR 主后端（无 8B 模型与文档向量缓存），因此主系统首阶段的新查询召回仍没有实跑记录。

### 2.4 成员 C 分支（2 个提交，未开 PR）

新增 `reports/20261228_C_reranking/`（`protocol_v2.md`、`folds.csv` 863 行、`search.csv`、`ablation.csv`、`cases.csv`、`endpoints.csv`、`build_c_tables.py`、`run_fair_search.py`）与 `rerank/controls.py`、`rerank/learn.py` 的 `num_leaves` 参数化、两个单测文件（`test_controls.py`、`test_fair_protocol.py`）。

- 协议冻结：Main 与 NoContext 各 9 个配置（叶数 5/9/15 × 轮数 160/320/480），5 折 × 3 种子，共 270 次拟合；与发布版差异仅限 9 项候选间关系特征。
- **未运行**：18 个配置的独立调参、MMR 与阈值降权两个强对照在真实候选上的重放（缺训练集特征缓存与神经分数环境）。

### 2.5 未提交但存在于本地的旧材料

工作区 `2026-11-16-01-27-42/` 下有本地 RETECO v1.1 数据（3.0 GB）、课内基线与 ReasonIR 原始提交评分用的 `opennlp-integration/_scratch_reasonir_runs`（13 域 dev，得分 0.300347，**不是**主系统使用的 q512/d512 候选）以及旧集成分支工作树。

## 3 本轮审计发现的问题

| # | 问题 | 影响 | 本轮处理 |
|---|---|---|---|
| 1 | B、C 分支未开 PR、未进入发布线；两者都改了 `docs/TEAM_HANDOFF.csv` | 交接表会互相覆盖，发布线缺少两项交付 | 新建整合分支合并，CSV 做行级并集 |
| 2 | B、C 基于 `fd124e0`，其 `rules.md`、`QUICKSTART.md`、`requirements.txt`、`release_manifest.json` 不含 PR #7 的修正 | 若直接以 B/C 为准会回退 PR #7 的文档修正 | 以 `fix` 为第一父提交合并，三方合并保留修正版本 |
| 3 | `rerank/run.ps1` 在 Windows PowerShell 5.1 下被 `transformers` 写往 stderr 的进度条触发 `NativeCommandError`，在神经步中止（python 实际退出码 0） | 文档入口在 Windows 上不可用 | `Invoke-NativeStep` 封装，按退出码判失败；重跑通过 |
| 4 | 全链路只在原 DGX 机器跑过；没有第二台机器从候选到评分的独立复现 | C4/C5 验收缺证据 | 本机完成端到端复现，逐位一致（见 `REPRO_MAIN_DEV.md`） |
| 5 | 新查询首阶段 ReasonIR 推理没有离线实跑 | 正式评测主路径的召回环节未经演练 | 本机无 8B 模型与向量索引，未伪造；列为阻塞项 |
| 6 | `TEAM_HANDOFF.csv` 中 B 两行、C 两行仍为“待验收”，B 的进度未登记 | 交接状态滞后 | 合并时写入 B、C 自报进度，验收状态仍由验收人 D 判定 |

## 4 相对上次快照的结论

12 月 19 日时仓库里只有旧的集成分支；现在发布线已具备完整主系统、发布模型、评分器、独立复核和论文初稿。**竞赛侧真正的缺口从“没有可用系统”收窄为两件事：新查询首阶段 ReasonIR 召回未演练、主备版本未冻结。** 论文侧最大的缺口是 C 协议里的 18 个配置与两个强对照尚未实跑，这一点决定了“收益是否只是调参或简单去重”的回答。
