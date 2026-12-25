# 成员 D 阶段一独立复核报告（replay）

- 复核人：成员 D（评测、统计、论文与交付验收）
- 复核日期：2026-12-25
- 复核对象：PR #5 `feat/release-management` → `feat/main-reranker-release-20261223`
  - PR 头提交：`017ed3b3fa82b9a89bda25d991aa00e7a2bc4452`（1 个 commit，仅新增 3 个文档，+217 行）
  - 发布基准提交：`75a3b39b4912be525b4bb0ff02a1133e78239518`
  - 数据版本：RETECO v1.1，revision `c21e10ba8aa60eaa201f60fc4604364469c5ec17`
  - 候选来源：ReasonIR q512/d512 Top100（candidate commit `5fb710288e24951f399ef7b86dc344110faf3131`）
  - 发布模型：Main（三个 LightGBM LambdaRank 模型，160 轮）
- 结论摘要：**PR #5 的三份新增文档与交接声明经独立复核全部属实，建议合并（Approve）**；但主系统整体仍为 `Development / Pending Review`，数据与 MiniLM 快照校验、全链路复现、主备演练尚未完成，**不构成正式提交放行**。

> 复核边界：公开仓库只包含代码、模型文本与轻量证据表，不含原始语料、qrels、完整 run、MiniLM 快照与特征缓存。因此本报告能复核“已发布证据表与文档的一致性”，不能在本机重跑官方 `pytrec_eval` 评分或全链路推理；相关项在下方明确标注为“未在本机执行/待定”。

## 1. 复核环境与获取方式

| 项目 | 本次复核环境 | A 的验证环境（release_log） |
|---|---|---|
| 操作系统 | Windows 11（`Windows-11-10.0.26100-SP0`，AMD64） | Linux aarch64（DGX Spark） |
| Python | 3.12.7（Anaconda build） | 3.12.3 |
| NumPy | 2.3.5 | 2.3.5 |
| SciPy | 1.17.1 | 1.17.1 |
| LightGBM | 4.7.0 | 4.7.0 |
| Matplotlib | 3.11.2（仅用于 D 的图表脚本） | — |

- 获取方式：当前网络下 `git clone https://github.com/...` 被代理阻断（`CONNECT tunnel failed, 502`），改由 GitHub API 下载 PR 头分支 `feat/release-management`（`017ed3b3`）的源码包并解压到工作区 `OpenNLP/`。目录无 `.git` 历史，所有结论以该提交的树内容与 GitHub API 元数据为准。
- 虚拟环境：在工作区（仓库目录之外）用 Python 3.12 新建 `.venv-rank`，安装 `rerank/requirements.txt` 锁定的 `lightgbm==4.7.0 numpy==2.3.5 scipy==1.17.1`（另装 `matplotlib` 供绘图）。测试与脚本均在该干净环境中运行。

执行命令（从仓库根目录 `OpenNLP/` 运行）：

```bash
# 1. 发布与特征测试（与 A 交接中给出的命令一致）
../.venv-rank/Scripts/python.exe -m unittest -v rerank.test_release rerank.test_system.FeatureTests

# 2. D 独立复算（生成 domains.csv / paired.csv / error_analysis.csv / error_cases.csv / paired_tests.csv）
../.venv-rank/Scripts/python.exe reports/evaluation/evaluate.py

# 3. 统计检验独立入口（可单独运行）
../.venv-rank/Scripts/python.exe reports/evaluation/bootstrap.py

# 4. 提交格式检查器测试（18 项）
../.venv-rank/Scripts/python.exe -m unittest -v reports/evaluation/test_validate_submission.py

# 5. 由 CSV 生成图表与论文表格
../.venv-rank/Scripts/python.exe reports/evaluation/plot_results.py
../.venv-rank/Scripts/python.exe reports/evaluation/make_tables.py
```

## 2. 发布与特征测试结果

命令：`python -m unittest -v rerank.test_release rerank.test_system.FeatureTests`

```text
test_frozen_models_and_scorer (rerank.test_release.ReleaseTests) ... ok
test_published_tables (rerank.test_release.ReleaseTests) ... ok
test_asymmetric_overlap (rerank.test_system.FeatureTests) ... ok
test_constant_and_empty (rerank.test_system.FeatureTests) ... ok
test_remove_query_and_self (rerank.test_system.FeatureTests) ... ok
Ran 5 tests in 0.04s
OK
```

**5/5 PASS**，与 A 交接的“DGX Spark 环境下 5/5 PASS”一致；本次在 Windows x86_64 / Python 3.12.7 的独立干净环境中复现通过。

## 3. 哈希核对

对 `reports/release/release_manifest.json` 中的全部哈希逐项重算 SHA-256：

| 对象 | 清单值（前 16 位） | 复核结果 |
|---|---|---|
| `rerank/release/Main_20261223.txt` | `a62cc65b30bf60b9…` | 匹配 |
| `rerank/release/Main_20261224.txt` | `765f7a2909b8d32c…` | 匹配 |
| `rerank/release/Main_20261225.txt` | `4667544b843661c2…` | 匹配 |
| `rerank/release/index.json` | `002d632d7bff95e7…` | 匹配 |
| `rerank/evidence/20261223/selected.json` | `cdc9abe81f80915a…` | 匹配 |
| `baseline/vendor/score_runs.py` | `30d8c28e9fd13770…` | 匹配（`baseline/score.py` 内置常量一致） |

另核对模型文本结构：三个模型 `feature_names` 均为清单列出的 23 项且顺序一致（`base similarity rank neural logit bm title coverage rare phrase length relative_length question personal nearest close3 density support best_peer contained contains copies overlap`），`num_trees` 均为 160，与 `selected.json` 的 `groups/rounds/seeds` 一致。

`rerank/evidence/20261223/SHA256SUMS.txt` 中凡在公开仓库内存在的文件（`baseline/score.py`、`baseline/vendor/score_runs.py`）哈希均匹配；其余条目指向本地数据/缓存/完整 run（如 `data/raw/...`、`results/...`），不在公开仓库，无法在本机核对，属于预期。

## 4. 13 域独立复算

数据来源：`rerank/evidence/20261223/dev_queries.csv`（519 行，`(domain, qid)` 唯一，13 域）。口径：域内先对查询取算术平均，再对 13 域等权平均。完整逐域表见 `reports/evaluation/domains.csv`。

| 域 | 查询数 | Source | R3 | NoContext | Main | Main−R3 (pp) | Recall@100 | 召回失败 | 排序失败 | 排序成功 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bitcoin | 30 | 0.1789 | 0.2229 | 0.2025 | 0.2871 | +6.42 | 0.6961 | 2 | 11 | 17 |
| cardano | 15 | 0.1517 | 0.1839 | 0.2807 | 0.2608 | +7.68 | 0.6496 | 3 | 3 | 9 |
| economics | 25 | 0.1923 | 0.2485 | 0.2888 | 0.3638 | +11.53 | 0.6561 | 3 | 2 | 20 |
| genealogy | 35 | 0.2830 | 0.3081 | 0.2910 | 0.2853 | −2.27 | 0.5871 | 7 | 6 | 22 |
| history | 240 | 0.3049 | 0.3287 | 0.3963 | 0.4800 | +15.13 | 0.7892 | 10 | 26 | 204 |
| hsm | 45 | 0.3336 | 0.3430 | 0.3688 | 0.4107 | +6.77 | 0.7244 | 7 | 6 | 32 |
| iota | 3 | 0.7782 | 0.8261 | 0.7635 | 0.8407 | +1.47 | 1.0000 | 0 | 0 | 3 |
| law | 11 | 0.4482 | 0.4074 | 0.2959 | 0.4615 | +5.41 | 0.8864 | 1 | 2 | 8 |
| monero | 19 | 0.2151 | 0.2158 | 0.1893 | 0.3241 | +10.83 | 0.6667 | 2 | 6 | 11 |
| politics | 45 | 0.3709 | 0.4045 | 0.4130 | 0.4202 | +1.57 | 0.6859 | 5 | 7 | 33 |
| quant | 10 | 0.2140 | 0.1839 | 0.2108 | 0.3592 | +17.54 | 0.6667 | 2 | 0 | 8 |
| travel | 30 | 0.2101 | 0.2087 | 0.2237 | 0.3555 | +14.67 | 0.7222 | 3 | 8 | 19 |
| workplace | 11 | 0.2140 | 0.3460 | 0.4225 | 0.4979 | +15.19 | 0.8273 | 0 | 2 | 9 |
| **宏平均** | **519** | **0.299612** | **0.325195** | **0.334377** | **0.411301** | **+8.61** | **0.735209** | **45** | **79** | **395** |

与发布表的逐项比对（`evaluate.py` 检查 C03–C06，容差 1e-12）：

| 方法 | 逐题表复算宏平均 | dev_summary.csv | 绝对差 |
|---|---:|---:|---:|
| Source | 0.2996116854069724 | 0.2996116854069724 | 0.0 |
| R3 | 0.3251953942741667 | 0.3251953942741667 | 0.0 |
| NoContext | 0.3343770625505197 | 0.3343770625505197 | 5.6e-17 |
| Main | 0.4113007062372993 | 0.4113007062372993 | 0.0 |

- 逐域均值与 `dev_domains.csv` 最大差 1.1e-16；Main 逐域与 `metrics_dev.json` 的 `per_domain[*].ndcg@10` 差 0.0。
- `metrics_dev.json` 的宏平均 0.4113007062372993、全查询均值 0.419446669590832、file-rank 宏平均 0.4113007062372993、13 域、519 题均与复算一致。

## 5. Recall@100 一致性

- 519 行全部满足 `Source_recall == Main_recall`（不一致行数 = 0），符合“固定候选池只重排、不改变候选集合”的设计。
- 宏平均 Recall@100 = 0.7352085942490354，与 `dev_summary.csv` 的 `Source` 与 `Main` 的 `recall100` 完全一致；13 域逐域 Recall@100 与 `metrics_dev.json` 的 `recall@100` 最大差 0.0。
- 说明：查询级平均 Recall 为 0.7385276773835087，与域宏平均 0.7352085942490354 口径不同，报告与论文均使用后者（域内平均后再域间等权）。

## 6. 官方 scorer 诊断

来源：`rerank/evidence/20261223/metrics_dev.json`（由固定评分器 `baseline/vendor/score_runs.py` 生成，哈希见第 3 节）。

- 13 域 × 6 项诊断计数器（`malformed_lines`、`unknown_topics`、`duplicate_documents`、`unknown_documents`、`duplicate_ranks`、`rank_score_disagreements`）全部为 0。
- 13 域 `run_coverage` 均为 1.0，`unknown_docids_dropped` 均为 0，`num_topics` 与 `dev_domains.csv` 的查询数一致。
- 13 域 `max_official_file_rank_abs_diff` 均为 0.0，`file_rank_macro_ndcg@10` 与主口径一致（Main 无同分重排冲突）。
- 限制：本机没有原始 run/qrels，未重跑 `pytrec_eval`；以上核对的是仓库内已发布的评分器输出文件，而不是重新执行官方评分器。

## 7. 主比较统计检验独立复算

`bootstrap.py` 仅依据 `dev_queries.csv` 与公开协议（每域内有放回抽查询 10,000 次并重新 13 域等权平均；查询级符号翻转 10,000 次、双侧 +1 修正；三项主比较做 Holm 校正；随机种子 20261223），独立实现后与 `dev_pairs.csv` 逐字段比对：

| 对照 | Δ (pp) | 95% 配对 bootstrap 区间 (pp) | 提升域数 | 胜/平/负 | 符号翻转 p | Holm p | 去单域后 Δ 范围 (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Source | +11.17 | [8.57, 13.83] | 13 / 13 | 303 / 135 / 81 | 0.00010 | 0.00030 | [9.73, 12.08] |
| R3 | +8.61 | [6.36, 10.90] | 12 / 13 | 286 / 148 / 85 | 0.00010 | 0.00030 | [7.87, 9.52] |
| NoContext | +7.69 | [5.07, 10.43] | 11 / 13 | 247 / 172 / 100 | 0.00010 | 0.00030 | [6.95, 8.50] |

- 3 个对照 × 11 个字段（delta、low、high、p、holm、domains_up、wins、ties、losses、leave_one_min、leave_one_max）共 33 项，与 `dev_pairs.csv` 的**最大绝对差为 0.0**（完全复现）。
- `paired_tests.csv` 保存复算结果与 `published_max_abs_diff` 列；`paired.csv` 保存 3 × 519 = 1,557 行逐题配对记录（control、domain、qid、main、control_ndcg、diff、outcome），可逐行定位。
- 另核对 `train_val_pairs.csv` 的三项主比较与 README §3.3 文字一致：+8.30 [5.35, 11.27]、+5.28 [2.99, 7.69]、+3.81 [1.75, 5.94]（单位 pp）。

## 8. 错误分析（阶段四，基于逐题表可完成部分）

`error_analysis.csv`：

| 类别 | 判定方式 | 数量 | 占比 |
|---|---|---:|---:|
| 召回失败 | 前 100 无标注正例（`pool_hits == 0`） | 45 | 8.7% |
| 排序失败 | 前 100 有正例但前 10 无（`pool_hits > 0` 且 `Main == 0`） | 79 | 15.2% |
| 排序成功 | 前 10 至少一个正例（`Main > 0`） | 395 | 76.1% |
| 关系误降（代理） | NoContext 前十命中而 Main 未命中 | 9 | 1.7% |
| 新增前十命中 | NoContext 未命中而 Main 命中 | 39 | 7.5% |
| 净增前十命中 | 39 − 9 | 30 | 5.8% |

- 45 + 79 + 395 = 519；净增 30 = `hit10(Main) 395 − hit10(NoContext) 365`，与任务书给出的 45、79、395 以及“新增 39、丢失 9”完全一致。
- “关系误降”在公开轻量证据中只能做查询级代理统计；文档级“降低重复同时压低可见正例”的判断需要完整候选 run，标注为待 C/A 提供完整 run 后补充。
- 案例选择规则（`error_cases.csv`）：history 域内 `Main − R3` 最大与最小的两条查询，自动选出，无人工挑选：
  - `59309_621`：R3 0.1934 → Main 1.0000（Source 0.2044，NoContext 0.2184，pool_hits=2）；
  - `71507_211`：R3 0.6720 → Main 0.1413（Source 0.3501，NoContext 0.6364，pool_hits=3）。
  与 README §4.2 的两个案例及数值一致。

## 9. 公开证据数字与 README 声明抽查

以下 README/任务书数字均已由脚本或独立计算复核一致：

- §3.1 官方 dev 系统比较表 11 行（nDCG@10、MRR@100、Recall@100、前十命中数）与 `dev_summary.csv` 一致；`OfficialBM25` 的 file-rank 0.114674 与 score 口径 0.114688 的已知同分差异保留说明。
- §3.2 内部验证/官方 dev 表 9 行与 `train_val_summary.csv`、`dev_summary.csv` 一致（Main：0.370768 / 0.411301；NoContext：0.332698 / 0.334377）。
- §3.3 三项主比较差值、区间、提升域数、胜平负、Holm p 与复算一致（见第 7 节）；genealogy 为相对 R3 唯一退化域（0.3081 → 0.2853）；去任意单域后 R3 提升范围 7.87–9.52 pp。
- §4.1 高重合统计与 `audit.json` 一致：高重合组正例 213 / 19,197（1.11%），其余 1,005 / 32,703（3.07%）；前十位置 R3 2,070 / NoContext 1,793 / Main 488；高重合内正例 99 / 104 / 97；其他正例 522 / 569 / 709；正例合计 621 / 673 / 806；相对 NoContext 少 1,305 个高重合位置、高重合正例 −7、其他正例 +140、净增 +133。事后整组降权：R3 0.325195 → 0.357664，NoContext 0.334377 → 0.355642（`dev_summary.csv` 的 `R3Demote`、`NoContextDemote`）。
- §4.3 迁移压力测试 0.377127、history 0.480023 → 0.330722 与 `dev_domains.csv` 的 `Transfer` 列一致；共享候选文档 ID 13,938、共享正例 ID 3、同文查询 0、空池查询 45 与 `audit.json` 一致。
- §2.3 交叉验证数字：基础特征 0.256833、加入文本形式 0.280568、再加入内容联系 0.313885 与 `cv.csv` 对应行一致；最终折外宏平均 0.325777 与 `selection.csv` 最优行及 `fit.json` 一致。
- 未能从公开仓库复核的历史数字（依赖未公开的历史档案/完整缓存，报告中保持为“引用历史记录”）：§1 中 Q 线内部 `train_val` 的 +0.454 pp 与 Recall@100 −4.114 pp、旧时间证据实验 −0.036 pp [−0.122, +0.024]，以及完整 run 的端到端重放。

## 10. PR #5 三份新增文档逐项核对

### 10.1 `reports/release/release_manifest.json`

| 字段/声明 | 复核结果 |
|---|---|
| `release_branch` = `feat/main-reranker-release-20261223`，`git_commit` = `75a3b39b…` | 与 PR base SHA 一致 |
| `data_version` = RETECO v1.1，`data_revision` = `c21e10ba…` | 与任务书/README 一致 |
| `candidate_source` / `candidate_commit` | 与 README、QUICKSTART 一致 |
| `minilm.model` / `revision` / `local_snapshot_verification: "pending"` | 模型名与 revision 与 README 一致；快照校验如实标 pending，未夸大 |
| `reranker` / `algorithm` / `training_split` / `rounds` / `seeds` / `feature_groups` / `feature_names`（23 项） | 与 `selected.json`、三个模型文本、`learn.py` 一致 |
| `model_files`（3 个路径、SHA-256、`num_trees: 160`） | 3/3 哈希与树数核对通过 |
| `model_index_sha256`、`selected_config_sha256`、`scorer_sha256` | 全部匹配 |
| `validation_environment`（Linux aarch64、Python 3.12.3、LightGBM 4.7.0、NumPy 2.3.5、SciPy 1.17.1） | 依赖版本与 `rerank/requirements.txt` 一致；平台与 release_log 一致 |
| `development_results`（4 个方法、519 题、宏平均） | 与独立复算一致（差 ≤ 5.6e-17） |
| `data_files_verification: "pending"`、`hidden_test_result: null` | 如实标注未完成/未运行，符合“没有官方结果留空”的要求 |
| 敏感信息检查 | 未发现绝对路径、令牌、密码、私有标注或隐藏测试内容 |

### 10.2 `reports/release/rules.md`

与 RETECO 官网核对（2026-12-25 访问 `participate.html`、`timeline.html`、`task.html`）：

| rules.md 条目 | 官网现状 | 结论 |
|---|---|---|
| 正式评测开始 2027-01-10 | Evaluation window opens 10 Jan 2027 | 一致 |
| 正式截止不晚于 2027-01-31、具体时间待公布 | closes no later than 31 January 2027；exact date TBA | 一致 |
| 系统论文 2027-02、录用 2027-03、终稿 2027-04（暂定） | FEB / MAR / APR 2027 tentative | 一致 |
| 主指标 nDCG@10，域内平均再 13 域等权，未覆盖计零，score 降序为准，六列 TREC | 官网一致（pytrec_eval ndcg_cut_10；missing queries zero；score order，rank column not used） | 一致 |
| 必须使用组织方语料；允许外部模型/API 但须披露；允许 query-side guidance；禁止推断/重建/人工标注隐藏标签 | 官网一致 | 一致（建议补充两处，见第 11 节） |
| 参赛指南/时间表/任务说明/仓库/数据集五个来源链接 | 均可对应官网页面 | 一致 |

### 10.3 `reports/release/release_log.md`

- 工作分支、基准提交、环境版本、验证结果（模型哈希、23 特征、160 轮、评分器哈希、5/5 测试、dev 0.4113007062372993）与本次复核一致。
- “已完成公开仓库敏感文件名初步筛查”：本次另行扫描了仓库内绝对路径/令牌/私钥/大文件，未发现原始语料、qrels、凭据或隐藏测试内容；公开目录仅含代码、模型文本、评分器、轻量证据与文档。
- “待完成”列表（数据与 MiniLM 快照校验、全流程独立复现、主备演练、正式规则更新与提交验收、成员 D 独立复核）与 `release_manifest.json` 的 pending 字段一致；本次复核完成其中“成员 D 独立复核”一项。

## 11. 发现与建议（不阻塞 PR #5）

1. **环境说明不一致（文档层面）**：`rerank/QUICKSTART.md` 第 1 步使用 `py -3.11 -m venv .venv-rank`，而 `rerank/requirements.txt` 注释写 “Python 3.11”，`release_manifest.json` 与 `release_log.md` 记录验证环境为 Python 3.12.3。本次实测 Python 3.12.7（Windows）下 5 项测试通过，依赖版本一致；建议 A 在 QUICKSTART 中注明“Python 3.11/3.12 均可，已验证版本为 3.12.3”，避免新成员误以为必须 3.11。
2. **`rules.md` 两处可补充的官方条款**：官网明确禁止用外部检索集合替换或扩充官方语料（“Do not replace or augment that corpus with an external retrieval collection for an official run”），以及隐藏标签条款包含“share”（“infer, manually label, share, or reconstruct”）；当前 `rules.md` 写了“禁止推断、重建或人工标注隐藏测试标签”，建议补上“分享”与“不得用外部语料替换/扩充官方语料”。均属补充，不影响现有结论。
3. **待定项保持待定**：`data_files_verification`、`minilm.local_snapshot_verification`、正式提交次数/平台/时区/论文确切截止等仍为 pending；这些需要本地数据与官方后续公告，公开仓库无法验证，不应在论文或交接中写成已完成。
4. **分支流向提示**：PR #5 的目标分支是 `feat/main-reranker-release-20261223`，不是 `main`；当前 `main` 落后发布分支 6 个提交（PR #5 合并后为 7 个）。PR #5 合并只更新发布分支，发布分支合入 `main` 仍需 A 另行走 PR 并保留回滚点。
5. **统计口径提示**：所有区间条件于固定模型，不覆盖选型/重训不确定性；dev 历史已被查看，论文与报告均不得写成盲测或 hidden test 成绩（论文初稿已按此标注）。

## 12. 结论

- **PR #5 复核意见：通过（Approve）**。PR #5 仅新增 `release_manifest.json`、`rules.md`、`release_log.md` 三份文档，不改变系统输出；其可验证声明（提交号、数据版本、候选来源、模型/评分器哈希、23 特征、160 轮、5/5 测试、dev 0.4113007062372993）全部复核通过，`rules.md` 与官网一致。
- **发布状态：仍为 `Development / Pending Review`**。原因：数据与 MiniLM 快照校验、全链路独立复现、主备系统演练、正式提交包验包与官方成绩归档尚未完成。
- **是否允许正式提交：否**。待完成项见 `D_HANDOFF.md` 的交接字段与“待办/阻塞项”一节。

## 13. 本次复核产物

| 文件 | 说明 |
|---|---|
| `reports/evaluation/replay.md` | 本报告 |
| `reports/evaluation/domains.csv` | 13 域逐域表（4 方法、Main−对照差值、Recall、错误计数） |
| `reports/evaluation/paired.csv` | 3 × 519 逐题配对表（control、domain、qid、diff、outcome） |
| `reports/evaluation/paired_tests.csv` | 三项主比较统计复算表（含与发布表最大差） |
| `reports/evaluation/error_analysis.csv` | 查询级错误分类与前十命中变化 |
| `reports/evaluation/error_cases.csv` | 按固定规则选出的正反案例 |
| `reports/evaluation/evaluate.py` / `bootstrap.py` | 独立复算脚本（仅标准库 + NumPy，12 项检查全过） |
| `reports/evaluation/plot_results.py` + `figures/` | 由 CSV 生成的 3 张图（PNG + PDF） |
| `reports/evaluation/validate_submission.py` + `test_validate_submission.py` | 提交格式检查器与 18 项测试 |
| `reports/evaluation/make_tables.py` + `paper/tables/` | 由 CSV/JSON 生成的论文 LaTeX 表格 |
| `reports/evaluation/D_HANDOFF.md` | 独立复现报告与给 A 的交接意见 |
| `paper/main.tex`、`paper/sources.bib`、`paper/main.pdf` | 英文开发集初稿；已用 MiKTeX 25.12 编译为 11 页 PDF（LaTeX/BibTeX 警告 0） |
