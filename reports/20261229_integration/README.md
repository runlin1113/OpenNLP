# 2026-12-29 整合、复现与下一阶段清单

**分支**　`integration/release-20261229`（基于 `fix/release-phase1-followup` @ `e70acc1`，合并 B、C 两分支）
**用途**　把 12 月下旬分散在 5 个分支上的交付收拢为一个可复核候选；补一次独立环境复现；清点 1 月 10 日前的缺口。**不替代发布分支，待 B/C/D 审核。**

## 1 文件索引

| 文件 | 内容 |
|---|---|
| `CHANGE_AUDIT.md` | 自 12-19 快照以来的远程分支/PR 变化、各分支产出、发现的 6 个问题 |
| `INTEGRATION_LOG.md` | 合并顺序、`TEAM_HANDOFF.csv` 冲突解决规则、`rerun/run.ps1` 修复说明、审核建议 |
| `TEST_REPORT.md` | 整合树 41 项单测、D 独立复算 12 项、数据与模型校验、真实产物验包 |
| `REPRO_MAIN_DEV.md` | 第二环境端到端复现 Main dev 0.411301（逐题、逐域、耗时、哈希、边界） |
| `FAIR_SEARCH_RUN_20261229.md` | C 协议 18 个配置实跑结果、选型、train_val/dev 评估与解释边界 |
| `evidence/` | 小体积 JSON/TXT 证据（汇总、逐域、逐题、哈希、日志、测试输出） |
| `tools/` | 只读校验与评估脚本（数据哈希、MiniLM 哈希、证据打包、v2 配置评估） |

另见 `reports/20261229_p4_p5_controls/`：P4 两个强对照实跑（预注册协议、108 配置网格、选参、两个 dev run、指标）与 P5 新检验族统计（`paired.csv`、`domains.csv`、`leave_one_domain_out.csv`、`stats_summary.*`）。

## 2 本轮结论

1. **仓库变化**：`main` 未动；12 月系统工作在 `feat/main-reranker-release-20261223`。PR #5、#6 已并入发布线，PR #7（文档核验，`e70acc1`）可合并但无人审核；B、C 两个分支 12-28 推送后没有 PR，二者都改了 `docs/TEAM_HANDOFF.csv` 导致合并冲突（已按行级并集解决）。
2. **整合树状态**：`fix` + B + C 合并后只冲突 `TEAM_HANDOFF.csv` 一处；C 对 `learn.py` 的 `num_leaves` 参数化未改变发布模型（`test_release` 哈希与逐位输出校验通过）。41 项单测、12 项独立复算全部通过。
3. **修复一个真实入口缺陷**：`rerank/run.ps1` 在 Windows PowerShell 5.1 下会因 `transformers` 写 stderr 的进度条而在神经步误中止。用 `Invoke-NativeStep` 改为按退出码判失败，重跑全链路通过，结果与手动链路一致。
4. **全链路复现**：本地数据 156/156、MiniLM 6/6 哈希通过；从 `feat/reasonir` 的 q512/d512 dev 候选出发，Main 复现为 **0.4113007062372993**（宏平均差 0，逐域最大 1.1e-16，逐题 519/519 一致），真实产物通过 D 的验包器（13 域 519/519 题、51 900 行、0 error 0 warning）。
5. **公平调参实跑**：C 的 18 组配置（5 折 × 3 种子）已跑完。两组方法按同一规则各选 5 叶/480 轮；在 dev 上 Main(5/480)=0.404896 对 NoContext(5/480)=0.337187，差 **+0.0677**，与发布配置 9/160 的 +0.0769 同量级。独立调参没有让 Main 超过冻结配置（dev −0.0064），“收益只是调参更多”的解释得不到支持。

## 3 到 2027-01-10 的剩余清单

| 优先 | 事项 | 负责人 | 现状 | 完成判据 |
|---|---|---|---|---|
| P0 | **首阶段 ReasonIR 新查询召回实跑**（`retrieve.py --backend reasonir`，陌生分片名，不读 qrels） | B + 原 DGX 运行方 | **未运行**；本机无 8B 模型与文档向量索引，本轮未伪造 | 13 域候选、运行日志、资源记录；A 冻结 Primary |
| P0 | 审核并合并 PR #7、本整合 PR | D（数字/验收）、B（接口）、C（模型行为） | 整合 PR #8 已开（<https://github.com/runlin1113/OpenNLP/pull/8>，已请求 `shirako06`、`KalokLee1226` 审核）；PR #7 无 reviewer | 至少 1 名非作者 approve 后合并；`TEAM_HANDOFF.csv` 验收状态由验收人更新 |
| P1 | 主备系统演练与冻结（C6） | A，B 协助 | Backup B（BM25 备用召回）B 已实跑 dev 519×100 且自检 ACCEPTED；**Backup A（同池固定融合备份）未演练** | `fallback.md` 三系统各行有实跑日志与放行；写明切换条件 |
| P1 | P4 两个强对照在真实候选上重放（MMR、阈值降权） | C，D 评分 | **12-29 晚已完成**：预注册（`9638956`）后实跑；dev 阈值降权 0.366788（+2.96pp，Holm 0.0009）、MMR 0.345713（+0.85pp，Holm 0.0207）；Main_v2 仍领先两者 +3.81 / +5.92pp。见 `reports/20261229_p4_p5_controls/` | 已具备：各自 run（gzip）、参数曲线（OOF+dev）、同池 nDCG 与前十正例/重复损失；待 D 验收 |
| P1 | P5 新检验族统计（v2 配置的配对区间/置换/Holm） | D | **12-29 晚已完成**：复用 `reports/evaluation/bootstrap.py`；旧族锚点差 0.0、与官方评分差 1.1e-16、45 零命中题保留；新族 6 比较 + 4 敏感性单列。见 `reports/20261229_p4_p5_controls/` | 已具备：`paired.csv`、`domains.csv`、`leave_one_domain_out.csv`、`stats_summary.csv/.json`；待 D 验收 |
| P1 | 论文并入公平调参与对照结果，完成 dev 集稿（P9） | D 执笔，C 审方法，A 审主张 | 初稿 11 页围绕冻结 Main；未含 v2 | 每项主张有匹配对照；表格由脚本生成 |
| P2 | Backup B 交付补齐（若作为正式备份） | B | 候选格式与验包已过；无独立复跑记录 | A 复跑一域并记录 |
| 等官方 | 正式 test 规则、平台、限次、时区、论文截止 | A 跟踪 | 待定项见 `rules.md` §5 | 规则快照更新并重验 |
| 课程 | 开题/结题材料对齐竞赛进展 | 全组 | 结题报告需 ACL/ICLR 模板与消融；本轮已补公平调参 | 组内审核后提交 |

## 4 复跑入口

```powershell
# 无数据/GPU 的快速自检
..\..\.venv-rank\Scripts\python.exe -m unittest -v rerank.test_release rerank.test_system.FeatureTests rerank.test_controls rerank.test_fair_protocol

# 数据与 MiniLM 哈希（把路径换成本机位置）
..\..\.venv-rank\Scripts\python.exe reports/20261229_integration/tools/verify_local_data.py <.../track1_tempo>
..\..\.venv-rank\Scripts\python.exe reports/20261229_integration/tools/verify_minilm.py <.../minilm>

# 复现 Main dev 的完整命令见 REPRO_MAIN_DEV.md §3–4
```

大文件（候选池、特征缓存、模型文本、完整 run）不出现在本目录；仓库只保存摘要、哈希与可重跑脚本。
