# Main 开发集全链路独立复现（2026-12-29，第二台机器）

**结论**　在 Windows 10 x86_64 + RTX 4060 上，从 `feat/reasonir` 的 q512/d512 dev 候选出发，用发布版三个模型与固定评分器重跑「MiniLM 神经分 → 23 维特征 → 三模型重排 → 评分 → 验包」全链路，得到

- 13 域宏平均 nDCG@10 = **0.4113007062372993**，与发布值差 0；
- 13 域逐域最大绝对差 **1.11e-16**；
- 519 题逐题 nDCG@10 与 `rerank/evidence/20261223/dev_queries.csv` 的 `Main` 列最大差 **0.0**（519/519 一致）；
- 提交格式检查器结果 **ACCEPTED**：13 域 519/519 题、51 900 行、errors 0、warnings 0。

**复现范围（不能跳过边界）**

- 本机没有 8B ReasonIR 模型和文档向量索引，**未重跑首阶段查询编码与全库检索**。候选直接取自 `feat/reasonir` 固定提交 `5fb7102` 的存档 run（`results/reasonir/supplement_20261210/dev_q512_d512`）。该存档 run 在本机重评得 0.2996116854069724，与发布表 Source 一致。
- 复现对象是**固定候选池上的重排链**（C2 口径）。它不证明首阶段 `retrieve.py --backend reasonir` 在新查询上可用，也不产生任何隐藏测试成绩。
- 所有数值均为官方 **dev** 结果；dev 已被项目多次查看，不是盲测。

## 1 环境

| 项 | 值 |
|---|---|
| 机器 | Windows 10（10.0.19045）AMD64，NVIDIA GeForce RTX 4060 8 GB |
| 重排/特征/测试环境 `.venv-rank` | Python 3.13.14，numpy 2.3.5，scipy 1.17.1，lightgbm 4.7.0，pytrec-eval-terrier 0.5.11 |
| 神经推理环境（复用本地 RETECO venv） | Python 3.13.14，torch 2.14.1+cu126（CUDA），transformers 5.14.1 |
| 与原验证机的差异 | 原机为 Linux aarch64 / Python 3.12.3 / torch 2.5.1+cu121（见 QUICKSTART）；本机 Python 3.13、torch 2.14、Windows，属跨平台版本差异，结果逐位一致 |
| 数据 | 本地 RETECO v1.1 `track1_tempo`，revision `c21e10ba8aa60eaa201f60fc4604364469c5ec17`，156 个文件按 `data/metadata/reteco_v11/data_validation.json` 的 SHA-256 逐文件核对：**156/156 通过** |
| MiniLM 快照 | `cross-encoder/ms-marco-MiniLM-L6-v2` @ `233902d25c440f23af6f7d6e94d2946bac0bee0a`，按 `release_manifest.json` 的 6 个 SHA-256 核对：**6/6 通过**（`minilm/`） |
| 发布模型 | `rerank/release/Main_20261223/24/25.txt`（由 `test_release` 校验哈希） |

## 2 输入候选

```bash
git archive 5fb710288e24951f399ef7b86dc344110faf3131 \
  results/reasonir/supplement_20261210/dev_q512_d512 | tar -x -C pool_export
# 整理为 <runs>/track1_tempo/<domain>/run_1a_dev.trec 供评分器使用，并整理为
# <runs>/<domain>/run_1a_dev.trec 供 rerank 入口使用
```

13 域、519 题、51 900 行。源池 13 个文件哈希见 `evidence/source_pool_sha256.txt`。用固定评分器 `baseline/vendor/score_runs.py` 重评源池：`0.2996116854069724`（与 `release_manifest.json → development_results.scores.Source` 一致）。

## 3 运行命令与耗时

环境变量（值均为绝对路径；`RETECO_RUNS` 指向含 `<domain>/run_1a_dev.trec` 的目录）：

```powershell
$env:RETECO_DATA   = '<...>/reteco_data/track1_tempo'
$env:RETECO_RUNS   = '<work>/pool/track1_tempo'
$env:RETECO_MODELS = '<repo>/rerank/release'
$env:RETECO_OUT    = '<work>/runs/repro_dev'
$env:RETECO_MINILM = '<work>/minilm'
$env:HF_HUB_OFFLINE = '1'
```

| 步骤 | 命令 | 解释器 | 耗时 | 实测 |
|---|---|---|---|---|
| 神经分 | `python -m rerank.neural dev` | 神经环境 | 184.65 s | 51 900 对；GPU 峰值显存 670 594 560 B（约 640 MiB） |
| 特征 | `python -m rerank.features dev` | `.venv-rank` | 20.30 s | 519 题，24 列（23 模型特征 + year_match） |
| 重排 | `python -m rerank.system infer dev` | `.venv-rank` | 0.284 s | 输出 `runs/Main/<domain>/run_1a_dev.trec` 13 个，51 900 行 |
| 评分 | `python baseline/vendor/score_runs.py --data <reteco_data> --runs <.../repro_runs> --subtrack 1a --split dev` | `.venv-rank` | 约 10 s | macro 0.4113007062372993 |
| 验包 | `python reports/evaluation/validate_submission.py --runs <.../runs/Main> --data <reteco_data> --split dev --expected-depth 100` | `.venv-rank` | 约 10 s | ACCEPTED |

## 4 正式入口 `rerank/run.ps1` 的复跑

修复 PowerShell 5.1 子进程 stderr 问题后（见 `INTEGRATION_LOG.md` §3），按 `rerank/QUICKSTART.md` 用 `rerank/run.ps1` 在**新输出目录** `runs/repro_dev_entry` 完整重跑一次：

```powershell
.\rerank\run.ps1 -Split dev -Runs '<work>\pool\track1_tempo' -Python '<work>\.venv-rank\Scripts\python.exe' `
  -FeaturePython '<work>\.venv-rank\Scripts\python.exe' -NeuralPython '<...>\reteco\.venv\Scripts\python.exe' `
  -Data '<...>\reteco_data\track1_tempo' -Output '<work>\runs\repro_dev_entry'
```

- 退出码 0，脚本自行打印输出路径；特征步 26.87 s，重排步 0.312 s。
- 与手动分步结果比对：`runs/Main` 13 个 TREC **逐字节相同**；`dev.npz` 相同；`dev.ce.gz` 因 gzip 头 mtime 不同字节不同，解压后内容 SHA-256 相同（`a041f5be…`）；评分 macro 同为 0.4113007062372993。
- 说明：`rerank/run.ps1` 在修复前无法在 PowerShell 5.1 完成神经步，此项同时也验证了修复。

## 5 结果对照

| 域 | 题数 | 复现 Main | 发布 Main | 绝对差 |
|---|---:|---:|---:|---:|
| bitcoin | 30 | 0.2870936326 | 0.2870936326 | 0.00e+00 |
| cardano | 15 | 0.2607670720 | 0.2607670720 | 0.00e+00 |
| economics | 25 | 0.3638192161 | 0.3638192161 | 0.00e+00 |
| genealogy | 35 | 0.2853270124 | 0.2853270124 | 5.55e-17 |
| history | 240 | 0.4800229460 | 0.4800229460 | 0.00e+00 |
| hsm | 45 | 0.4106881525 | 0.4106881525 | 0.00e+00 |
| iota | 3 | 0.8407141068 | 0.8407141068 | 0.00e+00 |
| law | 11 | 0.4615257286 | 0.4615257286 | 1.11e-16 |
| monero | 19 | 0.3241057954 | 0.3241057954 | 0.00e+00 |
| politics | 45 | 0.4202156837 | 0.4202156837 | 0.00e+00 |
| quant | 10 | 0.3592342208 | 0.3592342208 | 0.00e+00 |
| travel | 30 | 0.3554616604 | 0.3554616604 | 0.00e+00 |
| workplace | 11 | 0.4979339539 | 0.4979339539 | 0.00e+00 |
| **macro** | **519** | **0.4113007062372993** | **0.4113007062372993** | **0** |

逐题：519/519 题与 `dev_queries.csv` 的 `Main` 列在 1e-12 容差内一致（最大差 0.0）；无缺失题。

提交格式检查：`evidence/validation_summary.json`，`summary = {domains: 13, expected_queries: 519, queries_present: 519, total_rows: 51900, errors: 0, warnings: 0}`，判定 `ACCEPTED`。

## 6 证据与哈希

`evidence/` 下为本轮生成并提交的小文件（大文件与完整 run 不入库，工作区 `runs/`、`pool/` 为本地副本）：

| 文件 | 内容 |
|---|---|
| `repro_summary.json` | 机器可读汇总：环境、耗时、逐域、逐题、输出对象哈希 |
| `source_pool_sha256.txt` | 13 个源候选 run 的 SHA-256 |
| `repro_runs_sha256.txt` | 13 个复现 Main run 的 SHA-256 |
| `repro_artifacts_sha256.txt` | `dev.ce.gz` / `dev.npz` / `dev.raw.npy` 的 SHA-256 |
| `validation_summary.json` | 验包器输出的精简版（逐域计数） |
| `test_results.txt` | 整合树全部单测与 D 独立复算日志 |
| `data_verify.json`、`minilm_verify.json` | 本地数据 156 文件与 MiniLM 6 文件哈希核对结果 |

核验脚本见 `tools/verify_local_data.py`、`tools/verify_minilm.py`、`tools/build_repro_evidence.py`（只读本地产物，无凭据）。

## 7 对验收的意义与遗留

- 对应路线图 **C2（重排推理适配）**与 **C5（第二人/第二环境独立复现）**：重排链在陌生分片名 `dev`、全新输出目录、无标签读取路径下运行成功，结果与冻结版逐位一致，且真实产物首次通过 D 的验包器（0 error / 0 warning）。
- 对应 **C4（全链路演练）**：只覆盖「已有候选 → 特征 → 重排 → 验包」；**首阶段新查询召回**（`retrieve.py --backend reasonir`）仍未运行，所需 8B 模型、文档向量缓存与 DGX 机器在 B/原运行方处，是本轮未关闭的唯一主路径阻塞。
- 备用召回（B 的 BM25 后端）已在 B 机器完成 dev 全域 519×100 演练；本轮未在其候选上套用 Main 模型——Main 训练分布是 ReasonIR 池，套用不构成有效成绩，也会混淆口径。
