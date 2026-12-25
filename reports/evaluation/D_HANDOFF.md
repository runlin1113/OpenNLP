# 成员 D 独立复现报告与交接意见（D_HANDOFF）

- 编写人：成员 D（评测、统计、论文与交付验收）
- 日期：2026-12-25
- 对应任务书：`docs/member_guides/member_D_evaluation_paper.md`
- 对应交接：成员 A 第一阶段交接（PR #5，头提交 `017ed3b3fa82b9a89bda25d991aa00e7a2bc4452`，基准 `75a3b39b4912be525b4bb0ff02a1133e78239518`）

## 1. 复现结论

在独立干净环境（Windows 11 x86_64，Python 3.12.7，LightGBM 4.7.0，NumPy 2.3.5，SciPy 1.17.1）中，对 PR #5 头提交 `017ed3b3` 的公开仓库完成以下独立复现，全部通过：

| 复现项 | 命令 | 结果 |
|---|---|---|
| 发布与特征单元测试 | `python -m unittest -v rerank.test_release rerank.test_system.FeatureTests` | **5/5 PASS**（约 0.04 s） |
| 发布清单哈希核验 | `evaluate.py` 前的只读核对 / `test_release` | 3 个模型、`index.json`、`selected.json`、评分器共 6 项 SHA-256 **全部匹配** |
| 13 域宏平均与逐域复算 | `python reports/evaluation/evaluate.py` | **12/12 检查 PASS**；四个方法宏平均与 `dev_summary.csv` 最大差 5.6e-17 |
| Recall@100 一致性 | 同上（检查 C07） | 519/519 行 `Source_recall == Main_recall`；宏平均 0.7352085942490354 一致 |
| 官方 scorer 诊断 | 同上（检查 C10，读取 `metrics_dev.json`） | 13 域 × 6 项诊断全 0，coverage 1.0，未知文档丢弃 0，file-rank 差 0 |
| 主比较统计复算 | `python reports/evaluation/bootstrap.py` | 3 对照 × 11 字段 = **33 项与 `dev_pairs.csv` 完全一致（最大差 0.0）** |
| 错误分类与案例规则 | `evaluate.py`（`error_analysis.csv`、`error_cases.csv`） | 45 / 79 / 395；+39 / −9 / 净增 30；两个案例与 README §4.2 一致 |
| 提交格式检查器 | `python -m unittest -v reports/evaluation/test_validate_submission.py` | **18/18 PASS**（覆盖五类反例 + 合法包 + 扩展拒绝类） |
| 图表与论文表格 | `plot_results.py`、`make_tables.py` | 3 张图（PNG+PDF）、6 个 LaTeX 表格全部由 CSV/JSON 生成 |

**未在本机执行的项目**（缺少公开仓库之外的输入，见第 6 节）：原始数据与 MiniLM 快照校验、官方评分器在真实 run 上的重跑、端到端全链路推理重放、正式提交包验包、官方成绩归档。

## 2. 复现环境

| 项目 | 值 |
|---|---|
| 仓库获取 | GitHub API 源码包（`feat/release-management` @ `017ed3b3fa82b9a89bda25d991aa00e7a2bc4452`）；当前网络 `git clone` 被代理阻断（502），目录无 `.git` 历史 |
| 操作系统 | `Windows-11-10.0.26100-SP0`，AMD64 |
| Python | 3.12.7（Anaconda build，MSC v.1929 64-bit） |
| 虚拟环境 | 工作区 `../.venv-rank`（位于仓库目录之外，避免污染工作树） |
| 依赖 | `lightgbm==4.7.0`、`numpy==2.3.5`、`scipy==1.17.1`（与 `rerank/requirements.txt` 一致）；另装 `matplotlib==3.11.2` 仅用于 D 的图表脚本 |
| LaTeX | MiKTeX 25.12（MiKTeX-pdfTeX 4.23，`AutoInstall=1`），用于编译论文 PDF |
| 存储位置 | MiKTeX 程序与本机 MiKTeX 用户数据/配置、pip 缓存、matplotlib 缓存、临时目录经 NTFS 目录联接（junction）统一存放于 `D:\dev-cache\`，C 盘原路径仅保留联接 |
| 安装方式 | `python -m venv .venv-rank` 后 `pip install lightgbm==4.7.0 numpy==2.3.5 scipy==1.17.1 matplotlib`（经阿里云 PyPI 镜像；官方源在本机单线程约 25 KB/s） |

环境差异说明：A 的验证环境为 DGX Spark / Linux aarch64 / Python 3.12.3；本次为 Windows x86_64 / Python 3.12.7。依赖版本完全相同，属于跨平台第二人干净环境复现。5 项测试与全部数值复算结果与 A 的记录一致，未观察到平台导致的数值差异。

## 3. 复现步骤

从仓库根目录 `OpenNLP/` 运行：

```bash
# 1) 5 项发布/特征测试
../.venv-rank/Scripts/python.exe -m unittest -v rerank.test_release rerank.test_system.FeatureTests

# 2) D 独立复算（12 项检查，生成 domains.csv / paired.csv / paired_tests.csv / error_analysis.csv / error_cases.csv）
../.venv-rank/Scripts/python.exe reports/evaluation/evaluate.py

# 3) 统计检验独立入口
../.venv-rank/Scripts/python.exe reports/evaluation/bootstrap.py

# 4) 提交格式检查器测试（18 项）
../.venv-rank/Scripts/python.exe -m unittest -v reports/evaluation/test_validate_submission.py

# 5) 图表与论文表格
../.venv-rank/Scripts/python.exe reports/evaluation/plot_results.py
../.venv-rank/Scripts/python.exe reports/evaluation/make_tables.py
```

真实提交包就绪后，格式验收命令为（需要本地 RETECO v1.1 数据与 B 的候选/重排输出）：

```bash
python reports/evaluation/validate_submission.py --runs <runs>/<method> --data <reteco_v1.1> --split dev --expected-depth 100 --report validation_report.json
```

## 4. 已核对的版本与哈希

| 对象 | 值 | 状态 |
|---|---|---|
| PR #5 头提交 | `017ed3b3fa82b9a89bda25d991aa00e7a2bc4452` | 与 GitHub API 一致 |
| 发布基准提交 | `75a3b39b4912be525b4bb0ff02a1133e78239518` | 与 PR base / manifest 一致 |
| 数据版本 | RETECO v1.1，revision `c21e10ba8aa60eaa201f60fc4604364469c5ec17` | 清单与文档一致；原始数据文件本机未持有，未校验 |
| 候选来源 | ReasonIR q512/d512 Top100，commit `5fb710288e24951f399ef7b86dc344110faf3131` | 清单/文档一致；原始候选本机未持有，未校验 |
| MiniLM 快照 | `cross-encoder/ms-marco-MiniLM-L6-v2` @ `233902d25c440f23af6f7d6e94d2946bac0bee0a` | 清单标 pending；本机未持有快照，未校验 |
| 三个模型 | `Main_20261223.txt` / `Main_20261224.txt` / `Main_20261225.txt` | 3/3 SHA-256 匹配，160 棵树，23 特征顺序一致 |
| 模型索引 / 选中配置 / 评分器 | `index.json` / `selected.json` / `baseline/vendor/score_runs.py` | 3/3 SHA-256 匹配 |

## 5. 异常与差异记录

1. 数值差异：**无**。所有可复算数字与发布表最大差 ≤ 1.1e-16（浮点求和顺序），主比较统计与 `dev_pairs.csv` 差值为 0.0。
2. 环境差异：见第 2 节（平台与 Python 小版本不同，依赖锁定版本一致）。
3. 仓库获取异常与提交方式：`git clone` 因代理 502 失败，改用 GitHub API tarball；因此本地工作目录无 `.git` 历史。交付文件由成员 D 通过 GitHub API 写入其账号 fork 的分支 `docs/d-evaluation-phase1`（基于发布分支 `75a3b39`，仅新增 `reports/evaluation/` 与 `paper/`），并向上游发布分支发起 PR；未直接改动上游分支。上游写权限若未授予，则由 A 按 fork PR 流程合并。
4. `rerank/QUICKSTART.md` 写 `py -3.11`，`requirements.txt` 注释写 Python 3.11，而 manifest/release_log 为 Python 3.12.3；本次在 3.12.7 实测通过，建议 A 统一文档说明（不阻塞）。
5. `rules.md` 相对官网漏写两处条款（外部检索集合不得替换/扩充官方语料；隐藏标签禁止“分享”），建议补充（不阻塞）。
6. `main` 分支当前落后 `feat/main-reranker-release-20261223` 6 个提交（PR #5 合并后 7 个）；PR #5 只更新发布分支，发布分支合入 `main` 需另行 PR。
7. 磁盘迁移：因 C 盘仅余约 18.6 GB，已将 MiKTeX 程序（约 1.0 GB）、MiKTeX 用户数据（编译后约 28 MB）、MiKTeX 配置、pip 缓存、matplotlib 缓存从 C 盘迁至 `D:\dev-cache\` 并建立目录联接，用户级 `TEMP`/`TMP` 指向 `D:\dev-cache\temp`；迁移前后文件数与字节数逐一核对一致，MiKTeX 经联接正常工作。回退方法：删除 C 盘联接后把 `D:\dev-cache\<子目录>` 移回原路径。
8. 论文编译：`paper/main.tex` 经 `pdflatex → bibtex → pdflatex ×2` 生成 `paper/main.pdf`（11 页，A4）；修正过长标识符断行与错误分析表列宽后，LaTeX 日志无 Overfull/Underfull/未定义引用，BibTeX 0 警告。编译中间文件（aux/log/blg/out/bbl）已清理，PDF 与源文件保留。

## 6. 待完成 / 阻塞项

| 事项 | 原因 | 所需输入/负责人 | 建议节点 |
|---|---|---|---|
| 原始数据文件与下载哈希校验 | 公开仓库不含 `data/raw/reteco_v1.1`；`release_manifest.json` 标 pending | 本地 RETECO v1.1 数据；A/B | 2027-01-04 前 |
| MiniLM 本地快照校验 | 公开仓库不含 `.local/minilm` 快照 | 快照文件与 revision；B | 2027-01-04 前 |
| 端到端全链路独立复现（含官方 `pytrec_eval` 重跑） | 需要原始语料/qrels、ReasonIR Top100 候选、MiniLM 快照与 GPU/特征环境 | B 的演练包、C 的特征缓存；D 执行 | 2027-01-04 至 01-08 |
| 提交格式检查器对真实提交包验包 | 正式提交包尚未生成；当前仅在合成夹具上通过 18 项测试 | B 的演练包（13 域 51,900 行）；D 执行 | 2027-01-04 至 01-08 |
| 接收 C 的新实验并按统一 scorer 评分 | C 尚未交付新 run/配置 | C 的 `protocol_v2.md`、`search.csv`、run 文件 | 2027-01-03 后 |
| 文档级“关系误降”归因 | 需要完整候选 run（公开证据只有逐题 nDCG/Recall） | C/A 提供完整 run | 2027-01-03 后 |
| 主备系统演练与冻结 | 需 Backup A（同池固定融合）与 Backup B（独立 BM25）实际运行日志 | A/B | 2027-01-08 |
| 正式规则更新与提交验收、官方成绩归档 | 官方后续公告与平台回执未发布 | A；D 复核 | 按官方通知 |

## 7. 交付物索引

| 交付物 | 路径 | 状态 |
|---|---|---|
| 评分复核报告 | `reports/evaluation/replay.md` | 完成 |
| 逐域 / 逐题配对表 | `reports/evaluation/domains.csv`、`paired.csv`、`paired_tests.csv` | 完成（脚本生成） |
| 错误分析表与案例 | `reports/evaluation/error_analysis.csv`、`error_cases.csv` | 完成（代理口径已注明） |
| 统计脚本 | `reports/evaluation/evaluate.py`、`bootstrap.py` | 完成，独立实现（仅标准库 + NumPy） |
| 图表脚本与图 | `reports/evaluation/plot_results.py`、`figures/fig_*.{png,pdf}` | 完成 |
| 提交格式检查器与测试 | `reports/evaluation/validate_submission.py`、`test_validate_submission.py` | 完成，18/18 PASS |
| 论文表格生成脚本与表格 | `reports/evaluation/make_tables.py`、`paper/tables/tab_*.tex` | 完成 |
| 论文初稿 | `paper/main.tex`、`paper/sources.bib`、`paper/main.pdf` | 完成：英文开发集初稿已编译为 11 页 PDF（LaTeX/BibTeX 警告 0） |
| 本报告 | `reports/evaluation/D_HANDOFF.md` | 完成 |
| 正式成绩归档 | 受控目录 | 待官方回传（当前留空） |

## 8. 给 A 的放行意见（按任务书 §9 字段）

```text
已核对 commit：PR #5 头提交 017ed3b3fa82b9a89bda25d991aa00e7a2bc4452（base 75a3b39b4912be525b4bb0ff02a1133e78239518）；与 GitHub API、manifest、release_log 一致。
已核对数据版本：RETECO v1.1，revision c21e10ba8aa60eaa201f60fc4604364469c5ec17（清单与文档一致；原始数据文件不在公开仓库，本机未校验 → 待定）。
已核对候选覆盖：ReasonIR q512/d512 Top100；dev 519 题逐题 Source_recall == Main_recall，宏平均 Recall@100 0.7352085942490354 与发布表一致；原始候选文件本机未持有 → 待定。
已核对模型哈希：Main_20261223/24/25 三个模型 SHA-256 3/3 匹配，160 棵树，23 特征顺序一致；index.json 与 selected.json 哈希匹配。
已核对 scorer 哈希：baseline/vendor/score_runs.py = 30d8c28e9fd1377011c3b886c1faefc409c8cfc07db8b39d81eb5f8291671e54，匹配；metrics_dev.json 中 13 域诊断项全零、coverage 1.0、file-rank 差 0。
已核对格式检查：validate_submission.py 通过 18 项测试，可拒绝五类反例（漏查询、错域文档、重复文档、rank 重复/不连续、非有限或不可解析分数）并额外拒绝六列结构错误、未知查询、分数随 rank 上升；正式提交包尚未生成，待 B 演练包就绪后执行真实验包。
已核对论文主张：paper/main.tex 英文初稿仅使用公开 dev/train_val 证据，已明确固定候选池、共享语料、45 条空池查询、时间特征无稳定增益、无时间推理主张、hidden test 留空；已编译 paper/main.pdf（11 页，LaTeX/BibTeX 无警告）；C 的新实验尚未并入。
是否允许提交：否。
不允许提交时的具体原因：当前仅为开发版本（Development / Pending Review）。原始数据与 MiniLM 快照校验未完成；端到端全链路复现与官方 scorer 在真实 run 上的重跑未完成；主备系统（Primary / Backup A / Backup B）未完成实际演练与冻结；正式提交包尚未生成与验包；官方规则待定项（平台、截止时区、限次、论文确切日期）未确认；官方成绩尚未回传。
```

## 9. 下一步

1. 2026-12-27 前：将 `replay.md` 与 PR #5 复核意见提交给 A（本报告与工作区 `PR5_review_comment.md` 可直接使用）。
2. 2027-01-03 后：接收 C 的协议与全部新实验 run，按统一 scorer 评分并更新 `paired.csv`、`domains.csv` 与统计表（新检验族单列）。
3. 2027-01-04 至 01-08：接收 B 的演练包，用 `validate_submission.py` 做真实提交包验包，补齐全链路复现记录，向 A 出具 2027-01-08 最终放行意见。
4. 2027-01-06 前：论文 PDF 已编译（`paper/main.pdf`）；请 A 审语言与主张、B 审资源数字、C 审方法公式；C 的新实验并入后重跑 `make_tables.py` 并重新编译。
