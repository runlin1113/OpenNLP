# 预注册协议｜P4 强对照实跑与 P5 统计检验（2026-12-29）

**状态**　本文件在任何对照分数产生之前写入并单独提交（先于 `runs/`、`evidence/`、`paired.csv`、`domains.csv`）。
**依据**　`docs/roadmap_20261223/tasks.csv` 的 P4 / P5 行；`reports/20261228_C_reranking/protocol_v2.md` §4（对照定义已冻结，本文件只补它未钉死的运行约定）；`reports/evaluation/bootstrap.py`（D 已发布的统计过程，原样复用）。
**不改变**　发布模型与发布证据（`rerank/release/`、`rerank/evidence/20261223/`）、`rerank/controls.py` 的实现。全部产物写入本目录与仓库外 `runs/p4p5_20261229/`。

## 1 相关性基准（NoContext 分数）

对照的 relevance 用 NoContext（groups = `dense ce lexical form`，同 `protocol_v2.md` §2）的**折外**分数：

| 用途 | 基准 | 配置 | 折外含义 |
|---|---|---|---|
| 主流程 | `NoContext_v2` | 5 叶 / 480 轮 / lr 0.06 / 3 种子，`protocol_v2.md` 选型结果（`selected_v2.json`） | train_fit：5 折 OOF（`learn.folds`，每折 3 种子平均）；train_val、dev：只用 train_fit 全量训练的 3 个模型平均 |
| 敏感性 | `NoContext_pub` | 9 叶 / 160 轮，发布版 NoContext 配置 | 同上 |

选择 `NoContext_v2` 为主基准的理由：它是同预算公平协议给 NoContext 的选型，且在 dev 上略高于发布版（0.337187 对 0.334377），作为“简单基线”更强。两者都报告，不择优。

锚点断言（不满足即中止）：
- OOF 复现 `search_v2.csv` 的 `fold_out_ndcg`：`NoContext_v2` 0.28698454015555624、`NoContext_pub`（9/160）0.288567778969672，差 ≤ 1e-9；
- dev 用 pinned `baseline/vendor/score_runs.py` 重评：`NoContext_v2` 0.33718664567502366、`NoContext_pub` 0.3343770625505197，差 ≤ 1e-9。

## 2 候选矩阵

每个查询的固定 100 篇候选，逐查询构造（不使用标签、答案、文档 ID 字符模式）：

| 矩阵 | 定义 | 用途 |
|---|---|---|
| `sim_tfidf`（主） | 非查询词 TF-IDF 余弦，`rerank/features.py::support` 内部矩阵；对角线 0；由 `rerank/control_inputs.peer_similarity` 复算，并逐查询验证其约简（nearest/close3/density/support/best_peer）与已存 `train.npz`/`dev.npz` 的 `peers` 五列一致（差 ≤ 1e-9） | MMR 的 redundancy（主） |
| `sim_4gram`（敏感性） | 四词串对称重叠系数 `shared / min(count_i, count_j)`；对角线 0；由 `rerank/control_inputs.reuse_similarity` 计算，并验证方向性行最大 `shared / count_i` 与已存 `contained` 列一致（差 ≤ 1e-9） | MMR 的 redundancy（敏感性） |
| `contained` | 已存 `cols['contained']`（`features.reuse` 的方向性四词串覆盖，以该文档为分母） | 阈值降权的 overlap |

## 3 对照实现与网格（预注册）

直接调用 `rerank/controls.py` 的 `mmr_rerank(relevance, similarity, weight, sim_cutoff)` 与 `threshold_demote(relevance, overlap, threshold, demotion)`，不修改其实现与并列规则。

| 对照 | 参数 | 网格（按“端点优先”顺序列出） | 配置数 |
|---|---|---|---|
| MMR | `weight` × `sim_cutoff` | weight ∈ {1.0, 0.75, 0.5, 0.25, 0.0}；cutoff ∈ {0.0, 0.2, 0.4, 0.6} | 20 |
| 阈值降权 | `demotion` × `threshold` | demotion ∈ {0.0, 0.05, 0.1, 0.25, 0.5, 1.0}；threshold ∈ {0.3, 0.5, 0.7, 0.9} | 24 |

每个（基准 × 对照）44 个配置，两个基准共 88 个配置，**全部**在 train_fit OOF 与 dev 上报告（失败/持平配置不删）。端点：MMR `weight=1.0` 与降权 `demotion=0.0` 必须逐题还原基准 NoContext 原序（运行时断言）。

## 4 选参规则

- 指标：train_fit OOF 的宏平均 nDCG@10（逐查询 IDCG 用 `qrels_train` 全部正例数，零命中题计 0；先域内平均、再 13 域等权平均；与 `run_fair_search.py::macro_of` 同式）。
- 每个（基准 × 对照）取 OOF 宏平均最大的配置；并列（差 ≤ 1e-12）取上面网格顺序中的第一个（即最接近端点、最不激进的）。
- 不设最小提升门槛；若最优是端点，则该对照在所选相关性基准上等价于原序，按实报告。
- train_val 与 dev **不参与**选参。选参结果写入 `evidence/controls_selected.json`。

## 5 报告指标

- **同池 nDCG@10**：dev 用 pinned 官方评分器（13 域宏平均）；train_val 用 pytrec_eval `ndcg_cut_10` 同语义（限定 348 条 train_val 查询；先域内平均再宏平均）。dev 上自算逐题值与官方评分差须 ≤ 1e-12。
- **前十正例**：top-10 内相关文档总数（全题求和）、top-10 至少一个相关文档的题数。
- **重复损失**（相对同一基准的 NoContext 排序）：top-10 被移出的相关文档数、top-10 新增相关文档数、top-10 内近重复无序对数（`sim_tfidf ≥ 0.75`，全题求和）、top-10 集合改变的题数；阈值降权另报 top-10 内被降权文档数。
- **参数曲线**：`evidence/controls_grid_train_fit.csv`、`evidence/controls_grid_dev.csv`（每行一个配置 × 基准 × 划分的 nDCG@10 与结构指标）。

## 6 统计检验（P5）

复用 `reports/evaluation/bootstrap.py` 的 `paired_test` / `holm_adjust`（不改写），参数 `n_resamples=10000`、`seed=20261223`、并列容差 `1e-12`，与旧检验族完全一致。

| 检验族 | 比较（均为 A − B 的逐题差值） | Holm 族大小 | 性质 |
|---|---|---|---|
| 旧检验族（复算锚点） | Main_pub − Source、Main_pub − R3、Main_pub − NoContext_pub | 3 | 复算必须与 `reports/evaluation/paired_tests.csv` 逐字段一致（≤ 1e-12）；仅作锚点，不是新证据 |
| 新检验族 | ① Main_v2 − NoContext_v2；② MMR_v2 − NoContext_v2；③ 阈值降权_v2 − NoContext_v2；④ Main_v2 − MMR_v2；⑤ Main_v2 − 阈值降权_v2；⑥ MMR_v2 − 阈值降权_v2 | 6 | ①②③ 为对照相对基准；④⑤⑥ 为 Main 是否仍领先强对照 |
| 敏感性（探索性，单独列出，不进 Holm 族） | MMR_pub − NoContext_pub、阈值降权_pub − NoContext_pub、Main_pub − NoContext_pub（新流程复算）、MMR_4gram − NoContext_v2 | — | 只报告，不作确证性陈述 |

系统命名：`Main_v2` / `Main_pub` 为 5/480 与 9/160 的 Main（`runs/fair_20261229/runs_v2/`，dev 锚点 0.4048963331206759 / 0.4113007062372993）；`MMR_v2` 与 `阈值降权_v2` 为第 4 节在主基准上选出的配置；`MMR_pub`/`阈值降权_pub` 为在发布版基准上选出的配置；`MMR_4gram` 为主基准 + 四词串相似度的 MMR（敏感性）。

报告字段：差值、95% 百分位区间（域内成对重抽样再宏平均）、双侧配对符号翻转置换 p、Holm p、胜/平/负题数、上升/下降域数、去单域最小/最大宏平均差；另出逐域表 `domains.csv`、逐域“去掉该域后的宏平均差”`leave_one_domain_out.csv`、逐题长表 `paired.csv`。519 题全部保留（含池内零正例题）。

**声明边界**：区间与 p 值条件于固定模型/固定已选参数，不包含重训与选型方差；不声称“dev 提升等于隐藏测试提升”；不对未运行的实验给结论。

## 7 产出清单与复跑

| 产出 | 位置 |
|---|---|
| 本协议 | `reports/20261229_p4_p5_controls/protocol_p4_p5.md` |
| 对照驱动（OOF 分数、相似度、网格、选参、run、评分） | `reports/20261229_p4_p5_controls/run_controls.py` |
| 统计脚本 | `reports/20261229_p4_p5_controls/stats_p5.py` |
| 新增输入矩阵模块与单测 | `rerank/control_inputs.py`、`rerank/test_control_inputs.py` |
| 两个主对照 dev run（13 域 TREC） | `reports/20261229_p4_p5_controls/runs/{threshold_demote,mmr}/`（gzip） |
| 参数曲线、选参、指标、逐题表、哈希、日志 | `reports/20261229_p4_p5_controls/evidence/`、`paired.csv`、`domains.csv`、`leave_one_domain_out.csv`、`stats_summary.csv` |
| 大矩阵与完整评分中间件 | 仓库外 `runs/p4p5_20261229/`（哈希登记在 `evidence/hashes.txt`） |

复跑（仓库根目录，本机 `.venv-rank`）：

```bash
RETECO_OUT=<工作区>/runs/fair_20261229 RETECO_DATA=<...>/track1_tempo \
  python reports/20261229_p4_p5_controls/run_controls.py <...>/track1_tempo
python reports/20261229_p4_p5_controls/stats_p5.py
```

环境：Python 3.13.14、lightgbm 4.7.0、numpy 2.3.5、scipy 1.17.1、pytrec-eval-terrier 0.5.11；无 GPU/模型推理，纯 CPU。
