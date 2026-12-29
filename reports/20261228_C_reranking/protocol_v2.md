# 公平比较协议 v2（成员 C）

**冻结日期** 2026-12-28　**状态** 协议已冻结，结果未冻结　**对应** `docs/member_guides/member_C_reranking.md` 阶段二 / `docs/roadmap_20261223/README.md` P2–P4　**分支** `feat/member-C-reranking-experiments`

本协议在**任何新结果产生之前**登记。它描述的是「拟议新实验」，不改变已冻结的发布版本（`feat/main-reranker-release-20261223`，Main dev `0.4113007062372993`）。所有未运行的配置在 `search.csv` / `ablation.csv` 中明确标注「未运行」，不填估算值。

## 1. 要回答的问题

当前 dev 上 Main `0.411301` 对 NoContext `0.334377` 的差值支持「候选关系有排序价值」，但无法排除以下替代解释：Main 获得更多调参机会；NoContext 使用了不适合它的参数；方法只是简单去重；结果依赖某两个领域或语料重复；某些特征压低了真正相关的重复证据。

## 2. 比较单位与不变项

| 项 | 固定值 |
|---|---|
| 候选池 | ReasonIR q512/d512 前 100，固定集合，Recall@100 = `0.7352085942490354` |
| 查询与标签 | 1,211 训练查询按 `split_manifest.csv` 划为 863 train_fit / 348 train_val；标签仅来自 train qrels |
| 折划分 | `learn.folds`：train_fit 内按域、按 `sha256('cv23|'+qid)` 排序取模 5，`folds.csv` 逐行登记 |
| 基础特征 | `dense ce lexical form` 两组完全相同；差异**仅** `peers`(5) + `reuse`(4) 九项显式文档间关系 |
| 评分器 | `baseline/vendor/score_runs.py`（pinned）；先域内平均，再 13 域等权宏平均，缺题计零 |
| 排序并列 | 稳定排序；同分按候选源顺序，模型输出用稳定排序处理并列 |
| TREC 输出 | 保持 100 个候选，不改变 Recall@100 |

## 3. 相同预算的参数空间

| 配置项 | 值 |
|---|---|
| num_leaves | 5、9、15 |
| boosting rounds | 160、320、480 |
| learning rate | 0.06 |
| seeds | 20261223、20261224、20261225 |
| objective | LambdaRank |
| min_data_in_leaf | 80 |
| feature_fraction | 0.85 |
| 折 | 5（train_fit 内分域五折） |
| 选择指标 | 折外宏平均 nDCG@10 |

**预算相等**：Main 与 NoContext 各 3×3 = 9 个配置，每配置 5 折 × 3 种子 = 15 次拟合，两组共 18 配置 / 270 次拟合。`learn.train` 原先把 `num_leaves` 写死为 9；本分支已参数化（默认仍为 9，发布模型逐位不变），并由 `rerank/test_fair_protocol.py` 回归。

**选择规则**：只用 train_fit 的折外结果；距各方法最优 `0.003` 内优先较少叶数，再较少轮数，再高分（沿用 `select_model.py` 的保守规则并显式写出同分优先序）。train_val(348) 与 official dev(519) **只作分开报告，不参与选参**。历史 dev 已被查看过，不能称为盲测。

## 4. 两个强对照（简单去重解释）

实现于 `rerank/controls.py`，由 `rerank/test_controls.py` 端点自检：

1. **阈值降权**：基于 NoContext 折外分数，对四词串方向性覆盖 `contained` 高于阈值的文档降权。报告阈值、降权幅度和端点行为。
2. **MMR 风格重排**：relevance 用 NoContext 折外分数（按查询 min-max 归一化），redundancy 用候选间相似度，按查询逐步选取。报告相关性权重、相似度截断和并列规则。

**端点要求**：MMR 相关性权重 = 1 时须逐题还原 NoContext 原序；降权幅度 = 0 或阈值高于最大覆盖时同样还原原序。无法还原的情况必须记录原因。参数只在训练折外结果上选。`endpoints.csv` 是合成数据上的实现端点自检，**不是 dev 结果**。

已有事后对照 `NoContextDemote = 0.3556424221496517` 只作背景，不能替代新对照。

## 5. 消融与错误分析

- 至少报告 Source、R3、NoContext、Main、NoPeers、NoReuse、NoForm、AddYear、阈值降权、MMR 风格对照（见 `ablation.csv`）。
- `cases.csv` 全量枚举 Main 相对 NoContext **新增前十命中 39 题 / 丢失 9 题**（净增 30），不抽样、不挑最有利案例。每行给出 `pool_hits` 与各方法逐题 nDCG@10 以便定位。
- 案例类别限定为：重复误降 / 相关性误升 / 候选截断 / 领域偏差 / 无法判断。**无法从文本证据确定的一律标「无法判断」或「待文本证据判定」**，本分支不冒充已判定。
- 下降领域、效果下降的实验与失败配置全部保留，不删除、不选优。

## 6. 主张边界（先写失败时的结论）

按 roadmap §四.4 预先约定：若独立调参后差值区间跨零，保留同配置观察并写明优势尚不稳定；若 MMR 或简单降权持平，重点写去冗余现象与代价；若控制重复簇后效果消失，收缩为语料相关现象；若时间诊断无收益，只说该实现缺乏稳定增量。

**不得**仅凭当前实验声称：模型学会了时间推理；重复文档通常不相关；方法在其他数据集一定有效；方法优于所有列表重排方法；dev 提升等于隐藏测试提升；固定池重排改变了 Recall@100。

## 7. 与冻结版本的隔离

- 发布模型 `rerank/release/`、发布证据 `rerank/evidence/20261223/` 不被本分支改写。
- 新实验使用新的 `RETECO_OUT`，不把 `RETECO_MODELS` 指向发布模型目录。
- 任何改变主系统输出的改动都要重新生成模型文本、配置和哈希，交 A 冻结、D 独立评分。
- C 交给 D 的包必须含配置、模型、逐题 run、汇总表、运行日志与哈希；交 A 时明确哪个是 Primary、哪些是实验对照。

## 8. 当前执行状态（如实登记）

| 阶段 | 状态 |
|---|---|
| 协议与折划分冻结 | 已完成（`protocol_v2.md`、`folds.csv` 863 行） |
| `num_leaves` 参数化 + 回归测试 | 已完成（`rerank/learn.py`、`rerank/test_fair_protocol.py`） |
| 两个强对照实现 + 端点单测 | 已完成（`rerank/controls.py`、`rerank/test_controls.py`） |
| 消融表 / 案例表 / 参数搜索登记 | 已完成（`build_c_tables.py` 从发布证据生成） |
| 18 个新配置的独立调参 | **未运行**：缺 `RETECO_OUT/train.npz` 特征缓存与神经分数环境，见 `C_HANDOFF.md` |
| 两个强对照在正式候选上重放 | **未运行**：需 P3 确定的 NoContext 折外预测 |
| 新模型训练日志 `fit.json` / `fit.log` | 仅有发布版 `fit.json` 副本作基线；新实验日志未产生 |
| D 的独立评分与统计检验 | 未开始（属 D 的范围） |

协议冻结人：成员 C（shirako 代做）　复核：待 D / reviewer。
