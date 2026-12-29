# 候选关系监督重排｜方法说明（成员 C）

**对应** `docs/member_guides/member_C_reranking.md` 交付物「方法说明」　**分支** `feat/member-C-reranking-experiments`　**状态** 描述已冻结的 Main；新实验见 `protocol_v2.md`

## 1. 输入与输出

输入：一个查询、该查询固定 ReasonIR q512/d512 前 100 的候选正文与源分数、MiniLM 交叉编码器分数。输出：同一 100 篇候选的新顺序（TREC 六列），**候选集合不变**，因此 Recall@100 恒为 `0.7352085942490354`。

禁止输入：qrels、答案、guidance、steps、gold 文档名；不读取文档 ID 的字符模式（ID 只用于连接与校验）。训练监督仅来自 train qrels，且只在 train_fit 内使用。

## 2. 23 个特征（见 `rerank/features.py`）

| 组 | 特征 | 含义 |
|---|---|---|
| dense (3) | base, similarity, rank | 源分数（z 归一）、原始分数、源名次 |
| ce (2) | neural, logit | MiniLM 交叉编码器分数（z 归一 / 原始） |
| lexical (4) | bm, title, coverage, rare phrase | 列表内局部 BM25、标题词命中、查询词覆盖、稀有词与二元词串 |
| form (4) | length, relative_length, question, personal | 长度、相对长度、问号数、人称词比例 |
| peers (5) | nearest, close3, density, support, best_peer | 去除查询词后的 TF-IDF 余弦联系，排除自匹配与近副本（sim ≥ 0.75） |
| reuse (4) | contained, contains, copies, overlap | 候选之间不同四词串的方向性覆盖 |

`z(·)` 为按查询的 z 归一；`support` 用稀疏矩阵 `X @ X.T` 计算余弦，`peers = sim * (sim < .75)`，权重 `exp(anchor - max(anchor))`，`anchor = z(z(scores)+.8*z(bm))+.3*z(ce)`；`reuse` 用四词串集合的稀疏共现矩阵 `A @ A.T`，`frac = shared / max(1, 该文档四词串数)`，取行/列最大值得到方向性 `contained`/`contains`。

**Main** 使用 `dense ce lexical form peers reuse`（23 项）。**NoContext** 为同配置去掉 `peers` 与 `reuse` 后重训（两组差异恰为九项显式文档间关系）。`AddYear` 另加 `year_match`，`NoPeers`/`NoReuse`/`NoForm` 各去一组。

## 3. 模型与排序规则

LightGBM 4.7.0，`objective=lambdarank`，`num_leaves=9`（发布版）、`min_data_in_leaf=80`、`learning_rate=0.06`、`lambda_l2=3`、`feature_fraction=0.85`、`num_threads=5`、`deterministic=True`、`force_col_wise=True`，`rounds=160`，种子 20261223/20261224/20261225。三个模型的**原始分平均**作为最终分数；`np.argsort(-scores, kind='stable')` 稳定排序处理并列；写 TREC 时用严格递减分数 `101-j` 保持所选顺序。

## 4. 两个强对照的公式（新实现，见 `rerank/controls.py`）

- **阈值降权**：`score = minmax(relevance) - demotion * 1[overlap > threshold]`，`overlap` 即 `contained`。端点 `demotion=0` 或 `threshold > max(overlap)` 时还原原序。
- **MMR 风格重排**：每步选 `argmax( weight * minmax(relevance)[j] - (1-weight) * max_{s∈已选} sim[j,s] )`，`sim` 低于 `sim_cutoff` 置 0，对角线不参与；同分用稳定顺序。`weight=1` 时逐题还原 NoContext 原序（单测覆盖，含并列）。

复杂度：MMR 每查询 `O(n^2)` 相似度 + `O(n^2)` 逐步选取（n=100）；阈值降权 `O(n)`。两者都不改变候选集合。

## 5. 已知限制

- 固定候选池，45 条 dev 查询前 100 无标注正例，重排无法补救；理论上限约 `0.774152`（使用标签的空间诊断，不是可达成成绩）。
- 共享语料与跨划分重合候选 ID 可能带来偏差；13,938 个跨划分重合候选 ID 已在 roadmap 中单列。
- 显式年份匹配未提供稳定增量（AddYear dev `0.409469` < Main `0.411301`）。
- 平均关系统计不能表达事件时间绑定；没有人工时间绑定验证时不声称模型完成时间推理。
- 小域（如 iota 3 条 dev 查询）波动大；历史 dev 已被查看，区间只反映固定模型下的抽样波动。
- 索引成本（ReasonIR 8B 首阶段）与增量重排成本必须分开报告。

## 6. 不应宣称的能力

不声称：模型学会了时间推理；重复文档通常不相关；方法在其他数据集一定有效；优于所有列表重排方法；dev 提升等于隐藏测试提升；固定池重排改变了 Recall@100；未运行的实验已有结果。

## 7. 可复核入口

| 内容 | 位置 |
|---|---|
| 特征实现 | `rerank/features.py` |
| 训练 / 选型 / 系统 | `rerank/learn.py`、`rerank/select_model.py`、`rerank/system.py` |
| 新对照 | `rerank/controls.py`、`rerank/test_controls.py` |
| 公平协议 | `reports/20261228_C_reranking/protocol_v2.md` |
| 表格生成脚本 | `reports/20261228_C_reranking/build_c_tables.py` |
| 公平调参可重跑脚本 | `reports/20261228_C_reranking/run_fair_search.py` |
| 发布证据 | `rerank/evidence/20261223/`（本分支不改写） |
