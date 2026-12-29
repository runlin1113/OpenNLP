# C 公平比较协议：实跑记录（2026-12-29）

**对应**　`reports/20261228_C_reranking/protocol_v2.md`（12-28 冻结）与 `run_fair_search.py`
**执行**　成员 A（代跑并记录；C 为协议与脚本作者，结果需 C 与 D 复核）
**分支**　`integration/release-20261229`
**产物**　`reports/20261228_C_reranking/search_v2.csv`（18 行，全部 `已运行`）、`selected_v2.json`、`fit.log` 追加一行；评估明细 `evidence/fair_v2_eval.json`

## 1 做了什么

1. 按 `feat/reasonir` 固定提交 `5fb710288e24951f399ef7b86dc344110faf3131` 的 `results/reasonir/supplement_20261210/train_q512_d512` 还原训练候选池：13 域、1 211 题、121 100 行。校验：`split_manifest.csv` 的 1 211 个 `(domain, qid)` 与缓存完全一致（`train_data()` 的断言通过），`train_fit` 863 / `train_val` 348。
2. 生成训练集特征缓存（新目录 `runs/fair_20261229`，不改发布目录）：
   - `rerank.neural train`：121 100 对，426.81 s，RTX 4060，峰值 670 594 560 B；
   - `rerank.features train`：1 211 题、24 列（23 模型特征 + `year_match`），36.29 s；
   - `train.npz` 14.3 MB、`train.ce.gz` 2.7 MB；dev 评估用 `dev.npz` 来自同日独立复现（`runs/repro_dev`，见 `REPRO_MAIN_DEV.md`）。
3. 原样运行 C 的冻结脚本（未改脚本、未改协议、未改发布模型）：

```powershell
$env:RETECO_OUT   = '<work>/runs/fair_20261229'
$env:RETECO_DATA  = '<...>/reteco_data/track1_tempo'
$env:RETECO_RUNS  = '<work>/pool_train/track1_tempo'
$env:RETECO_MODELS = '<work>/runs/fair_20261229/models'   # 新目录，不指向 rerank/release
python reports/20261228_C_reranking/run_fair_search.py
# 18 configs, 192.96 s
```

4. 用新增评估脚本 `tools/eval_fair_v2.py` 对选出的两组配置按协议重训并**分开报告** train_val 与 official dev。脚本先重放发布配置做锚点校验，并硬断言 Main 锚点。

## 2 协议选型结果（只依据 train_fit 五折折外结果）

| 方法 | 最优配置（折外） | 距最优 0.003 内的候选 | 按“少叶→少轮→高分”选中 | 选中配置折外 |
|---|---|---|---|---:|
| Main | 15 叶 / 320 轮 = 0.329350 | 15/320、5/480、15/160 | **5 叶 / 480 轮** | 0.327620 |
| NoContext | 9 叶 / 160 轮 = 0.288568 | 9/160、5/480、15/160 | **5 叶 / 480 轮** | 0.286985 |

两组方法使用同一参数空间、同一折、同一种子；全部 18 行见 `search_v2.csv`，逐配置耗时见 `cost_seconds` 列（8.7–13.9 s）。折外差距：Main 选中 0.327620 − NoContext 选中 0.286985 = **+0.040635**（发布配置同为 9/160 时：0.325777 − 0.288568 = +0.037209）。

## 3 锚点校验（发布配置 9 叶 / 160 轮重训）

| 方法 | train_val 实测 | 发布值 | 差 | dev 实测 | 发布值 | 差 |
|---|---:|---:|---:|---:|---:|---:|
| Main | 0.3707682492570641 | 0.3707682492570641 | 0 | 0.4113007062372993 | 0.4113007062372993 | 0 |
| NoContext | 0.3327513663122489 | 0.33269756700187136 | 5.4e-5 | 0.3343770625505197 | 0.33437706255051974 | 5.6e-17 |

Main 两个划分都逐位复现，说明缓存、重训与评分口径正确。NoContext 的 dev 也逐位一致，但历史 train_val 表与该配置重训差 5.4e-5，来源当时未查明。

**12-29 晚已定位（P4/P5 复跑）**：差异来自**并列评分口径**，不是训练不可复现。LightGBM 原始分数存在并列（train_val 中 NoContext_pub 有 185/348 题至少一对同分）；pytrec_eval 对原始分数按 docid 降序破并列，而发布表按流水线约定（`argsort(kind='stable')` 后以 `101-rank` 写 run）的候选次序破并列。用排名编码评分得 `0.33269756700187136`，与历史发布值差 **0.0**。详见 `reports/20261229_p4_p5_controls/README.md` §2 与 `evidence/controls_selected.json`（同时保留 `train_val_macro` 与 `train_val_macro_raw_scores`）。dev 两口径一致（≤5.6e-17），不影响任何选型与 dev 结论。

## 4 选中配置在 train_val 与 official dev 上的表现

| 方法 | 配置 | train_val（348 题） | dev（519 题） |
|---|---|---:|---:|
| Main | 发布 9/160 | 0.370768 | 0.411301 |
| Main | 公平选型 5/480 | 0.369039 | 0.404896 |
| NoContext | 发布 9/160 | 0.332751 | 0.334377 |
| NoContext | 公平选型 5/480 | 0.325141 | 0.337187 |

- **独立调参后的同预算比较**：dev 上 Main(5/480) − NoContext(5/480) = **+0.067710**（发布配置 9/160 下为 +0.076924）；train_val 上为 **+0.043899**（发布配置下为 +0.038017）。两组方法各自得到同预算调参机会后，差距仍在 6.8 个点量级。
- **独立调参没有让 Main 变好**：选中的 5/480 在 dev 上反而比冻结的 9/160 低 0.006404、train_val 低 0.001729。因此“Main 的优势来自更多调参机会”得不到支持：把预算拉平并重新选型后，候选间关系组的优势仍然存在，且冻结配置在 dev 上更优。
- **NoContext 仅小幅受益**：5/480 相对 9/160 在 dev 上 +0.002810、train_val 上 −0.007611。

## 5 边界与未完成项

- 选型只用 train_fit 折外结果；dev 已被项目历史查看，不是盲测。这里没有做配对区间、置换检验或 Holm 校正（P5，属 D），也不在本记录里宣称显著性。
- **两个强对照（P4）尚未在真实候选上重放**：`rerank/controls.py` 的 MMR 与阈值降权只有端点单测。重放需要 NoContext 折外分数与候选间相似度矩阵（`features.py` 未落盘两两矩阵），需 C 在评估脚本里补出。
- 本结果不改变冻结主系统：竞赛仍用 `rerank/release/` 的 Main；`runs/fair_20261229/models_v2/` 只是新实验产物，未进入发布目录。
- 缓存、模型文本与逐题 run（`runs/fair_20261229/`）留在本地，不入库；`fair_v2_eval.json` 保存逐域与汇总数值。
