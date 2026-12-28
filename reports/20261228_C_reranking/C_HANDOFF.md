# 成员 C 交接说明（C_HANDOFF.md）

**日期** 2026-12-28　**分支** `feat/member-C-reranking-experiments`　**基准** `feat/main-reranker-release-20261223` @ `fd124e0e6d3fad56ce7aa0b91166c145cf8d670f`　**对应** `docs/member_guides/member_C_reranking.md`

## 1. 本分支做了什么

在不改写发布模型、发布证据与已冻结 Main 的前提下，交付公平实验协议、可重跑代码、两个强对照实现与从发布证据生成的可回溯表格。**所有未运行的实验都明确标注，不填估算值、不冒充已完成。**

| 交付物 | 路径 | 状态 |
|---|---|---|
| 公平实验协议 | `reports/20261228_C_reranking/protocol_v2.md` | 已冻结（先于结果） |
| 折划分 | `reports/20261228_C_reranking/folds.csv`（863 行） | 由 `split_manifest.csv` 实跑生成 |
| 参数搜索表 | `reports/20261228_C_reranking/search.csv`（30 行） | 12 行发布证据 + 18 行待跑配置 |
| 消融表 | `reports/20261228_C_reranking/ablation.csv`（11 行） | 8 项真实 dev 数字 + 2 项待跑对照 |
| 逐题错误表 | `reports/20261228_C_reranking/cases.csv`（48 行） | 39 新增命中 / 9 丢失命中，全量枚举 |
| 端点行为表 | `reports/20261228_C_reranking/endpoints.csv`（15 行） | 合成数据自检，非 dev 结果 |
| 表格生成脚本 | `reports/20261228_C_reranking/build_c_tables.py` | 可重跑，不手写数字 |
| 训练日志 | `reports/20261228_C_reranking/fit.json` / `fit.log` | 前者为发布版基线副本；新实验未运行 |
| 方法说明 | `reports/20261228_C_reranking/method_notes.md` | 公式、输入、复杂度、限制、主张边界 |
| 公平调参脚本 | `reports/20261228_C_reranking/run_fair_search.py` | 已备好，缺缓存时明确退出 |
| `num_leaves` 参数化 | `rerank/learn.py` | 默认仍为 9，发布模型逐位不变 |
| 两个强对照 | `rerank/controls.py` | 阈值降权 + MMR 风格重排 |
| 正式单测 | `rerank/test_controls.py`、`rerank/test_fair_protocol.py` | 14/14 OK（含 test_release） |

## 2. 依赖与命令

Python 3.11+，`rerank/requirements.txt`（LightGBM 4.7.0、numpy、scipy、pytrec-eval-terrier）。

```bash
# 无需语料/模型/GPU 的复核
python -m unittest -v rerank.test_controls rerank.test_fair_protocol rerank.test_release

# 从发布证据重建所有表格
python reports/20261228_C_reranking/build_c_tables.py

# 具备 train.npz 特征缓存后执行公平调参（新实验，不改发布版）
RETECO_OUT=results/20261228_C_fair \
RETECO_DATA=data/raw/reteco_v1.1/track1_tempo \
python reports/20261228_C_reranking/run_fair_search.py
```

Windows PowerShell 用 `$env:RETECO_OUT = '...'` 设置环境变量。新实验必须换新 `RETECO_OUT`，**不要**把 `RETECO_MODELS` 指向 `rerank/release/`。

## 3. 输入 / 输出目录与 run 路径

| 用途 | 位置 |
|---|---|
| 发布证据（只读） | `rerank/evidence/20261223/`：split_manifest.csv、selection.csv、dev_summary.csv、dev_queries.csv、dev_pairs.csv、selected.json、fit.json |
| 发布模型（只读） | `rerank/release/Main_2026122{3,4,5}.txt`、`index.json` |
| 新实验输出 | `results/20261228_C_fair/`（被 `.gitignore` 忽略，不上传完整 run） |
| 逐题 run | 由 D 用统一 scorer 评分；本分支未生成新 run（未运行项已标注） |
| 配置 Primary | 仍是冻结 Main：`rerank/evidence/20261223/selected.json`（groups=dense ce lexical form peers reuse / rounds=160 / seeds 3） |
| 实验对照 | NoContext 及 `protocol_v2.md` 登记的 18 个配置；**不得只交最高分结果** |

## 4. 结果解释

- 发布版 dev：Source `0.2996116854`、R3 `0.3251953943`、NoContext `0.3343770626`、Main `0.4113007062`；Main−NoContext = `+0.0769236437`，95% 配对区间 `[0.050742, 0.104324]`，11 域升 2 域降，逐题 247 胜 / 172 平 / 100 负（来自 `dev_pairs.csv`）。这些是**开发集**结果，不是隐藏测试成绩。
- 45 题池内无正例（召回失败），79 题池内有正例但前十无命中，395 题前十命中；Main 相对 NoContext 净增 30 题命中，同时丢失 9 题。
- 显式年份 AddYear `0.409469` < Main，属负结果，保留但不选优。
- `cases.csv` 的 `category` 一律为「待文本证据判定」/「无法判断」：本分支只有逐题分数与 ID，没有候选正文，不能判定重复误降或领域偏差。文本复核由 C/D 按 `category_options` 完成。

## 5. 未运行项（交接时必须一并说明）

1. 18 个新配置的独立调参（缺 `train.npz` 特征缓存、MiniLM 神经分数缓存、ReasonIR 候选包）。
2. 阈值降权与 MMR 对照在正式候选上的重放（需 P3 的 NoContext 折外预测）。
3. 新模型 `models/`、`search_v2.csv`、`selected_v2.json`（由 `run_fair_search.py` 在具备缓存后生成）。
4. D 的独立评分、配对统计检验与 Holm 校正（属 D 的范围）。
5. 正式隐藏测试（等官方发布），不填任何 test 数字。

## 6. 交给 A 与 D 的内容

- **给 A（冻结）**：Primary 仍为冻结 Main，配置哈希见 `rerank/evidence/20261223/`；本分支不改变主系统输出，因此无需重新冻结发布模型。若未来新实验改变输出，须重新生成模型文本、配置与哈希后再冻结。
- **给 D（评分/复核）**：`protocol_v2.md`、`folds.csv`、`search.csv`、`ablation.csv`、`cases.csv`、`endpoints.csv`、`fit.log`、`method_notes.md`，以及两个对照与参数化的单测结果。D 不接受截图或手工填表；所有已运行数字可定位到 `rerank/evidence/20261223/` 的具体文件。
- **给 reviewer**：本分支改动仅限 `rerank/learn.py`（参数化）、新增 `rerank/controls.py` 与两个测试文件、新增 `reports/20261228_C_reranking/`；未触碰发布证据、发布模型、他人目录与 `main`。

## 7. 验收状态自检

按 `member_C_reranking.md` §7 逐条：Main 与 NoContext 同预算协议 ✅ 已冻结（运行 ❌ 未运行）；MMR 与阈值降权各有一份可复核结果 ✅ 实现与端点单测（正式 run ❌ 未运行）；统一 scorer 与宏平均口径 ✅ 已约定；train/内部验证/dev 分开保存 ✅；失败实验与下降领域保留 ✅；D 可独立复算 ✅ 证据齐全；A 可按模型哈希冻结 ✅ 发布版未变；论文主张不超证据 ✅ 已写边界。**因此 C 的任务尚未完全达到验收标准，缺的是需要完整特征缓存与神经分数环境的实跑部分。**
