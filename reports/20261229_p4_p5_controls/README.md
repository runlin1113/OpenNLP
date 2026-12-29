# 2026-12-29 P4 强对照实跑与 P5 统计检验

**任务**　`docs/roadmap_20261223/tasks.csv` 的 P4（检验简单去重解释）与 P5（复核统计结论）
**预注册协议**　`protocol_p4_p5.md`（先在提交 `9638956` 单独提交，之后才运行任何对照）
**分支**　`integration/release-20261229`（追加到 PR #8）
**状态**　已运行、已核对锚点；**待 D 复核验收**。不改变发布模型、发布证据与冻结 Main（Primary 仍是 `Main_pub` dev `0.4113007062372993`）。

## 1 结论摘要

在固定 ReasonIR q512/d512 Top-100 候选池上，用 NoContext 的**折外**分数作相关性基准，两个强对照按预注册网格在 train_fit OOF 上选参、一次定参后在 train_val / dev 上报告（dev 用 pinned `baseline/vendor/score_runs.py` 评分）：

| 系统（dev, 519 题, 13 域宏平均 nDCG@10） | 值 | 相对 NoContext_v2 | 95% 区间（新检验族） | Holm p |
|---|---|---|---|---|
| NoContext_v2（基准，5 叶/480 轮） | 0.337187 | — | — | — |
| MMR_v2（w=0.75, cutoff=0.2，TF-IDF 余弦） | 0.345713 | **+0.0085** | [+0.0017, +0.0156] | 0.0207 |
| 阈值降权_v2（threshold=0.3, demotion=0.25） | 0.366788 | **+0.0296** | [+0.0148, +0.0441] | 0.0009 |
| Main_v2（5 叶/480 轮，对照用公平配置） | 0.404896 | **+0.0677** | [+0.0463, +0.0890] | 0.0006 |
| Main_pub（冻结 Primary，9 叶/160 轮） | 0.411301 | — | — | — |

“Main 的收益只是简单去重”的强版本**不成立**，但“去冗余本身有真实收益”**成立**：

- **Main 仍显著优于两个强对照**：Main_v2 − MMR_v2 = **+0.0592**（[0.0384, 0.0801]，Holm 0.0006，248/173/98，11 域升 2 域降）；Main_v2 − 阈值降权_v2 = **+0.0381**（[0.0214, 0.0553]，Holm 0.0008，214/182/123）。去单域重算：[0.0330, 0.0460]（相对阈值降权）、[0.0533, 0.0670]（相对 MMR），不跨零。
- **两个对照都不是无效对照**：阈值降权相对 NoContext_v2 显著 +0.0296（Holm 0.0009）；MMR +0.0085（Holm 0.0207，但敏感性下不稳健，见下）。
- **去重强度的证据与收益不成比例**：MMR 把 dev top-10 内近重复对（TF-IDF 余弦 ≥ 0.75）从 666 对降到 52 对（4gram 相似度版本降到 4 对），阈值降权降到 215 对，Main_v2 为 87 对；但 MMR 的 nDCG 增益（+0.0085）远小于 Main_v2（+0.0677）。top-10 相关文档数：NoContext_v2 676 → Main_v2 810（净增 +134，新增 187 / 移出 53）、阈值降权 735（净增 +59，新增 118 / 移出 59）、MMR 696（净增 +20，新增 57 / 移出 37）。**所以 Main 的收益不能由“更彻底的去重”解释。**
- **敏感性（探索性，不进入 Holm 族）**：发布版基准（NoContext_pub 9/160）上 MMR 不显著：+0.0056，[−0.0011, +0.0122]，p=0.117；阈值降权仍显著：+0.0342，[0.0165, 0.0527]。四词串相似度的 MMR_4gram +0.0078，[−0.0002, +0.0156]，p=0.081。MMR 的增益对相似度定义和相关性基准都敏感，只能表述为“幅度小且不稳定”。
- **两种对照之间**：阈值降权显著优于 MMR：MMR_v2 − 阈值降权_v2 = −0.0211，[−0.0339, −0.0083]，Holm 0.0009（10 域降）。

按协议预先写好的失败分支（roadmap §四.4）：对照未与 NoContext 持平，故不写“去重解释一切”；但阈值降权已复现约 44%（0.0296 / 0.0677）的 Main−NoContext 差值量级，论文里必须把它作为主要强对照并列报告，不能只报告 NoContext。**注意不同系统的差值不能相减归因**，此处只作对照规模比较。

## 2 口径与锚点（全部运行中断言）

| 检查 | 结果 |
|---|---|
| NoContext_v2 / NoContext_pub 的 train_fit OOF 复现 `search_v2.csv`（0.286984540156 / 0.288567778970） | 差 ≤ 1e-9，通过 |
| NoContext 的 train_val（raw score，与 `fair_v2_eval.json` 同口径）与 dev（pytrec_eval / pinned 评分器） | 差 ≤ 1e-9，通过 |
| Main_v2 / Main_pub 的 train_val 复现 `fair_v2_eval.json`（0.369039485199 / 0.370768249257） | 差 ≤ 1e-9，通过 |
| 候选矩阵与已存特征列一致：`nearest/close3/density/support/best_peer` 与 `contained`（1211 + 519 题全量） | max\|Δ\| = **0.00e+00**（逐位一致） |
| 端点：MMR `weight=1.0`（任一 cutoff）与降权 `demotion=0.0`（任一 threshold）逐题还原 NoContext 原序 | 运行中 `array_equal` 断言通过（1211 题） |
| pinned 评分器 dev 锚点：Source 0.299611685407、Main_pub 0.411300706237、Main_v2 0.404896333121、NoContext_v2 0.337186645675、NoContext_pub 0.334377062551 | 全部一致 |
| P5：每系统逐题表的 13 域宏平均 vs pinned 评分器（10 系统） | 最大差 1.11e-16 |
| P5：旧检验族复算 vs `reports/evaluation/paired_tests.csv`（3 对照 × 11 字段） | 逐字段差 **0.0** |
| P5：新流程重算 Main_pub − NoContext_pub = 旧族同值（7.69pp，[5.07, 10.43]） | 差 0.0 |
| 零命中题 | 45 题全部保留在 519 题检验中 |

**并列口径说明（解决 12-29 早先未解释的 5.4e-5）**：LightGBM 原始分数存在并列（train_val：v2 151/348 题、pub 185/348 题；dev：v2 241/519、pub 295/519 题至少有一对同分）。pytrec_eval 对原始分数按 docid 降序破并列；而流水线约定（`argsort(kind='stable')` 后写 `101-rank` 的 run）按候选原次序稳定破并列。NoContext_pub 的 train_val 用排名编码评分为 **0.332697567002**，与历史发布值 `0.33269756700187136` 差 **0.0**；`fair_v2_eval.py` 早先的 `0.3327513663122489` 是原始分数口径。两者各自自洽，本报告统一采用与发布表相同的排名编码口径，并在 `evidence/controls_selected.json` 同时保留 `train_val_macro`（排名编码）与 `train_val_macro_raw_scores`（原始分数）。dev 两个口径完全一致（差 ≤ 5.6e-17）。

## 3 选参结果（只看 train_fit OOF）

网格：阈值降权 6 demotion × 4 threshold = 24 配置；MMR 5 weight × 4 cutoff = 20 配置；每个相关性基准各跑 44 个，加四词串敏感性 20 个，共 **108 个配置**，全部登记在 `evidence/controls_grid_train_fit.csv` 与 `evidence/controls_grid_dev.csv`（无删配置）。选参规则：OOF 宏平均 nDCG@10 取最大；并列（≤1e-12）取网格顺序靠前者（端点优先）。无端点被选中（每个选中的都是非平凡参数）。

| 基准 | 对照（相似度） | 选中参数 | OOF 基准 | OOF 选中 | ΔOOF | Δtrain_val | Δdev | dev 宏平均 |
|---|---|---|---|---|---|---|---|---|
| NoContext_v2 | 阈值降权（contained） | threshold=0.3, demotion=0.25 | 0.286985 | 0.314782 | +0.027797 | +0.023179 | +0.029601 | 0.366788 |
| NoContext_v2 | MMR（TF-IDF 余弦） | weight=0.75, sim_cutoff=0.2 | 0.286985 | 0.293026 | +0.006042 | +0.003462 | +0.008526 | 0.345713 |
| NoContext_pub | 阈值降权（contained） | threshold=0.3, demotion=0.25 | 0.288568 | 0.314299 | +0.025731 | +0.022787 | +0.034198 | 0.368575 |
| NoContext_pub | MMR（TF-IDF 余弦） | weight=0.75, sim_cutoff=0.2 | 0.288568 | 0.294280 | +0.005712 | +0.003714 | +0.005573 | 0.339950 |
| NoContext_v2 | MMR（四词串重叠系数） | weight=0.5, sim_cutoff=0.6 | 0.286985 | 0.293964 | +0.006980 | +0.006306 | +0.007785 | 0.344971 |

（Δtrain_val 用排名编码口径：基准 v2 0.325141、pub 0.332698。）

## 4 参数曲线（NoContext_v2 基准；行=降权幅度/权重，列=阈值/相似度截断）

**阈值降权 · train_fit OOF（选参依据）**

| demotion \ threshold | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|
| 0.0（端点） | 0.28698 | 0.28698 | 0.28698 | 0.28698 |
| 0.05 | 0.29698 | 0.29478 | 0.29406 | 0.29447 |
| 0.1 | 0.30691 | 0.30271 | 0.30040 | 0.30078 |
| **0.25** | **0.31478** | 0.31088 | 0.30989 | 0.30955 |
| 0.5 | 0.31249 | 0.30902 | 0.30961 | 0.30865 |
| 1.0 | 0.31219 | 0.30892 | 0.30969 | 0.30872 |

**阈值降权 · dev**

| demotion \ threshold | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|
| 0.0（端点） | 0.33719 | 0.33719 | 0.33719 | 0.33719 |
| 0.05 | 0.34557 | 0.34408 | 0.34386 | 0.34405 |
| 0.1 | 0.35330 | 0.34764 | 0.34719 | 0.34650 |
| **0.25** | **0.36679** | 0.35546 | 0.35607 | 0.34991 |
| 0.5 | 0.36095 | 0.35162 | 0.35629 | 0.35018 |
| 1.0 | 0.35927 | 0.35119 | 0.35612 | 0.35005 |

**MMR（TF-IDF 余弦）· train_fit OOF**

| weight \ cutoff | 0.0 | 0.2 | 0.4 | 0.6 |
|---|---|---|---|---|
| 1.0（端点） | 0.28698 | 0.28698 | 0.28698 | 0.28698 |
| **0.75** | 0.29115 | **0.29303** | 0.29151 | 0.28948 |
| 0.5 | 0.28270 | 0.28596 | 0.29183 | 0.29024 |
| 0.25 | 0.25387 | 0.28478 | 0.29183 | 0.29024 |
| 0.0 | 0.09091 | 0.21115 | 0.21683 | 0.21423 |

**MMR（TF-IDF 余弦）· dev**

| weight \ cutoff | 0.0 | 0.2 | 0.4 | 0.6 |
|---|---|---|---|---|
| 1.0（端点） | 0.33719 | 0.33719 | 0.33719 | 0.33719 |
| **0.75** | 0.33826 | **0.34571** | 0.34364 | 0.34230 |
| 0.5 | 0.32687 | 0.33740 | 0.34295 | 0.34213 |
| 0.25 | 0.28817 | 0.33679 | 0.34295 | 0.34213 |
| 0.0 | 0.13338 | 0.29525 | 0.30697 | 0.30630 |

读法：阈值降权在 `threshold=0.3`（把与其它候选四词串覆盖 >30% 的文档降权）处最好、随 demotion 先升后平台；`demotion=0.0` 与 `threshold` 超过最大覆盖（≈1.0）都还原原序。MMR 在 `weight` 降到 0.75/0.5 才有增益，`weight=0`（纯去冗余）崩塌到 0.09–0.22（OOF）/0.13–0.31（dev），说明**只按相似度选文会破坏相关性排序**。完整网格（含 pub 基准与 4gram 敏感性）见两个 `controls_grid_*.csv`。

## 5 dev 指标：同池 nDCG、前十正例与重复损失

来自 `evidence/metrics_dev.csv`（top-10 统计；近重复 = 候选对 TF-IDF 余弦 ≥ 0.75，全 519 题求和；lost/gained 相对各自基准的 NoContext 排序）：

| 系统 | nDCG@10 | top10 含正例题数 | top10 正例数 | 近重复对数 | 前 10 改变题数 | 移出正例 | 新增正例 | 被降权文档（基准 top10 内） |
|---|---|---|---|---|---|---|---|---|
| Source | 0.299612 | 335 | 576 | 784 | 518 | 172 | 75 | — |
| NoContext_pub | 0.334377 | 365 | 673 | 672 | 0 | 0 | 0 | — |
| NoContext_v2 | 0.337187 | 365 | 676 | 666 | 0 | 0 | 0 | — |
| Main_pub | 0.411301 | 395 | 806 | 69 | 513 | 55 | 188 | — |
| Main_v2 | 0.404896 | 394 | 810 | 87 | 516 | 53 | 187 | — |
| 阈值降权_v2 | 0.366788 | 378 | 735 | 215 | 460 | 59 | 118 | 2084 |
| MMR_v2 | 0.345713 | 371 | 696 | 52 | 401 | 37 | 57 | — |
| 阈值降权_pub | 0.368575 | 382 | 738 | 252 | 460 | 54 | 119 | 2072 |
| MMR_pub | 0.339950 | 371 | 702 | 75 | 401 | 35 | 64 | — |
| MMR_4gram | 0.344971 | 371 | 704 | 4 | 378 | 37 | 65 | — |

要点：MMR 去重最彻底（近重复对 666→52，4gram 版→4），但新增正例只有 +57（移出 37，净增 +20）；阈值降权改动 2084 个基准 top-10 文档、近重复对只压到 215，却新增 +118 正例（移出 59，净增 +59）；Main_v2 保留 87 对近重复仍新增 +187 正例（移出 53，净增 +134）。**“越去重越好”与数据不符。** train_val 表（`evidence/metrics_train_val.csv`）方向一致：近重复对 446→142（TD_v2）/27（MMR_v2），正例 456→495/469，Main_v2 544。

## 6 P5 统计检验（复用 D 的 `reports/evaluation/bootstrap.py`，B=10000，seed=20261223）

- 逐查询对齐，域内成对重抽样后 13 域等权宏平均取 95% 百分位区间；域内成对符号翻转双侧置换 p（+1 校正）；族内 Holm；胜/平/负按 |差|≤1e-12 记平；零命中题 45 题保留。
- **新检验族 6 个比较**（Holm 族大小 6）：

| 比较 | 差值(pp) | 95% 区间(pp) | p | Holm p | 胜/平/负 | 域升/降 |
|---|---|---|---|---|---|---|
| Main_v2 − NoContext_v2 | +6.77 | [+4.63, +8.90] | 0.00010 | 0.00060 | 255/176/88 | 11/2 |
| MMR_v2 − NoContext_v2 | +0.85 | [+0.17, +1.56] | 0.02070 | 0.02070 | 143/321/55 | 10/3 |
| 阈值降权_v2 − NoContext_v2 | +2.96 | [+1.48, +4.41] | 0.00030 | 0.00090 | 192/251/76 | 10/3 |
| Main_v2 − MMR_v2 | +5.92 | [+3.84, +8.01] | 0.00010 | 0.00060 | 248/173/98 | 11/2 |
| Main_v2 − 阈值降权_v2 | +3.81 | [+2.14, +5.53] | 0.00020 | 0.00080 | 214/182/123 | 11/2 |
| MMR_v2 − 阈值降权_v2 | −2.11 | [−3.39, −0.83] | 0.00040 | 0.00090 | 72/246/201 | 3/10 |

- **旧检验族（仅复算锚点，不是新证据）**：Main_pub − Source +11.17、− R3 +8.61、− NoContext_pub +7.69，逐字段与 `reports/evaluation/paired_tests.csv` 差 0.0。
- **敏感性（探索性，单独列出，不进 Holm）**：MMR_pub − NoContext_pub +0.56 [−0.11, +1.22] p=0.117（不显著）；阈值降权_pub − NoContext_pub +3.42 [+1.65, +5.27] p=0.00010；主基准四词串 MMR_4gram − NoContext_v2 +0.78 [−0.02, +1.56] p=0.081（不显著）；新流程重算 Main_pub − NoContext_pub 与旧族同值。
- **逐域**（`domains.csv`，13 域 × 13 比较 + 均值/胜平负）与**去单域**（`leave_one_domain_out.csv`，169 行）：例如 Main_v2 − NoContext_v2 去掉单域后区间 [5.99（去 quant）, 7.46（去 genealogy）]pp；Main_v2 − 阈值降权_v2 [3.30（去 workplace）, 4.60（去 genealogy）]pp；Main_v2 − MMR_v2 [5.33（去 quant）, 6.70（去 genealogy）]pp，结论不依赖任何单一领域。下降域：TD_v2 降 cardano −2.51 / iota −4.11 / workplace −1.32pp；MMR_v2 降 cardano −2.23 / travel −0.05 / workplace −0.33pp；Main_v2 降 genealogy −1.44 / iota −0.10pp（相对 NoContext_v2）。
- **声明边界**：区间与 p 值条件于固定模型与已选参数，**不包含重训/选参方差**；选参只在 train_fit OOF 上进行，dev 未参与选参但此前已被查看过，不能称盲测；不声称 dev 提升等于隐藏测试提升。逐题长表 `paired.csv`（13 比较 × 519 = 6747 行）可逐行复核。

## 7 文件清单

| 文件 | 内容 |
|---|---|
| `protocol_p4_p5.md` | 预注册协议（先于结果提交，提交 `9638956`） |
| `run_controls.py` | P4 驱动：OOF 分数、相似度矩阵与校验、108 配置网格、选参、dev/train_val 评分、run 生成（本机 238 s） |
| `stats_p5.py` | P5 统计：复用 `bootstrap.paired_test/holm_adjust`，写 `paired.csv`、`domains.csv`、`leave_one_domain_out.csv`、`stats_summary.csv/.json` |
| `paired.csv` / `domains.csv` / `leave_one_domain_out.csv` / `stats_summary.csv` / `stats_summary.json` | P5 交付表 |
| `runs/threshold_demote/<domain>/run_1a_dev.trec.gz`、`runs/mmr/<domain>/run_1a_dev.trec.gz` | 两个主对照的 dev run（13 域，gzip；解压后 SHA-256 见 `evidence/hashes.txt`，26/26 已核对） |
| `evidence/controls_grid_train_fit.csv`、`controls_grid_dev.csv` | 108 配置 × OOF/dev 的 nDCG 与结构指标（含 selected 标记） |
| `evidence/controls_selected.json` | 基准与选参（OOF/选后 OOF、train_val、dev、端点、改变题数） |
| `evidence/metrics_dev.csv`、`metrics_train_val.csv` | 同池 nDCG、前十正例、重复损失 |
| `evidence/per_query_dev.csv` | 10 系统 × 519 题逐题 nDCG@10（P5 输入） |
| `evidence/official_dev_scores.json` | pinned 评分器 10 个 run 的完整输出（逐域 + 宏平均） |
| `evidence/verification.json` | P5 锚点与一致性核对（旧族 0.0、官方评分 1.1e-16 等） |
| `evidence/hashes.txt`、`run_log.txt`、`stats_log.txt` | 135 项 SHA-256（5 个数组 + 130 个 run 文件）、两次运行日志 |
| 仓库外 `runs/p4p5_20261229/` | 相似度矩阵 `.npy`（train/dev × tfidf/4gram）、`nocontext_scores.npz`、10 个 dev run 明文、模型训练无落盘（可重训） |
| `rerank/control_inputs.py`、`rerank/test_control_inputs.py` | 新增：`peer_similarity`、`fourgram_parts`、`contained_from_parts`、`overlap_from_parts`、`reuse_similarity` 与 6 项单测（未改 `features.py`、`controls.py`） |

## 8 复跑

```powershell
# 仓库根目录，本机 .venv-rank；RETECO_OUT 指向含 train.npz/dev.npz 的缓存目录
$env:RETECO_OUT = 'C:/Users/Administrator/WorkBuddy/2026-12-29-15-39-34/runs/fair_20261229'
$env:RETECO_DATA = 'C:/Users/Administrator/WorkBuddy/2026-11-16-01-27-42/reteco/data/reteco_data/track1_tempo'
..\.venv-rank\Scripts\python.exe reports/20261229_p4_p5_controls/run_controls.py $env:RETECO_DATA
..\.venv-rank\Scripts\python.exe reports/20261229_p4_p5_controls/stats_p5.py
..\.venv-rank\Scripts\python.exe -m unittest -v rerank.test_control_inputs rerank.test_controls rerank.test_fair_protocol
```

脚本内断言：OOF/train_val/dev 锚点、矩阵与特征列逐位一致、端点还原原序、pinned 评分器锚点、逐题宏平均=官方评分、旧族复算=已发布配对表；任一不满足即非零退出。环境：Windows x86_64、Python 3.13.14、lightgbm 4.7.0、numpy 2.3.5、scipy 1.17.1、pytrec-eval-terrier 0.5.11，纯 CPU；随机性只有 LightGBM 的三个固定种子与 bootstrap 的固定 seed，两次完整运行结果逐字节一致。

## 9 限制与仍不做的事

- 不声称 Main 学会时间推理；只报告固定候选池下的重排对照。
- 不声称去重无用；阈值降权是有效对照，Main 相对它的剩余优势（+3.81pp）才是候选关系特征的增量证据。
- MMR 的增益小且对相似度/基准敏感；4gram 版本近重复对几乎清零（4 对）但 nDCG 低于 TF-IDF 版本。
- 45 题池内零正例无法补救；仅 dev（519 题）与 train_val（348 题）内部验证，无隐藏测试结论。
- 未运行项（不在本次范围）：ReasonIR 新查询首阶段召回（P0，缺 8B 模型与文档索引）、Backup A 演练、论文并入本结果（待 D/C/A）。
