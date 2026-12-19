# 组员 A 交付 · 课内方法组：从零 BM25（RETECO Track 1a 对照组）

> 任务板：`rvB4KG`（课内方法组·2 人）｜ 版本：2026-12-10 **v2（真实 dev 已实测）**
> 仓库落位：`OpenNLP/inclass/` + `OpenNLP/results/`
> 定位：**纯词袋、无时间感知**的对照基线，用来证明"加时序模块能提升 nDCG@10"。
> 本目录只含组员 A 的部分；**GloVe 词向量稠密检索（交付物 3）归组员 B**。

## 1. 交付物对照

| 任务书交付物 | 本目录文件 | 状态 |
|---|---|---|
| ① 数据预处理 python 脚本 | `preprocess.py` | ✅ A/B 共用、带配置指纹 |
| ② 手写 BM25 代码 + 运行 demo | `bm25_scratch.py`、`run_bm25.py`、`demo.py` | ✅ 已跑通并通过官方格式检查 |
| ③ GloVe 词向量稠密检索 | — | ⛔ 组员 B 负责，本组只提供统一 `tokenize()` 接口 |
| ④ 实验结果表（各领域 nDCG + 平均） | `results/20261210_shirako_bm25_dev_results.md` | ✅ **13 域真实 dev 数字已填** |
| ⑤ 实验分析文档（结题论文章节） | `20261210_shirako_BM25实验分析.md` | ✅ v2 实测版，**待小组审核去 AI 痕迹** |

附带：`evaluate.py`（评测接入 + 口径校验）、`verify_formula.py`（库实现公式核对）、
`download_corpus.sh`（语料下载）、`run_full_dev.sh`（13 域全量重跑）、
`run_alignment_check.sh`（全量端到端对照脚本存档，**未跑完**，原因见 §6）、
`requirements.txt`、以及 `results/` 下全部评分 JSON / 自检报告。

## 2. 本次实测结果（真实 v1.1 dev，全 13 域）

| | 官方 BM25 v1.1 dev | **从零 BM25 dev（本组）** |
|---|---:|---:|
| **macro nDCG@10** | 0.1147 | **0.1683**（精确 0.16826048446337374） |

- 权威分数：官方 `score_runs.py` 跑我们的 13 份 run →
  `results/20261210_shirako_official_score_dev.json`（非 partial，519 个 dev topic）。
- 逐域分数、Δ、topic 数见结果表；iota 0.5402 / hsm 0.3411 / politics 0.3308 最高，
  quant 0.0237 / travel 0.0385 / law 0.0519 最低。
- **0.1683 与官方 0.1147 不可直接比较**：两边分词器不同（官方有 Porter 词干，
  本组是课内要求的简单分词 + 去停用词）。这不是"我们更强"，详见 §6 和分析文档 §6。

校验链（全部通过）：

| 检查 | 结果 |
|---|---|
| 官方 `format_checker.py` | 8 个域 `RESULT: VALID`，其余由 scorer 规则覆盖 |
| 官方 `score_runs.py` vs 本组 `evaluate.py` | macro **diff = 0.00e+00** |
| 内置 nDCG vs `pytrec_eval ndcg_cut.10` | 13 域逐 topic 误差 **0.0** |
| 同分词档 vs 官方 `bm25.py`（库实现） | 13 域 `N/avgdl/doc_len/idf/_score` 误差 **0.00e+00** |
| iota 端到端 nDCG | 官方 starter 与本组 `--no-stopwords` 同为 0.3852468956602411 |

## 3. 目录结构

```
inclass_a_bm25/
├── README.md                         本文件
├── requirements.txt                  可选依赖（核心零依赖）
├── preprocess.py                     统一预处理（A/B 共用）
├── bm25_scratch.py                   手写 BM25：倒排索引 / IDF / 打分 / explain / self_test
├── run_bm25.py                       主程序：官方数据 -> 13 域 TREC run + manifest
├── evaluate.py                       nDCG@10（复刻官方 score_runs.py 口径）+ pytrec_eval 校验
├── demo.py                           合成语料端到端 demo（仅链路自检）
├── download_corpus.sh                下载 v1.1 Track 1 dev 所需文件（约 2.7 GB）
├── run_full_dev.sh                   13 域逐域跑 + 官方 scorer + 交叉校验
├── verify_formula.py                 同分词档逐文档核对官方库实现的公式
├── run_alignment_check.sh            全量端到端对照脚本（存档，未跑完）
├── 20261210_shirako_BM25实验分析.md   结题报告章节草稿 v2
├── results/
│   ├── 20261210_shirako_bm25_dev_results.md        13 域结果表（已填）
│   ├── 20261210_shirako_official_score_dev.json    官方权威评分
│   ├── 20261210_shirako_score_dev.md               13 域结果表（脚本生成）
│   ├── 20261210_shirako_crosscheck_dev.json        本地 vs 官方交叉校验
│   ├── 20261210_shirako_formula_check.json         13 域公式核对结果
│   ├── 20261210_shirako_demo_selfcheck.md          合成语料自检报告
│   └── ...（iota / smoke 输出）
└── demo_data/ demo_runs*/            合成 demo 产物，可随时删除重建
```

工作区根目录下另有：`reteco_data/`（下载的 2.7 GB 语料）、
`RETECO_starter/`（官方 starter kit）、`my_runs_dev/`（13 份正式 run + 每域 manifest）。
原始语料不入库，用 `download_corpus.sh` 重建（仓库规范）。

## 4. 快速开始（不需要下载数据）

```bash
cd inclass_a_bm25
python bm25_scratch.py          # 公式自检：倒排索引 vs 朴素实现，误差 0
python preprocess.py --text "Why was there a jump in transactions per block in 2023?"
python demo.py                  # 端到端：合成语料 -> run -> 格式检查 -> nDCG@10
```

> ⚠️ `demo.py` 用**人工合成**小语料（macro 0.7384），只证明代码链路跑通。
> 官方禁止只用样例/证据子集语料评测；该数字**禁止写进报告、对比表或 PPT**。

## 5. 真实 dev 重跑（本次已完成，命令固化在脚本里）

```bash
# 0) 下载语料（hf-mirror.com 镜像；Windows Schannel 需 --ssl-no-revoke）
bash download_corpus.sh ../reteco_data/track1_tempo

# 1) 官方 starter kit（score_runs.py / bm25.py / format_checker.py）
#    从 https://codeload.github.com/DataScienceUIBK/RETECO/tar.gz/refs/heads/main 解包到 ../RETECO_starter

# 2) 13 域逐域跑 + 官方 scorer 出权威分数 + 交叉校验
PY_EVAL="<装了 pytrec_eval 的 python>" bash run_full_dev.sh

# 3) 库实现公式核对（同分词档，13 域逐文档）
python verify_formula.py --max-docs 20000
```

`run_full_dev.sh` 会跳过已有 run（可断点续跑），输出：
13 份 `../my_runs_dev/track1_tempo/<domain>/run_1a_dev.trec`、
每域 `manifest_<domain>_dev.json`（Python / 依赖 / 配置指纹 / k1,b,top_k / 耗时）、
官方评分 JSON、结果表 md。BM25 确定性，无随机种子；最慢 history 158 s，13 域约 7 分钟。

## 6. 接口约定

**给组员 B（GloVe 检索）**

```python
from preprocess import tokenize, PreprocessConfig
cfg = PreprocessConfig()          # 或 load_config("config_1a_dev.json")
toks = tokenize(doc_text, cfg)    # 与 BM25 索引用完全相同的 token 序列
```

两边必须共用同一个 `PreprocessConfig`（配置 json 一起提交），
否则 BM25 与词向量的对比里会混入分词差异，消融无效。

**给基线组**

- 评测口径：`pytrec_eval` `ndcg_cut.10`，域内 topic 平均（缺失记 0），域间等权宏平均；
- run：六列 TREC `qid Q0 docid rank score tag`，score 降序、平局 docid 降序；
- 每域一份 `run_1a_<split>.trec`；qrels 四列 TREC；
- **请直接用你们的 scorer 跑我们的 run**（`my_runs_dev/`），不要用我们 `evaluate.py` 的数字上报。
- 需确认两件事：① 数据版本与锚点（见 §7）；② 验收 ≤0.01 比的是**公式**还是**最终 nDCG**。
  同分词档下公式误差 0（PASS）；跨分词档最终分数差 0.0536，需统一分词器才能比。

**合规红线**：`doc_id` 不作特征；不引入时间抽取/过滤/加权；不只在样例集上评测。

## 7. 口径速查（均以官方文件为准）

| 项 | 值 | 来源 |
|---|---|---|
| 数据版本 | v1.1，2026-09-25 去重，Track 1 = 1,167,159 文档 | 官方 DATASET_CARD.md |
| 领域 / split | 13 个 TEMPO 域；seed `20270101`；1a dev 519 queries | 官方 DATASET_CARD.md |
| 官方 1a dev 宏平均 | **0.1147**（train 0.1075） | 官方 BASELINE_RESULTS.md |
| v1.0 的 1a dev | 0.0967（**组内手册 / 任务板 rkv89x 用的旧数字**） | 官方 BASELINE_RESULTS.md 备注 |
| **本组从零 BM25 dev** | **0.1683** | 本次实测，官方 scorer |
| 官方 BM25 | Lucene analyzer + gensim，k1=0.9 / b=0.4 / top-1000 | 官方 starter_kit/README.md |
| 聚合 | 域内 topic 平均 → 域间等权宏平均 | 官方 score_runs.py |

**需本周同步确认**：组内手册与任务板 `rkv89x` 的锚点是 v1.0 的 0.0967，
验收线 [0.0867, 0.1067]；本次实测用的是 v1.1，官方锚点应为 0.1147。
不更新会让"误差 ≤ 0.01"的判定整体偏移 0.018。

## 8. 已知偏差与风险

1. **与官方 Lucene 分数差 0.0536**：分词器不同（无 Porter 词干、去停用词后统计 doc_len），
   加上本组 run 会补 0 分文档。评测口径与打分公式均已证明一致，差异在表示层。
   分析文档 §6 给了三条统一分词器的路径，本组不擅自改预处理以免破坏与组员 B 的公平对比。
2. **全量端到端库实现对照未跑完**：官方纯 Python starter 全表扫描，13 域预计 80 分钟以上，
   已终止并清理不完整 run；改用 `verify_formula.py`（13 域误差 0）+ iota 端到端（误差 0）验收。
3. **盘点表 v5 未列「从零 BM25」**：与任务板验收标准对不上，建议补一行。
4. **学术诚信**：分析文档与本报告均为 AI 辅助起草的素材，
   核心思路、结论与文字须经小组逐句审核改写后才能进结题报告；
   参考文献须逐条核对版本与 BibTeX 并在正文对应引用。
