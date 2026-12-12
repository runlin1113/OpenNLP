# 从零实现 BM25 · 课内方法组（组员 A / shirako）

> 本目录只放**课内方法组组员 A**的从零 BM25 实现与复现材料。
> 词向量检索对照（组员 B）、其他组的代码与结果均不在本目录，互不覆盖。
> 本 README 由 AI 辅助起草，**结题报告正式引用前须经小组成员逐句审核改写**。

## 1. 定位与边界

- 课程要求「课内一个方法实现」：手写 BM25 打分，作为不带时间感知的**对照组基线**。
- **不含任何时间抽取、时间过滤、时间加权或重排模块**；年份 token 与普通 token 走完全相同的统计路径。
- 不调用 `rank_bm25` / `pyserini` / `gensim` / `sklearn` 等现成 IR 库；倒排索引、df/IDF、词频饱和、长度归一、打分与排序全部自己写，只用 Python 标准库。
- 词向量检索对照由组员 B 完成；本目录只提供共用的 `preprocess.tokenize()` 接口，保证两套方法用**完全相同的清洗逻辑**，消融才有效。
- 本目录不含原始语料（2.7 GB，`download_corpus.sh` 重建），也不含深候选 top-1000 run（可由 `run_all.sh` 重建）。

## 2. 课程出处、公式与分词

概率相关框架与 BM25 见 Robertson and Zaragoza (2009)；nDCG 评价见 Järvelin and Kekäläinen (2002)。两篇均为基线复现报告已使用的真实文献，正式引用请以报告的 BibTeX 为准。

```
IDF(t)     = ln( 1 + (N - df(t) + 0.5) / (df(t) + 0.5) )
score(q,d) = Σ_{t∈q} IDF(t) · tf(t,d)·(k1+1) / ( tf(t,d) + k1·(1-b+b·|d|/avgdl) )
k1 = 0.9, b = 0.4
```

- `N / df / |d| / avgdl` 的分母语料是**该领域的完整 `documents.jsonl`**（train 与 dev 共用同一语料，符合官方设定）。
- 查询侧：`Σ_{t∈q}` 对查询去重后的词项累加，**不带 IDF 查询权重、不带查询词频饱和**（课内文档侧 BM25 公式）。
- 分词：Unicode NFKC → 小写 → 去 HTML → 按非字母数字切分 → 去停用词；**保留数字/年份 token**，无 Porter 词干；`|d|` 在去停用词后统计。
- 排序：score 降序，平局 docid 降序；写入六列 TREC `qid Q0 docid rank score tag`，rank 从 1 递增。

### 与官方实现的三层区分（容易混淆，务必分清）

| | 实现 | 分词 | 打分 | 作用 |
|---|---|---|---|---|
| ① 官方正式基线 | `official_baseline.py` + Pyserini Lucene analyzer + gensim LuceneBM25Model | 英文停用词 + **Porter 词干** | `IDF=log(N+1)-log(df+0.5)`，**查询侧也带 IDF 权重**，未归一化稀疏内积 | 基线组复现对象，v1.1 dev = **0.11467358**（组内 rank 口径） |
| ② 官方纯 Python starter | `starter_kit/bm25.py` | 简单小写切分 | 文档侧 BM25，与本实现公式一致 | 「与库实现误差 ≤ 0.01」的核对对象 |
| ③ 本目录（课内组） | `bm25_scratch.py` | 小写 + 标点切分 + 去停用词，**无词干** | 文档侧 BM25 | 对照组 |

基线复现报告 §2.3 已明确：① 与「仅文档侧采用 BM25 权重的课程公式」**不等价**，总分接近不能证明实现一致。因此本目录的 nDCG 与 ① 的 0.1147 存在系统性偏差，来源是**分词器 + 查询侧权重**，不是公式写错，也**不能解读为「课内方法更强」**。

验收「与库实现误差 ≤ 0.01」的落点是 ②：`verify_formula.py` 在 `ALIGN_CONFIG`（同一份 token 输入）下逐文档核对 ② 的 `N / avgdl / doc_len / idf / _score`，13 域误差 0；iota 单域端到端对照亦为 0。

## 3. 环境与依赖

| 项目 | 值 |
|---|---|
| 主实现 | CPython **3.13.14**（Windows 11, x86-64, 32 逻辑 CPU），**仅标准库** |
| 交叉校验 | `pytrec_eval-terrier 0.5.11`、`numpy 2.5.4`（独立 venv，不参与 BM25 主方法） |
| 官方 starter kit | 固定 commit `7ee8acfa711639290bed5ff5b5a5aad9480ba539`（不入库，获取命令见 `verify_formula.py` 头部） |
| 数据 | `DataScience-UIBK/RETECO-SemEval2027` v1.1，revision `c21e10ba8aa60eaa201f60fc4604364469c5ec17` |
| 随机性 | BM25 为确定性算法，**无随机种子**；`OFFICIAL_SPLIT_SEED=20270101` 只记录在 manifest 中作为官方划分来源说明，本方法不使用 |

`requirements.txt` 中除 `pytrec_eval-terrier` 外全部为可选/注释，主方法零第三方依赖。

## 4. 如何复现

```bash
# 0) 进入本目录
cd inclass/20261210_shirako_bm25_scratch

# 1) 下载 v1.1 数据（train 1211 / dev 519，原始语料不入库）
bash download_corpus.sh ../../reteco_data/track1_tempo

# 2) 全量复现：train+dev 13 域、top-100 主 run、top-1000 深候选、双口径评分、停用词消融
#    （DATA / OUT / STARTER 按你的实际目录调整；原始语料务必放在仓库外或加入 .gitignore）
PY_EVAL="<装了 pytrec_eval 的 python>" \
  DATA=../../reteco_data OUT=../../runs_full \
  STARTER=../../RETECO_starter/starter_kit/score_runs.py \
  bash run_all.sh

# 3) 单独重评分（组内 file_rank 口径，零依赖）
python score_file_rank.py --data ../../reteco_data \
  --runs ../../runs_full/top100_dev --split dev \
  --json-out results/20261210_shirako_file_rank_dev.json

# 4) 公式核对（需官方 starter kit）
python verify_formula.py --starter ../../RETECO_starter/starter_kit \
  --data ../../reteco_data --max-docs 20000

# 5) 合成小语料链路自检（不是 dev 分数，禁止写入报告/对比表）
python demo.py
```

一键脚本 `run_all.sh` 的输出目录结构：

```
runs_full/
├── deep_train/  deep_dev/                  # top-1000 深候选（可重建，不入库）
├── top100_train/  top100_dev/              # 组内要求的 top-100 主 run（入库）
├── score_file_rank_{train,dev}.{json,md}   # 总体 / 分域 / 逐查询
├── official_score_{train,dev}.json         # 官方 score_runs.py 交叉校验
├── *_format_check.json                     # 六列 / rank / score 非递增校验
└── ablation_no_stopwords_*                 # 消融：唯一改变因素 = 停用词过滤
```

## 5. 结果位置与评分口径

正式结果在仓库 `results/20261210_shirako_bm25_scratch_*/`：

| 目录 | 内容 |
|---|---|
| `..._dev_top100/` | dev 主 run（13 域）、file_rank 评分、官方 scorer 交叉校验、格式检查、实验登记、方法报告 |
| `..._train_top100/` | train 主 run（13 域）与评分 |
| `..._dev_no_stopwords_ablation/` | 消融 run 与评分 |

评分按 `组员阅读/README.md` 的组内口径：**按 run 文件 rank 列顺序**、全部官方查询、缺失计零、域内查询平均后 13 域等权宏平均；`score_file_rank.py` 同时输出官方 `pytrec_eval` 口径以便对照。本方法的 run 在 top-10 内无真实同分，因此两种口径数值相同（逐查询 diff = 0）；这不代表两种口径天然等价（基线组 travel/dev 有一个真实同分查询，见基线报告 §4.2）。

**未运行 / 未领取**：`组员阅读/README.md` 要求的「先用真实 IOTA 参考排序重评分（dev nDCG@10 = 0.3308928651449816）」，依赖基线组 `handoff/` 公共交接包中的参考 run 与公共评分器；基线报告附录 A 明确该交接包保存在本地工作目录、**未上传 GitHub**，本仓库目前没有 `handoff/` 与 `baseline/`。因此该校验本次**未运行**，不做等价替代的声称。本目录用 `官方 score_runs.py + 自实现 file_rank 评分` 做交叉校验，并在实验登记中标注「待基线组复核」。

## 6. 可复现三件套索引

| 要件 | 位置 |
|---|---|
| 配置 | 每域 `manifest_*_*.json` / `config_1a_*.json`（k1/b/top-k/分词配置指纹） |
| 环境 | 本 README §3 + `requirements.txt`；依赖版本与 Python 版本 |
| 输入哈希 | `results/20261210_shirako_bm25_scratch_input_sha256.json`（13 域 documents / examples / qrels 的 sha256 与字节数） |
| 输出哈希 | 各实验目录登记 JSON 的 `outputs.output_sha256` |
| 代码版本 / 提交哈希 | 见本分支 PR 描述与 `实验登记.json` 的 `provenance.local_commit_and_changes` |
| 随机种子 | 无随机性；manifest 的 `seed_note` 说明 |

## 7. 已知限制

1. 与官方正式基线的分数不可直接比较（分词器 + 查询侧权重不同），见 §2。
2. 词向量检索对照由组员 B 完成，本目录不越界实现。
3. IOTA 公共参考评分未运行（缺 `handoff/` 交接包），待基线组复核。
4. 深候选 top-1000（约 36 MB）不入库，用 `run_all.sh` 重建；原始语料不入库。
5. `run_alignment_check.sh` 为**未跑完的存档脚本**：官方 starter 的 `search()` 对每 query 全表扫描 N 篇文档，13 域端到端预计 80 分钟以上；验收已改用 `verify_formula.py` 的逐文档公式核对 + iota 端到端覆盖。
6. 根 `README.md` 与 `方法手册.md` 仍写「官方 BM25 基线 dev = 0.0967」，那是 **v1.0**；v1.1 为 0.1147（基线报告 §2.2 已明确「v1.0 的 0.0967 不能用作 v1.1 的验收线」）。本分支**不修改根目录共享文件**，请在 PR review 时统一更新。

## 8. 学术诚信

本报告与代码由 AI 编码助手辅助起草/实现；**所有数值均来自实际保存的 run 与评分文件**，无估算、无编造。合成 demo 语料的分数明确标注为链路自检，未进入任何结果表。正式写入结题报告前，须由小组成员核对内容、署名、引用与课程对 AI 辅助的要求，并逐句改写文字表述。
