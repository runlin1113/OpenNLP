# GloVe 平均池化稠密检索（课内方法组 · 组员 B）

> 课程项目：SemEval-2027 Task 1 RETECO / Track 1a（TEMPO）
> 对应任务板 `rvB4KG` 的「组员 B：基础稠密向量检索（词向量，课内扩展）」。
> **定位：对照组**。与组员 A 的从零 BM25 共用同一份预处理、同一 v1.1 数据、
> 同一 TREC run 格式与同一公共评分口径，用来证明「加时序模块能提升 nDCG@10」。
> 本方法**不含任何时间抽取 / 时间过滤 / 年份加权 / 时序重排**。

---

## 1. 方法（只用课内 NLP 基础，不用大模型 Embedding）

1. **统一预处理**：`preprocess.tokenize()`，与组员 A 目录**逐字节同源**（sha256 相同）。
   NFKC → 小写 → 去 HTML → 按非字母数字切分 → 去停用词；保留年份数字 token，
   但数字不在 GloVe 词表中，会按**普通 OOV 词**跳过；无词干。
2. **词向量**：GloVe 6B / 100d（400,000 词，float32，word2vec text）。
   由 `download_glove.sh` 下载并校验 sha256；**不入库**。
3. **平均池化**：文档 / query 的 in-vocab 词向量取算术平均，再 L2 归一化；
   全 OOV 文本为零向量。文档侧用 `scipy` 稀疏词频 CSR × 词向量矩阵批量计算，
   按 `batch_docs=10000` 分批，避免为 4 亿 token 一次性建矩阵。
4. **检索**：余弦相似度 = 归一化向量点积，全库检索；
   `score` 降序、平局 `doc_id` 降序（与 A 的 tie-break 完全一致）。
5. **输出**：官方 TREC 六列 `qid Q0 docid rank score tag`；
   深候选 `top-1000`（本地，不入库），主 run `top-100`（入库，符合《组员阅读/README.md》）。

**为什么这是有效对照**：把文档里的 `2023` 换成 `2017`，GloVe 文档向量**逐位不变**
（年份被当 OOV 丢弃）；BM25 则把年份当低权重普通词。两种方法都分不清
「主题词重合但事件时间不符」的硬负例。`demo_glove.py` 里有可复现的严格自检。

---

## 2. 实测结果（RETECO v1.1，13 域等权宏平均，组内 `file_rank` 口径）

| run ID | 范围 | nDCG@10 | 覆盖 |
|---|---|---:|---|
| `20261210_shirako_glove_meanpool_dev_top100` | dev 全 13 域 / top-100 | **0.06545822927183406** | 519/519 查询 |
| `20261210_shirako_glove_meanpool_train_top100` | train 全 13 域 / top-100 | **0.06275868234473725** | 1211/1211 查询 |
| `20261210_shirako_glove_meanpool_dev_no_stopwords_ablation` | dev 消融 / top-100 | **0.05836795791604559** | 519/519 查询 |

对照（同一数据与评分口径）：

| 方法 | dev macro | train macro | 停用词消融 Δ (dev) |
|---|---:|---:|---:|
| 官方 v1.1 BM25 基线（组内 rank 口径） | 0.114674 | 0.107538 | — |
| 组员 A：从零 BM25 | 0.168260 | 0.145486 | −0.046796（13 域全降） |
| **组员 B：GloVe 平均池化** | **0.065458** | **0.062759** | **−0.007090**（域间不一致） |

关键结论（详见 `20261210_shirako_GloVe实验分析.md` 与结果表）：

- GloVe 在 **13 个域全部低于 BM25**（0/13），也低于官方 v1.1 基线。
  这不是「BM25 更强」的普适结论，而是**课内最朴素的静态词向量平均池化**的局限：
  无 IDF 加权、无词干、OOV 丢弃、长文档被普通词稀释。
- dev 上 `law` / `monero` / `quant` 的 nDCG@10 = 0（top-100 未召回相关文档），
  如实保留，没有挑好看的域汇报。
- 消融效应（−0.0071）远小于 BM25（−0.0468），且 iota / law 反而上升：
  平均池化对停用词过滤远不如词频检索敏感。
- 官方 `score_runs.py` 对三套 run 的 macro 与组内 `file_rank` 口径 **diff = 0.0**；
  13 域 × 3 套共 39 份主 run 全部通过格式检查。

---

## 3. 环境与可复现三件套

| 项目 | 值 |
|---|---|
| 数据 | `DataScience-UIBK/RETECO-SemEval2027` v1.1，revision `c21e10ba8aa60eaa201f60fc4604364469c5ec17` |
| 词向量 | `glove.6B.100d.txt.gz`，134,409,071 bytes，sha256 `22d27d5f0080da2a57f48e6691af7b18aa39e96a54ef6fad02d9456a117239e1` |
| 官方代码 | RETECO starter kit，commit `7ee8acfa711639290bed5ff5b5a5aad9480ba539`（不入库） |
| 主实现 | CPython 3.13.14；`numpy 2.5.4` + `scipy 1.18.1`（`requirements.txt`） |
| 交叉校验 | `pytrec_eval-terrier 0.5.11`（官方 `score_runs.py`） |
| 硬件 | Windows 11 x86-64，32 逻辑 CPU，纯 CPU 无 GPU |
| 随机性 | **无随机性、无训练**，不需要随机种子；`OFFICIAL_SPLIT_SEED=20270101` 仅记录官方划分来源 |
| 配置 | `PreprocessConfig` 指纹 `b018766d93bf52f0`（与组员 A 主档一致） |
| 提交哈希 | `results/20261210_shirako_glove_meanpool_PROVENANCE.md` |

输入 / 输出 sha256：`results/20261210_shirako_glove_meanpool_{input,output}_sha256.json`。
输入哈希与组员 A 复用同一份（同一 v1.1 语料）；输出哈希覆盖 39 份主 run、
评分与格式检查 JSON，以及本地可重建的 top-1000 深候选。

---

## 4. 重跑步骤

```bash
# 0) 依赖：numpy + scipy（主方法），pytrec_eval-terrier（官方 scorer 交叉校验，可选）
pip install -r requirements.txt

# 1) 数据：v1.1 全量 Track 1 语料（13 域，约 2.7 GB，不入库）
bash download_corpus.sh <DATA_DIR>/track1_tempo

# 2) 词向量：GloVe 6B 100d（约 128 MB，不入库，脚本校验 sha256）
bash download_glove.sh <GLOVE_DIR>

# 3) 官方 starter kit（score_runs.py / format_checker.py，不入库）
#    从 https://github.com/DataScienceUIBK/RETECO 的 starter_kit/ 取

# 4) 全量复现：train + dev + 停用词消融，13 域，4 并发；输出 top-100 主 run 与双口径评分
PY="<numpy+scipy python>" PY_EVAL="<pytrec_eval python>" \
DATA=<DATA_DIR> GLOVE=<GLOVE_DIR>/glove.6B.100d.txt.gz \
STARTER=<官方 starter_kit>/score_runs.py \
OUT=<OUT_DIR> CACHE=<CACHE_DIR> JOBS=4 \
bash run_all_glove.sh

# 5) 链路自检（合成语料 + 合成词向量，明确标注「非真实 dev 分数」）
python demo_glove.py
```

`run_all_glove.sh` 的五个阶段：预热词表缓存 → train 全量（首次文档向量化并缓存）
→ dev 全量（缓存命中）→ 停用词消融 dev → `make_top100.py` 裁主 run
→ `score_file_rank.py`（组内口径）+ 官方 `score_runs.py`（交叉校验）。
文档向量按「域名 + 配置指纹 + GloVe sha256」缓存，dev / train 复用，避免重复计算。

---

## 5. 目录与产物

```
inclass/20261210_shirako_glove_meanpool/
  glove_retrieval.py          主实现：GloVe 加载 / 稀疏平均池化 / 余弦检索 / TREC run
  preprocess.py               与组员 A 逐字节同源的统一清洗
  make_top100.py              top-1000 → top-100 主 run（与 A 同源）
  score_file_rank.py          组内 file_rank 公共评分（与 A 同源）
  demo_glove.py               合成数据链路自检
  build_deliverables_glove.py 生成登记 / 方法报告 / 结果表 / 哈希清单
  download_corpus.sh          与 A 同源的语料下载
  download_glove.sh           词向量下载 + sha256 校验
  run_all_glove.sh            全量复现入口
  requirements.txt            依赖锁
  README.md / 20261210_shirako_GloVe实验分析.md

results/20261210_shirako_glove_meanpool_*/
  *_dev_top100/               dev 13 份主 run + 评分 + 登记 + 方法报告 + 结果表
  *_train_top100/             train 13 份主 run + 评分 + 登记
  *_dev_no_stopwords_ablation/ 消融 13 份主 run + 评分 + 登记
results/20261210_shirako_glove_meanpool_{input,output}_sha256.json
results/20261210_shirako_glove_meanpool_PROVENANCE.md
```

原始语料、词向量、top-1000 深候选、文档向量缓存均**不入库**，由上述脚本重建。

---

## 6. 已知限制与待组内确认

1. **锚点口径**：根 README / 方法手册仍写 `0.0967`（v1.0 dev），v1.1 应为
   `0.114674`；基线报告 §2.2 已明确 v1.0 不能验收 v1.1。本目录未改共享文件。
2. **IOTA 公共参考评分未运行**：依赖 `handoff/` 公共评分器与参考 run，
   基线报告附录 A 说明交接包未上传 GitHub，本仓库无 `handoff/` / `baseline/`。
   已如实标注「未运行／待基线组复核」，未拿自己的 run 冒充。
3. 未采集峰值 RAM/VRAM、无独立成员复核、无显著性检验（登记中均标注未测量）。
4. `--pooling max` 已实现但未纳入正式实验；未做 50d/300d、IDF 加权池化对照。
5. 词向量对照只覆盖 Track 1a；Track 2c 不在本组范围。

---

> **学术诚信**：代码与文档由 AI 辅助起草，**所有数值来自实际保存的 run 与评分文件**。
> 正式写入结题报告前，须经小组逐句审核改写、核对文献 BibTeX 并体现自己的思考；
> 直接提交未经审核的大模型生成内容违反课程规定。
