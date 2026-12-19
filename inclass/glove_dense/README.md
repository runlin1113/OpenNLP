# 课内方法组：GloVe 基础稠密检索（jiangqianhua）

本目录实现 RETECO Track 1a 的无时间感知对照组：预训练 GloVe 词向量 → 平均池化 → L2 归一化 → 余弦相似度 → 全库 top-100 TREC run。

**这不是冲榜方法**。它用于与组长提交的 BM25 基线、后续时序感知系统进行公平对照，并为消融实验提供“完全无时间模块”的参考点。

- 方法报告与真实结果：[方法报告.md](方法报告.md)
- 主实验登记：`../../results/20261205_memberB_glove100_mean/experiment_registration.json`
- 消融登记：`../../results/20261205_memberB_glove100_idf_weighted/experiment_registration.json`
- 全量哈希证据：`../../results/20261205_memberB_glove100_evidence.json`

## 文件

| 文件 | 作用 |
|---|---|
| `download_data.py` | 下载固定 revision 的 RETECO v1.1 Track 1a 文件 |
| `download_model.py` | 下载 GloVe 6B.100d 词向量 |
| `preprocess.py` | 查询与文档共用的固定英文预处理 |
| `retrieve.py` | 全库检索、TREC run 与原始相似度输出 |
| `score.py` | 团队 rank 口径 nDCG@10、分域/逐查询结果、独立公式复核 |
| `test_pipeline.py` | 预处理、归一化、nDCG、TREC 读写单元测试 |
| `build_evidence.py` | 生成实验登记与 SHA-256 证据清单 |
| `stopwords_en.txt` | 固定 NLTK 英文停用词表 |
| `requirements.txt` | 实际运行环境 |

## 关键口径

- 数据 revision：`c21e10ba8aa60eaa201f60fc4604364469c5ec17`
- 模型：`SLU-CSCI4750/glove.6B.100d.txt`，revision `1947a5a81ebbd83f2c831b58f308d1f11d6c6954`
- 检索范围：13 领域全库，train 1,211 / dev 519 条官方查询，缺失查询计零
- 评分：pytrec_eval，field rank 转严格递减 score，领域等权宏平均
- 同分：按官方语料文件原顺序稳定排序
- 时间模块：无。不得为了“提分”加入时间抽取、查询改写或重排。

详细命令见方法报告第 3 节。运行前请先领取基线组公共评分器；当前仓库只发布模板和报告，没有可执行公共评分代码。
