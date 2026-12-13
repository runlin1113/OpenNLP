# IDF 加权平均池化 · 组件级消融（合并口径）

唯一改变因素：文档池化方式从平均池化改为 IDF 加权平均池化；
查询侧仍是平均池化，语料、查询、停用词表（NLTK 198 词）、GloVe 词向量、
top-k、同分规则、评分口径、代码全部固定。

公式与组员 B 的 `idf_weighted_document_pass` 一致：
`idf(t) = ln((N+1)/(df(t)+1)) + 1`，
`doc_vec = sum(count(t)*idf(t)*E[t]) / sum(count(t)*idf(t))`，
之后同样做 L2 归一化 + cosine。实现位于
`inclass/20261210_shirako_glove_merged/glove_retrieval.py` 的 `pooling="idf"` 分支
（`_domain_idf` + CSR 词频矩阵按列乘 IDF）。

## 实测（dev 13 域等权宏平均 nDCG@10）

| 档位 | dev macro | Δ vs 主档 |
|---|---:|---:|
| 主档（平均池化） | 0.0699225645 | — |
| **IDF 加权池化** | **0.0579983473** | **-0.0119242172** |

组内 file_rank 口径与官方 `score_runs.py` / `pytrec_eval` **逐位一致**
（13 域 `macro_abs_diff = 0.0`）；13 份主 run 全部通过格式检查
（`format_top100_idf.json`，51900 行）。

**这是一条负结果**：在本组「静态 GloVe + 无时间模块 + 无词干」的设置下，
IDF 加权池化反而低于朴素平均池化，如实保留，不做选优或重跑挑好看的域。
它没有统计显著性检验，不能外推为「IDF 加权对稠密检索普遍有害」。

重跑入口：`inclass/20261210_shirako_glove_merged/run_idf_ablation.sh`。
