# 数据泄漏与结论表述检查

## 检查范围

PR #2 的 4 套实现目录、PR #3 的 `inclass/glove_dense/`、全部 223 份 run、
两侧的报告 / 实验登记 / 结果表，以及本集成分支新增文档。

## 结果

| 检查项 | 结论 | 证据 |
|---|---|---|
| 检索阶段是否读 qrels | 否 | 代码检索路径只读取 `documents.jsonl` 与 `examples_{split}.jsonl`；`qrels_*` 仅出现在 `score.py` / `score_file_rank.py` / `verify_formula.py` / `build_evidence.py` 与下载脚本。`retrieve.py` 顶部明确声明这一点 |
| train / dev 是否混用 | 否 | `run_1a_train.trec` 由 `examples_train.jsonl` + `qrels_train.txt` 生成，dev 同理；run 校验中每个文件的 qid 与对应 split 的 qrels 主题集合完全一致（`qids_extra_in_run` 见原始校验 JSON） |
| 文档是否跨 split 泄漏 | 否 | 两侧都使用同一域的全量 `documents.jsonl` 作为检索库（这是 Track 1a 的规定做法），查询按 split 分离；没有把 dev 查询写入检索库 |
| 年份 / 时间字段是否被用作答案线索 | 未发现 | PR #2 文档与自检明确「年份只是普通 token」；PR #3 GloVe 把年份当普通 OOV 丢弃（合成自检：2023→2017 文档向量逐位不变）。两侧都**没有**时间感知模块，因此不存在用时间标签泄漏答案的路径 |
| 未知 docid / 重复文档 | 0 | 223 份 run 汇总：`unknown_documents=0`、`duplicate_documents=0` |
| dev 事后分析是否被写成预注册结论 | 需在论文改写时处理 | 三套口径的选择（198 词表、docid 降序、merged 主线）都是在看到 dev 结果后由组内书面决定；现有报告把它们描述为「决定依据」而非预注册假设，但结题报告不得写成事先设定的结论 |
| 是否把负结果选优隐去 | 否 | GloVe 13 域全部低于 BM25、`law`/`monero`/`quant` 零分、IDF 加权池化为负结果，均原样保留 |
| 显著性 / 独立复核 | 未完成 | 不得写「显著优于」「证明」等因果或统计结论 |

## 集成动作的影响

本次集成分支只新增文档、验证脚本与官方 scorer 的公共副本；没有改动任何 run、语料、
qrels、查询文件或模型输入。因此上述结论对集成前后同样成立；19 组重评分逐位一致也反证了这一点。
