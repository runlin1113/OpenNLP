# 可复现索引：提交哈希与版本锁（合并口径重跑 · 组员 B / GloVe 稠密检索）

本文件补齐《组员阅读/README.md》「可复现三件套」中的提交哈希与版本锁，
对应 **合并口径重跑**（采用组员 B 的 NLTK 198 词停用词表）。
旧口径产物 `results/20261210_shirako_{bm25_scratch,glove_meanpool}_*` 全部保留作历史，未删除、未覆盖。

## 本次口径变更（唯一实质性改动）

| 项 | 旧（PR #2 首版） | 合并口径 | 依据 |
|---|---|---|---|
| 停用词表 | 内置约 150 词，带撇号形式；`[a-z0-9]+` 切分下 `aren't`→`aren`+`t`，这些词条失效 | NLTK 198 词（含无撇号形式），`stopwords_en.txt` sha256 `f6d005956f407dbc6ea32e5ff0c7e8e6f71488d3239b9023efdc7fc139d6375b` | 用户拍板「采用 B 的停用词表」；修掉已知 bug |
| 配置指纹 | `b018766d93bf52f0` | **`165158519ddfcf1b`** | `PreprocessConfig.fingerprint()` 把停用词表一并哈希 |
| 同分规则 | docid 降序 | 不变 | 官方 `score_runs.py` 的 `scoring_policy` 明文 `ties by document id descending; the rank column is not used` |
| 文本归一 | NFKC + 压空白 | 不变 | 比 B 的 `html_unescape` + 去标签更规范 |
| 公共评分器 | 官方 starter `score_runs.py` | 不变（组长交付版） | sha256 `30d8c28e9fd1377011c3b886c1faefc409c8cfc07db8b39d81eb5f8291671e54`，与官方 starter、B 包三方逐字节相同 |

**A/B 预处理仍逐字节同源**：`preprocess.py` sha256
`e76a18f7ade0465ac3906ca58454afec159c8e56212fbea289b8ff02cfb8edd2`（4 处校验：
本地 A/B 与仓库 A/B 的 merged 目录），`make_top100.py` /
`score_file_rank.py` 同样同源。

**停用词表变更会产生第三套数字**：既不等于 PR #2 首版的
`0.168260` / `0.065458`，也不等于组员 B 包的 `0.070195`（B 另用 stable 原序同分、
无 NFKC、消融变量为 IDF 加权池化）。差异是口径差，不是方法优劣，不能混算 Δ。

## 结果产物所在提交

- 分支：`feat/inclass-shirako-bm25`（个人分支，未直接 push main；课内方法组 A+B 同一交付单元，PR #2）
- 基线提交：`941b1b9aa28987b9a55c533b641e30d261134213`（`origin/main`）
- 本次合并口径全部产物（源码 2 目录、6 套结果目录、IDF 消融、哈希清单、PROVENANCE）
  由提交 **5a06f083603937f38c8e2911ecb5db23105f9853** 引入；
  本行的精确哈希回填由后续提交 `dad9dea4facebf9a7e00c3a90e1bbccf1b4d44a6` 完成。

## IOTA 参考自检（规范硬前置，已通过）

组长交付 `run_1a_dev.trec`（3 查询 × 100 篇）+ `score_runs.py` 后，用官方 scorer 与组内
`score_file_rank.py` 双口径实跑，dev nDCG@10 = `0.3308928651449816` 逐位命中，
逐查询 diff = 0，格式问题全 0。证据：各 dev 结果目录的 `IOTA参考自检.json`、
`incoming/IOTA参考自检通过记录.md`（工作区本地，不入库）。

## 版本锁

| 项目 | 值 |
|---|---|
| 数据 | `DataScience-UIBK/RETECO-SemEval2027` v1.1，revision `c21e10ba8aa60eaa201f60fc4604364469c5ec17`，67/67 输入哈希校验通过（含补下的 `README.md` / `split_manifest.json`） |
| 词向量 | GloVe 6B / 100d，134,409,071 bytes，sha256 `22d27d5f0080da2a57f48e6691af7b18aa39e96a54ef6fad02d9456a117239e1` |
| 官方代码 | RETECO starter kit commit `7ee8acfa711639290bed5ff5b5a5aad9480ba539`（不入库） |
| 主实现环境 | CPython 3.13.14，numpy 2.5.4 / scipy 1.18.1 / pytrec_eval-terrier 0.5.11 / psutil 7.2.2；venv `C:/Users/shirako/.workbuddy/binaries/python/envs/default/Scripts/python.exe`；Windows 11 x86-64，纯 CPU 无 GPU |
| 随机性 | 无训练、无随机性，无需随机种子；`OFFICIAL_SPLIT_SEED=20270101` 仅记录官方划分来源 |
| 峰值 RAM | 目标 python 进程 RSS 之和峰值 **3561.1 MB**（系统已用 14696.4 MB），2s 间隔共 565 次采样、覆盖 2923 s；见 `ram_profile.json` 与登记 `execution.peak_ram_vram_and_measurement`。纯 CPU 无 VRAM |

## 重跑入口

- A：`inclass/20261210_shirako_bm25_merged/run_all.sh`
- B：`inclass/20261210_shirako_glove_merged/run_all_glove.sh`
- IDF 组件消融：`inclass/20261210_shirako_glove_merged/run_idf_ablation.sh`
- 交付文档生成：`build_deliverables.py` / `build_deliverables_glove.py`

## 换行与哈希说明

`*_input_sha256.json` / `*_output_sha256.json` 中的 sha256 基于 **LF 换行**的文件字节。
Windows 上 `core.autocrlf=true` 会把工作区文本转成 CRLF，此时字节哈希不同但行内容一致；
校验时以 `git show <commit>:<path>` 的仓库内字节为准。
