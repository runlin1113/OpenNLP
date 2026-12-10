# 可复现索引：提交哈希与版本锁（组员 B / GloVe 稠密检索）

本文件补齐 `README.md` §3 与《组员阅读/README.md》「可复现三件套」中的**提交哈希**。
三份实验登记 JSON 的 `provenance.local_commit_and_changes` 指向本文件。

## 结果产物所在提交

- 分支：`feat/inclass-shirako-bm25`（个人分支，**未直接 push main**；课内方法组 A+B 同一交付单元，PR #2）
- **B 的全部结果文件（39 份 run、逐查询评分、格式检查、实验登记 x3、方法报告、
  13 域 A/B 对比结果表、demo 自检、输入/输出哈希清单）由提交
  `1d46805e1ed1afe13877725805d7c1db2d0b226d` 引入。**
- 本文件与登记里的分支名修正由随后的第二个提交加入；**未改动任何 run 或评分文件**，
  用上面的 hash 即可定位全部实验证据。
- 同分支上组员 A 的结果产物由 `64aebcf3671e9fa54b52132d4a2ba1f9d63b2c2c` 引入
  （见 `results/20261210_shirako_bm25_scratch_PROVENANCE.md`）。
- 基线提交：`941b1b9aa28987b9a55c533b641e30d261134213`（`origin/main`）。

## 版本锁

| 项目 | 值 |
|---|---|
| 数据 | `DataScience-UIBK/RETECO-SemEval2027` v1.1，revision `c21e10ba8aa60eaa201f60fc4604364469c5ec17` |
| 词向量 | GloVe 6B / 100d，`glove.6B.100d.txt.gz`，134,409,071 bytes，sha256 `22d27d5f0080da2a57f48e6691af7b18aa39e96a54ef6fad02d9456a117239e1`，由 `download_glove.sh` 校验 |
| 官方代码 | RETECO starter kit，commit `7ee8acfa711639290bed5ff5b5a5aad9480ba539`（不入库） |
| 主实现环境 | CPython 3.13.14；`numpy 2.5.4` + `scipy 1.18.1`；Windows 11 x86-64，32 逻辑 CPU，纯 CPU 无 GPU |
| 交叉校验环境 | `pytrec_eval-terrier 0.5.11`（官方 `score_runs.py`） |
| 依赖锁 | `inclass/20261210_shirako_glove_meanpool/requirements.txt` |
| 随机性 | 无训练、无随机性，无需随机种子；`OFFICIAL_SPLIT_SEED=20270101` 仅记录官方划分来源 |
| 配置指纹 | `b018766d93bf52f0`（与组员 A 主档 `preprocess.py` 逐字节同源） |

## 同源性证明

`preprocess.py` / `make_top100.py` / `score_file_rank.py` / `download_corpus.sh`
在本目录与 `inclass/20261210_shirako_bm25_scratch/` 中的 sha256 相同，
可用 `sha256sum` 直接核对；三份实验登记的 `provenance.source_sha256` 记录了入库源码的哈希。

## 换行与哈希的说明

`20261210_shirako_glove_meanpool_input_sha256.json` 与 `..._output_sha256.json` 中的
sha256 基于 **LF 换行**的文件字节。Windows 上 `core.autocrlf=true` 会把工作区文本转成
CRLF，此时字节哈希不同但行内容一致；基线复现报告 §4.2 对 IOTA 参考 run 也采用
「仅报告行内容一致」的同样处理。校验时请以 `git show <commit>:<path>` 的仓库内字节为准。
