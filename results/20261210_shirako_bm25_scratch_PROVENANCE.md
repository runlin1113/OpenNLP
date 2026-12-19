# 可复现索引：提交哈希与版本锁

本文件补齐 `README.md` §3.6 与《组员阅读/README.md》「可复现三件套」中的**提交哈希**。
实验登记 JSON 的 `provenance.local_commit_and_changes` 指向本文件。

## 结果产物所在提交

- 分支：`feat/inclass-shirako-bm25`（个人分支，未直接 push main）
- **全部结果文件（39 份 run、逐查询评分、格式检查、实验登记 x3、方法报告、结果表、
  输入/输出哈希清单）由提交 `64aebcf3671e9fa54b52132d4a2ba1f9d63b2c2c` 引入。**
- 本文件与 `.gitignore` 由随后的第二个提交加入，只清理误入库的 `__pycache__` 并补元数据，
  **未改动任何结果文件**；用上面的 hash 即可定位全部实验证据。
- 基线提交：`941b1b9aa28987b9a55c533b641e30d261134213`（`origin/main`）。

## 版本锁

| 项目 | 值 |
|---|---|
| 数据 | `DataScience-UIBK/RETECO-SemEval2027` v1.1，revision `c21e10ba8aa60eaa201f60fc4604364469c5ec17` |
| 官方代码 | RETECO starter kit，commit `7ee8acfa711639290bed5ff5b5a5aad9480ba539`（不入库） |
| 主实现环境 | CPython 3.13.14，仅标准库；Windows 11 x86-64，32 逻辑 CPU，纯 CPU 无 GPU |
| 交叉校验环境 | `pytrec_eval-terrier 0.5.11`、`numpy 2.5.4`（独立 venv） |
| 依赖锁 | `inclass/20261210_shirako_bm25_scratch/requirements.txt` |
| 随机性 | BM25 确定性，无随机种子；`OFFICIAL_SPLIT_SEED=20270101` 仅记录官方划分来源 |

## 换行与哈希的说明

`20261210_shirako_bm25_scratch_input_sha256.json` 与 `..._output_sha256.json` 中的
sha256 基于 **LF 换行**的文件字节。Windows 上 `core.autocrlf=true` 会把工作区文本转成
CRLF，此时字节哈希不同但行内容一致；基线复现报告 §4.2 对 IOTA 参考 run 也采用
「仅报告行内容一致」的同样处理。校验时请以 `git show <commit>:<path>` 的仓库内字节为准。
