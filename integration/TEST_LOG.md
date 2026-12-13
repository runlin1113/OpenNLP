# 测试与环境复现记录

日期 2026-12-14。所有命令从**干净检出**执行（3 个 worktree 均为 `git status --porcelain` 空）。

## 环境

| 项 | 值 |
|---|---|
| OS | Windows（win32） |
| Python | 3.13.14（`C:/Users/Administrator/.workbuddy/binaries/python/envs/default/Scripts/python.exe`） |
| numpy | 2.5.3 |
| scipy | 1.18.1 |
| gensim | 4.4.0 |
| ranx | 0.3.21 |
| pytrec_eval | `pytrec-eval-terrier 0.5.11` 提供的 `pytrec_eval` 模块 |
| Java | javac/java 可用（本集成分支未使用 Lucene 桥） |
| 数据 | RETECO-SemEval2027 v1.1，revision `c21e10ba8aa60eaa201f60fc4604364469c5ec17`，本地绝对路径见 `PROVENANCE.md` |

依赖安装注意：`pytrec_eval 0.5` 在本机 Python 3.13/3.11 均因缺 Windows SDK 头文件（`stdio.h`）编译失败；
改用有预编译 wheel 的 `pytrec-eval-terrier`。PR #3 原记录使用 `pytrec_eval 0.5`（Python 3.11.1）。
本次重评分全部使用官方纯 Python scorer，并额外调用 `pytrec_eval.RelevanceEvaluator`；
19 组结果与报告逐位一致，说明该替代在此口径下不影响数字。reviewer 若用原版 `pytrec_eval`，应得到同样数值。

## 单测

| 范围 | 命令 | 退出码 | 测试数 |
|---|---|---:|---:|
| PR #2 源 worktree，`inclass/20261210_shirako_bm25_merged` | `python -m unittest -q test_pipeline.py` | 0 | 4 |
| PR #2 源 worktree，`inclass/20261210_shirako_glove_merged` | 同上 | 0 | 4 |
| PR #3 源 worktree，`inclass/glove_dense` | 同上 | 0 | 4 |
| 集成分支，`inclass/20261210_shirako_bm25_merged` | `python -m unittest -v test_pipeline.py` | 0 | 4 |
| 集成分支，`inclass/20261210_shirako_glove_merged` | 同上 | 0 | 4 |
| 集成分支，`inclass/glove_dense` | 同上 | 0 | 4 |

合计 **12/12 通过**（源 worktree 与集成分支各跑一遍，共 24 次执行，全部 OK）。
仓库内仅这 3 个 `test_pipeline.py`，无其他单测文件。

## run 校验

```bash
python integration/verification/validate_runs.py \
  --data <RETECO v1.1 release root> \
  --out integration/verification/artifacts/run_validation.json
```

结果：`223` 个 TREC 文件 / `16` 个 run 集 / `1,298,500` 行；
`malformed_lines=0, unknown_topics=0, duplicate_documents=0, unknown_documents=0,
rank_not_contiguous=0, strict_rank_order_disagreement=0, qids_missing_from_run=0`，`valid=true`。
每份文件的 qid 与 qrels 主题集合一致，域与 split 从路径解析。

`rank_order_disagreement=5872`（信息项，非失败）：PR #2 将分数写为 6 位小数，
显示同分的文档在文件里按原分数排序，与官方「同分按 docid 降序」不一致。
官方 scorer 只要求分数非递增，重评分显示这些并列在 top-10 内没有改变任何 nDCG（差值 0）。

## 官方 scorer 重评分

```bash
python integration/verification/rescore_all.py \
  --data <RETECO v1.1 release root> \
  --out integration/verification/artifacts/rescoring.json

# 单集 CLI 示例（与公共副本是同一文件）
python integration/official/score_runs.py \
  --data <RETECO v1.1 release root> \
  --runs results/20261210_shirako_bm25_merged_dev_top100 \
  --subtrack 1a --split dev
```

CLI 示例输出 `macro_ndcg_cut_10 = 0.16897120073512345`，与报告一致；
全量 19 组重评分的 `max |macro delta| = 0`，逐领域差值也全为 0。

## 干净检出复跑步骤

```bash
git clone https://github.com/runlin1113/OpenNLP.git
cd OpenNLP
git fetch origin refs/pull/2/head:refs/heads/pr2-head refs/pull/3/head:refs/heads/pr3-head
git checkout integration/pr2-pr3
python -m pip install numpy scipy pytrec-eval-terrier
# 从 HuggingFace 下载 v1.1 到 <data>；确认 revision 与 65 个输入文件 sha256
python integration/verification/validate_runs.py --data <data> --out /tmp/val.json
python integration/verification/rescore_all.py --data <data> --out /tmp/rescore.json
(cd inclass/20261210_shirako_bm25_merged && python -m unittest -v test_pipeline.py)
(cd inclass/20261210_shirako_glove_merged && python -m unittest -v test_pipeline.py)
(cd inclass/glove_dense && python -m unittest -v test_pipeline.py)
```
