# 整合树测试与校验报告（2026-12-29）

**对象**　`integration/release-20261229`（`fix/release-phase1-followup` + B 分支 + C 分支）
**原始日志**　`evidence/test_results.txt`

## 1 环境

| 项 | 值 |
|---|---|
| 系统 | Windows 10（10.0.19045）AMD64 |
| 解释器 | Python 3.13.14（仓库验证环境记录为 3.12，本次使用本机可用的 3.13；依赖锁定版本不变） |
| 依赖 | lightgbm 4.7.0、numpy 2.3.5、scipy 1.17.1、pytrec-eval-terrier 0.5.11（与 `rerank/requirements.txt` 一致） |
| 神经推理 | torch 2.14.1+cu126、transformers 5.14.1（仅复现用，不参与单测） |

## 2 结果总览

| # | 套件 | 命令 | 结果 |
|---|---|---|---|
| 1 | `rerank` 发布/特征/对照/公平协议 | `python -m unittest -v rerank.test_release rerank.test_system.FeatureTests rerank.test_controls rerank.test_fair_protocol` | **17/17 OK**（0.108 s） |
| 2 | 成员 B 召回入口 | `cd reports/20261228_B_retrieval && python -m unittest -v test_retrieve.py` | **6/6 OK**（1.415 s） |
| 3 | 成员 D 验包器 | `python -m unittest -v reports.evaluation.test_validate_submission` | **18/18 OK**（2.782 s） |
| 4 | 成员 D 独立复算 | `python reports/evaluation/evaluate.py` | **12/12 PASS**（C01–C12） |
| 5 | 本地数据哈希 | `tools/verify_local_data.py <track1_tempo>` | **156/156 通过**，0 失败 0 缺失 |
| 6 | MiniLM 快照哈希 | `tools/verify_minilm.py <minilm>` | **6/6 通过** |
| 7 | 真实产物验包 | `validate_submission.py --runs <repro Main> --data <reteco_data> --split dev --expected-depth 100` | **ACCEPTED**，13 域 519/519 题 51 900 行，errors 0，warnings 0 |

合计单元测试 41 项、独立复算检查 12 项、真实产物验包 1 次，全部通过。

## 3 说明

- 套件 1 中 `test_release` 校验发布模型三个文件的 SHA-256、特征顺序（23 项）、160 棵树与评分器哈希；`test_controls`、`test_fair_protocol` 是 C 分支新增测试；合并后全部通过说明 C 对 `learn.py` 的 `num_leaves` 参数化未改变发布模型输出。
- 套件 2 覆盖「白名单拒绝 qrels / 无 qrels 冒烟 / 六列格式 / 查询顺序恢复 / 断点续跑 / reasonir 缺参报错」，同时证明 B 的 `retrieve.py` 在合并树上可导入、可运行。
- 套件 4 的 `evaluate.py` 会重写 `reports/evaluation/*.csv`（LF 行尾，内容与仓库中的 CRLF 版本一致）。运行后已用 `git checkout -- reports/evaluation/` 恢复，工作树不包含这些行尾噪声改动。
- 套件 1–4 均不需要原始语料、GPU 或模型；套件 5–7 使用本机本地数据与模型快照，路径不写入仓库。
