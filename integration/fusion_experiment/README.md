# 稀疏 × ReasonIR 融合实验证据（Track 1a dev）

本目录记录 PR #1（ReasonIR-8B）与官方 BM25 的 run 级后期融合复核，供 reviewer 核验。

## 文件

| 文件 | 内容 |
|---|---|
| `02_fusion_bm25_reasonir.md` | 完整实验报告（前提校验、方法、主结果、逐域表、边界、复跑命令） |
| `fuse_sparse_reasonir.py` | 融合脚本（RRF + min-max 加权；种子 20261217；确定性） |
| `fusion_manifest.json` | 每域两侧 qid 对齐与异常统计（13 域全部 100% 对齐、0 异常） |
| `reasonir_official_rescore.json` | PR #1 ReasonIR run 经统一官方 scorer 重评（macro 0.30034717981549697，与自报 Δ=0） |
| `scores/*.json` | 9 种方法的官方 scorer 完整输出（含逐域 nDCG@10 与 run 完整性计数） |

## 核心数字（macro nDCG@10，官方 scorer）

| 方法 | macro |
|---|---:|
| 纯 BM25（α=1） | 0.114688 |
| RRF(k=60) | 0.284781 |
| RRF@100 | 0.270496 |
| 纯 ReasonIR（α=0） | 0.300347 |
| 加权 α=0.2 | 0.312854 |
| **加权 α=0.4** | **0.313147** |
| 加权 α=0.5 | 0.289236 |

## 复核边界

- RRF 劣于纯 ReasonIR；加权 α=0.4 的 macro 增益 +0.0128 但逐域 8 胜 5 负，符号检验 p≈0.29 **不显著**。
- 最优 α 在 dev 事后选出（post-hoc），PR #1 未发布 train TREC run，无法在 train 独立验证。
- 因此**不写"融合显著优于 ReasonIR"**，不作因果结论。详见报告第 3、7 节。

## 复跑

融合 run 文件体积较大（104+13 个 TREC、约 130MB），未纳入本仓库；按报告第 6 节命令从两侧原始 run 重新生成，
用 `integration/official/score_runs.py` 评分后应与 `scores/` 逐位一致。
