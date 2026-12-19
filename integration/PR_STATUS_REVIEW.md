# PR 正式状态与复核结论同步

核查时间：2026-12-17（GitHub REST API `GET /repos/runlin1113/OpenNLP/pulls?state=all`）。

## 1. 三条 PR 的正式状态（API 实测，非记忆）

| PR | 状态 | head | 源 / 分支 | merged | 备注 |
|---|---|---|---|---|---|
| #1 ReasonIR-8B | **open** | `5fb71028…`（分支 `feat/reasonir`） | runlin1113/OpenNLP | 否 | 标题 `ReasonIR-8B reproduction and evaluation results`；3 个 commit |
| #2 课内 A+B（BM25+GloVe） | **open** | `cc46687b…`（分支 `feat/inclass-shirako-bm25`） | runlin1113/OpenNLP | 否 | 10 个 commit，已纳入集成分支 |
| #3 GloVe dense（jiangqianhua） | **closed 未合并** | `044751b3…`（分支 `feat/inclass-memberb-glove100`） | fork `jiangqianhua/OpenNLP` | 否 | 2026-12-10 关闭，标题带 `[HOLD 暂缓…]` |

**集成 PR 尚未建立**：GitHub 应用对 `runlin1113/OpenNLP` 无 PR 写权限（API 403）；分支 `integration/pr2-pr3`（`4a1b396c`）已推送，需仓库管理员手动创建 PR。

## 2. 复核结论

### PR #2（open）
- 集成复核：10 commit 恒等并入集成分支，487 文件逐字节一致，0 同路径冲突，0 丢失。
- 数值复核：官方 scorer 重评分 macro 与逐领域差值全为 0（见 `artifacts/rescoring.json`）。
- 单测：4/4 通过。**结论：代码与数值可复核，待组长决定是否并入 main。**

### PR #3（closed 未合并）
- head 与 fork 分支均可达，145 新增文件已完整纳入集成分支，无凭证/权重/缓存。
- 数值复核：IDF 消融等差值全为 0。**结论：实现有效但属独立第二实现，不并入主线；是否采纳集成待裁决。**

### PR #1（open，本次新增复核）
- 复核范围：`results/reasonir/domains/` 13 域 1a dev TREC run + `reproduce/reasonir/` 实现与文档。
- **官方 scorer 重评**：ReasonIR 自报 macro `0.30034717981549697`，统一官方 scorer 重评
  `0.30034717981549697`，**逐位一致（Δ=0.0）**。13 域 qid 100% 覆盖、未知文档 0。
- 数据 revision `c21e10ba…` 与 PR #2 / #3 一致，文档 ID 空间一致 → 可与稀疏方法做 run 级融合。
- 局限：PR #1 未在仓库内提供官方 scorer 哈希记录；未发布 train 的 TREC run（只有 metrics + ranking 哈希），
  因此无法在 train 上独立调融合权重。
- **结论：ReasonIR run 数值可复核、可用于融合；但 train run 缺失限制了权重选择的严格性。**

## 3. 由本次复核衍生的融合实验

见 `reteco/reports/02_fusion_bm25_reasonir.md`（在 reteco 工程内）：

- 稀疏（官方 BM25）+ ReasonIR run 级后期融合，Track 1a dev，13 域。
- **RRF（k=60）失效**：macro 0.2848 < 纯 ReasonIR 0.3003；RRF@100 更低 0.2705。
- **加权 min-max 融合**：最优 α=0.4 macro 0.3131（+0.0128），但逐域 8 胜 5 负、
  符号检验 p≈0.29 **不显著**；law −0.0768、quant −0.0679 受损。
- **表述边界**：不得写"融合显著优于 ReasonIR"；α 为 dev 事后选出，需 train 确认。
