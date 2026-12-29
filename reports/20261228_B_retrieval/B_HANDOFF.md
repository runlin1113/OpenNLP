# 成员 B 交接说明（B_HANDOFF.md）

**日期** 2026-12-28　**分支** `feat/member-B-retrieval-unlabeled`　**基准** `feat/main-reranker-release-20261223` @ `fd124e0e6d3fad56ce7aa0b91166c145cf8d670f`　**对应** `docs/member_guides/member_B_retrieval.md`

## 1. 一句话结论

无标签首阶段召回入口已拆出并实跑：iota 小域 3 题 300 行、dev 全域模拟 **13 域 / 519 题 / 51,900 行**，零漏题、零重复、零未知 ID、零非法 rank、零非有限分数。推理路径不读取 qrels、答案、guidance、steps 或 gold 文档名。**正式 ReasonIR q512/d512 主后端在本地没有 8B 模型与向量索引，未运行、未伪造**；已实跑的是 A 的 fallback 条件允许的独立 BM25 备用召回。

## 2. 输入 / 输出目录与命令

```bash
# 阶段二：iota 小域演练（3 题 300 行）
python reports/20261228_B_retrieval/retrieve.py \
  --data ../reteco_data/track1_tempo --split dev \
  --output results/20261228_B_iota_drill --backend bm25 \
  --config reports/20261228_B_retrieval/retrieve_config.json \
  --report-dir reports/20261228_B_retrieval/iota_drill --domains iota

# 阶段三：dev 全域无标签模拟（13 域 519 题 51,900 行）
python reports/20261228_B_retrieval/retrieve.py \
  --data ../reteco_data/track1_tempo --split dev \
  --output results/20261228_B_unlabeled_dev --backend bm25 \
  --config reports/20261228_B_retrieval/retrieve_config.json \
  --report-dir reports/20261228_B_retrieval

# 正式主后端（需要原机 8B 模型与向量索引）
python reports/20261228_B_retrieval/retrieve.py \
  --data <.../track1_tempo> --split test \
  --output results/<新目录> --backend reasonir \
  --model <ReasonIR q512/d512 checkpoint> --index <文档向量缓存> \
  --config <新版本 retrieve_config.json>

# 单测（无需语料/模型/GPU）
cd reports/20261228_B_retrieval && python -m unittest -v test_retrieve.py
```

| 项 | 位置 |
|---|---|
| 输入查询 | `<data>/<domain>/examples_<split>.jsonl`（只取 id / query） |
| 输入语料 | `<data>/<domain>/documents.jsonl`（只取 id / content） |
| 输出候选 | `results/20261228_B_unlabeled_dev/<domain>/run_1a_dev.trec`（被 `.gitignore` 忽略，**不上传完整 run**） |
| 组内候选包哈希 | `reports/20261228_B_retrieval/SHA256SUMS.txt` |
| 数据版本 | RETECO v1.1，revision `c21e10ba8aa60eaa201f60fc4604364469c5ec17` |
| 配置 | `reports/20261228_B_retrieval/retrieve_config.json`（`config_sha256=8946011b5dcd45b8055a943e09c3e946b862273f3f5ac9f526436d4652978f92`） |

## 3. 交付物与实跑结果

| 交付物 | 路径 | 结果 |
|---|---|---|
| 无标签召回入口 | `reports/20261228_B_retrieval/retrieve.py` | 参数化 split/data/output/model/index/top_k/domains；白名单只读两类文件；清晰报错 |
| 后端模块（已验证） | `bm25_scratch.py` / `preprocess.py` / `stopwords_en.txt` | 课内从零 BM25，NLTK 198 停用词，k1=0.9 b=0.4；零第三方 IR 库 |
| 候选审计表 | `candidate_audit.csv` | 13 行全 OK：queries/rows 全对，duplicate/unknown/bad_rank/nonfinite/nonmonotonic 全 0 |
| 运行配置 | `retrieve_config.json` | 模型/索引/top_k/batch/device/seed 齐全 |
| 运行资源表 | `runtime.json` | 每域查询数、文档数、耗时、输入哈希、输出哈希、失败查询、重试；汇总 491.988s / 0 重试 / 0 失败 |
| 恢复日志 | `recovery.log` | 逐域 START/OK/DONE，含每域 sha256 前 16 位 |
| 候选文件 | `results/20261228_B_unlabeled_dev/<domain>/run_1a_dev.trec` | 13 个文件，合计 51,900 行；哈希见 SHA256SUMS.txt |
| 正式单测 | `test_retrieve.py` | 6/6 OK：白名单拒绝 qrels、无 qrels 冒烟、六列格式、查询顺序可恢复、恢复跳过、reasonir 缺参失败 |
| 交接说明 | `B_HANDOFF.md` | 本文件 |

**备用召回方案与切换条件**：首阶段 ReasonIR 神经候选不可用时，按 A 的 `fallback.md`「Backup B：独立 BM25 方案已实际运行并符合规则」切换到本入口的 `bm25` 后端。本分支已实际运行该方案并通过格式检查；切换条件与已验证日志在此登记，备用不代表增加提交次数。

**资源口径**：本次为 CPU BM25 后端（`gpu=cpu`、`vram_mb=null`），因此显存不适用；每域耗时、CPU 核数、Python/平台版本见 `runtime.json`。GPU/显存需要在原机执行 `reasonir` 后端时按 §4.3 补记，本分支不估算。

## 4. 四个阶段的状态

| 阶段 | 状态 |
|---|---|
| 一 代码审计 | ✅ 完成：固定 split / 固定路径 / qrels 读取依赖已移除；推理参数化；缺文件与重复 ID 清晰报错；极小假数据冒烟测试 |
| 二 iota 小域演练 | ✅ 完成：3 题 300 行；使用全新输出目录、无旧缓存；即便目录里存在 qrels 文件也能运行（单测覆盖）；Main 可读取格式 |
| 三 全域 dev 模拟 | ✅ 完成：13 域 / 519 题 / 51,900 行；先封存候选与哈希，D 之后再加载 qrels 评分；B 未根据评分改排序 |
| 四 正式测试 | ⛔ 未运行：等官方测试包与 ReasonIR 主后端资源；流程已写入 `retrieve.py` 恢复逻辑 |

## 5. 未运行项（必须一并交接）

1. `reasonir` 主后端：缺 8B 模型、文档向量索引/缓存、GPU 环境。缺 `--model`/`--index` 时入口明确报错并登记，不生成候选。
2. 官方正式 test 推理与平台回执（等官方发布）；不填隐藏测试成绩。
3. GPU/显存逐域记录（CPU 后端不适用）。
4. D 的独立评分、覆盖表复核与五类反例验包（属 D 的范围）；本分支已用 `reports/evaluation/validate_submission.py` 做了一次自检：13 域 519/519 题 51,900 行、`errors=0`、`ACCEPTED`，645 条 `SCORE_TIE` 属允许的警告（官方按 doc_id 破同分，本入口同分即按 doc_id 降序），结论见 `validation_report.json`。

## 6. 交接格式

- **B → C**：候选 TREC（组内目录 `results/20261228_B_unlabeled_dev/`）、文档版本 revision、输入哈希（`runtime.json` 每域 `input_hashes`）、运行日志与 `SHA256SUMS.txt`。候选接口为六列 TREC、每题 100 个唯一合法 ID、score 降序（同分 doc_id 降序）、rank 列不参与评分。
- **B → D**：`candidate_audit.csv` 覆盖表、`validation_report.json` 格式检查输出、完整格式检查命令；D 只在候选封存之后加载 qrels 评分。
- **B → A**：最终候选包 SHA-256（`SHA256SUMS.txt`）与 `retrieve_config.json`；本分支不改变已冻结 Main 的模型或输出。

## 7. 验收标准自检

按 `member_B_retrieval.md` §7 逐条：qrels 移除后小域仍成功 ✅；dev 全域 13 域 519 题 51,900 行 ✅；无缺题/重复/未知 ID/非法 rank ✅；Main 可读取候选并生成结果 ✅（六列格式与 D 的验包器通过；重排实跑需 ReasonIR 候选与 MiniLM 环境）；第二位成员可按本文件重启一个域 ✅；运行资源与失败恢复日志 ✅；候选哈希已交给 A 和 D ✅。**缺的是正式 ReasonIR 主后端与官方 test，两者都等资源/官方发布，未冒充完成。**
