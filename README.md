# OpenNLP

小组用于 **记录与保存实验数据、保证可复现** 的 GitHub 仓库，服务于 NLP 课程大项目：参加 **SemEval-2027 Task 1 RETECO（Reasoning-Oriented Retrieval，推理导向检索）**，主攻 **Track 1a 时序检索**。

**12 月 23 日本地主系统** 已完成候选间文本关系监督重排实验，官方 dev 宏平均 nDCG@10 为 0.411301。见[方法与实测报告](rerank/README.md)及[文献依据与证据边界](rerank/REFERENCES.md)。主系统代码、发布模型、轻量证据和四人任务书已纳入本发布分支。完整实验缓存与原始语料仍保存在本地 `results/20261223_system/`，不上传公开仓库。

- 仓库地址：https://github.com/runlin1113/OpenNLP
- 任务指标：nDCG@10（pytrec_eval，13 领域宏平均）；v1.1 官方 BM25 train/dev = 0.1075/0.1147
- 评测计划：2027-01-10 开始；最终截止待定且不晚于 1/31，以官方公告为准。

---

## 一、小组任务（三路并行，5 人 / 1+2+2）

| 分组 | 人数 | 核心交付 | 验收线 | 计划板 ID |
|---|---|---|---|---|
| 基线复现组 | 1 | 评测流水线（pytrec_eval, 13 领域宏平均）+ BM25 基线复现 + 数据统计表 | v1.1 dev nDCG@10 与官方 0.1147 对齐 | `rkv89x` |
| 顶会复现组 | 2 | MRAG 复现 + ReasonIR 跑通 + ≥6 篇笔记 + 复现对比表 | 各出 1 个 dev 可复现数字，对齐基线流水线 | `r5fjUn` |
| 课内方法组 | 2 | 课内方法盘点表 + 从零 BM25 + 词向量检索对照 | 核对公式/分词/查询权重，输出同口径可复现结果 | `rvB4KG` |

详细定义、通用流程、数据链接与文献范围见本仓库 **`方法手册.md`**。

---

## 二、目录结构（避免互相覆盖）

```
OpenNLP/
├── README.md          # 本说明
├── 方法手册.md         # 任务定义 / 流程 / 数据链接 / 文献范围 / 复现规范
├── showcase.html      # 文献调研静态网页（10 篇，卡片墙 + 单篇五问视图）
├── data/metadata/     # 数据统计、校验和哈希（允许版本化）
├── data/raw/          # 本地原始大语料（忽略）
├── baseline/          # 基线复现组：评测流水线 + BM25
├── scripts/           # Windows 本地环境和数据准备
├── results/           # 本地完整 run、候选、日志（忽略）
├── requirements-baseline.txt       # 基线直接依赖
└── requirements-baseline.lock.txt  # 本机完整版本锁；按准备脚本安装
```

`reproduce/`、`inclass/` 与论文源文件目录由后续对应成员建立；本次不预填其实现或成果。基线小体积证据在 `baseline/reports/20261122/`，使用说明见 [baseline/README_usage.md](baseline/README_usage.md)。

> 每个子组**只在自己的目录内工作**，互不触碰他人目录，从根上避免覆盖。

---

## 三、协作与防冲突 / 防覆盖规范（强制）

1. **禁止直接 push 到 `main`**：在个人分支（如 `feat/baseline-张三`）开发，经 PR + 至少 1 人 review 后合并。
2. **提交前先 `git pull --rebase`**：保持与远端同步，避免非快进冲突。
3. **不 `force push`**：任何情况下不得 `--force`，历史不可覆盖。
4. **大文件外链**：原始语料（RETECO 约 116 万文档）**不入库**，改用 HF 下载脚本；图片/模型权重用 Git LFS 或对象存储外链。
5. **文件名加前缀**：实验产物命名带 `日期_作者_方法` 前缀（如 `20261101_lin_bm25_dev.json`），避免同名覆盖。
6. **可复现记录**：每次结果附带配置、环境锁、代码/数据/输出哈希及命令；随机方法记录种子，确定性 BM25 记 `seed=null`。完整大 run 留在本地，版本化小体积报告与复现入口。
7. **冲突处理**：出现冲突由相关子组协商解决，禁止"用自己版本直接覆盖对方"。

---

## 四、官方资源

- 任务主页（CFP / 规则）：https://datascienceuibk.github.io/RETECO/
- 官方数据集（HF）：https://huggingface.co/datasets/DataScience-UIBK/RETECO-SemEval2027
- 官方代码：https://github.com/DataScienceUIBK/RETECO
- 官方邮件组：https://groups.google.com/g/semeval-2027-reteco

---

## 五、文献调研静态网页

`showcase.html` 为本项目 10 篇关键文献的调研展示（卡片墙 + 单篇五问阅读视图，单文件零依赖）。
- 本地：双击打开即可。
- 在线：在仓库 **Settings → Pages** 选择 `main` 分支根目录，开启 GitHub Pages 后获得公开 URL。

---

## 六、如何复现（速览）

```powershell
# 从仓库根目录运行，使用已准备好的 D 盘环境
.\.venv312\Scripts\python.exe -m baseline.data_check --data data/raw/reteco_v1.1 --out data/metadata/reteco_v11
.\.venv312\Scripts\python.exe -m baseline.run_bm25 --data data/raw/reteco_v1.1 --out results/my_iota_replay --splits train dev --domains iota --mode track1a
.\.venv312\Scripts\python.exe -m baseline.score --data data/raw/reteco_v1.1 --runs results/my_iota_replay/track1_tempo --split dev --domains iota --out results/my_iota_replay/team_score
```

**本地工程记录**：见 [基线复现说明](baseline/REPRODUCTION.md)。官方参考数字与实际运行结果分别记录；所有命令从仓库根目录、激活本地虚拟环境后执行。主系统发布文件见 [`rerank/`](rerank/)，四人分工见 [`docs/MAIN_SYSTEM_TEAM_PLAN.md`](docs/MAIN_SYSTEM_TEAM_PLAN.md)。

公共 `baseline.score` 使用仓库内 SHA-256 固定的 RETECO 官方 scorer；官方 score 排序结果用于主比较，文件 rank 口径只作交叉核对。

**实际结果入口**：[实测结果与资源](baseline/reports/20261122/RESULTS.md)、[论文交接材料](baseline/PAPER_HANDOFF.md)。完整正式实验保存在 `results/20261122_bm25_v11_final/`。


**成员接入**：[公共交接入口](handoff/README.md)、[课内组任务单](handoff/INCLASS.md)、[前沿组任务单](handoff/FRONTIER.md)。本地压缩包、候选、统一评分示例与交回模板均从此进入。

**实验索引与复现口径**：[实验索引](handoff/EXPERIMENT_INDEX.md) 汇总主表数字、run/config/代码与数据身份、评分核验和未完成边界；机器可读登记表为 [`handoff/experiment_index.json`](handoff/experiment_index.json)。官方 BM25 v1.1 train/dev 为 **0.107538/0.114688**；文件 rank 的 dev 交叉核对值 **0.114674**，仅供核对。索引会标注 `results/`、`.local/` 及相邻目录中的本地证据，避免将其误认为已进入 GitHub 克隆包。

**论文 PDF**：[RETECO 官方 BM25 复现报告](paper/RETECO_BM25_Reproduction_20261124.pdf)，采用中文 ACL 双栏 preprint；[源码与重建说明](paper/README.md)。当前报告覆盖已完成基线，其他方法及最终研究结论由后续真实实验补齐。
