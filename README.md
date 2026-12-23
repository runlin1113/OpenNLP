# OpenNLP

小组用于 **记录与保存实验数据、保证可复现** 的 GitHub 仓库，服务于 NLP 课程大项目：参加 **SemEval-2027 Task 1 RETECO（Reasoning-Oriented Retrieval，推理导向检索）**，主攻 **Track 1a 时序检索**。

**12 月 23 日主系统** 已完成候选间文本关系监督重排实验，官方 dev 宏平均 nDCG@10 为 0.411301。见[方法与实测报告](rerank/README.md)及[文献依据与证据边界](rerank/REFERENCES.md)。主系统代码、发布模型、轻量证据和四人任务书已纳入本发布分支。完整实验缓存与原始语料仍保存在本地 `results/20261223_system/`，不上传公开仓库。

- 仓库地址：https://github.com/runlin1113/OpenNLP
- 任务指标：nDCG@10（pytrec_eval，13 领域宏平均）；v1.1 官方 BM25 train/dev = 0.1075/0.1147
- 评测计划：2027-01-10 开始；最终截止待定且不晚于 1/31，以官方公告为准。

---

## 一、当前四人分工

先读[四人任务书与交接标准](docs/MAIN_SYSTEM_TEAM_PLAN.md)和[主系统运行指南](rerank/QUICKSTART.md)。A 管版本及参赛，B 管召回和推理，C 做公平对照，D 独立评分与执笔。

每位成员的独立任务文档见[四人详细文档索引](docs/member_guides/README.md)。

### 历史复现分组（已结束）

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

## 六、主系统复现

从[克隆与运行指南](rerank/QUICKSTART.md)开始。无原始数据时可做特征、模型与指标表自检。正式重排另需赛题语料、ReasonIR 候选及 MiniLM。完整历史实验目录单独保管。

[模型索引](rerank/release/index.json) · [消融与配对统计](rerank/evidence/20261223/) · [选型协议](rerank/protocol.md) · [历史路线图](docs/roadmap_20261223/README.md)
