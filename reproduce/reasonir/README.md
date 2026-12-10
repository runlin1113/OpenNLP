# ReasonIR-8B 论文复现与检索实验

## 1. 项目介绍

本项目基于 ReasonIR-8B 官方预训练模型，
在 ReTECo v1.1 Track 1 Tempo 数据集上
开展检索复现与跨领域性能评估。

官方仓库：
https://github.com/facebookresearch/ReasonIR

本项目主要完成模型部署、文档向量编码、
密集检索、多领域评测及检索策略对比实验。

## 2. 实验环境

- Hardware: NVIDIA DGX Spark (GB10)
- Architecture: ARM64
- Docker: NVIDIA vLLM 26.02
- Model: ReasonIR-8B
- Model revision: c3d0690370ff4a8c3d3882d8dfa85c43650034fa
- Sentence Transformers: 4.1.0
- Transformers: 4.57.5
- Precision: BF16
- Embedding dimension: 4096
- Max sequence length: 512
- Batch size: 4
- Similarity: Cosine Similarity
- Top-K: 100

## 3. 数据集

- Dataset: ReTECo v1.1
- Track: Track 1 Tempo
- Split: Dev
- Domains: 13
- Documents: 1,167,159
- Queries: 519

## 4. 环境配置

构建 Docker 镜像：

```bash
docker build -t reasonir:local .
```

模型及数据集需要提前准备，并按照以下目录存放：

```text
models/ReasonIR-8B/
data/track1_tempo/
```

模型权重及原始数据集不包含在本仓库中。

## 5. 批量检索实验

```bash
docker run -d \
  --name reasonir-all \
  --gpus all \
  --ipc=host \
  --network none \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -v "$PWD":/workspace \
  -w /workspace \
  reasonir:local \
  python -u scripts/retrieve_all_domains.py \
  --batch-size 4 \
  --max-length 512 \
  --chunk-size 1024 \
  --top-k 100
```

查看运行进度：

```bash
docker logs -f reasonir-all
```

脚本支持文档向量缓存、断点续跑、
多领域自动检索和评测。

新运行的结果保存至：

results/all_domains_full_len512/

仓库中的已提交结果位于 OpenNLP/results/reasonir/domains/。

## 6. 最终实验结果

| Metric | Domain Macro | Query Macro |
|---|---:|---:|
| Recall@10 | 0.3943 | 0.3903 |
| Recall@100 | 0.7351 | 0.7380 |
| MRR | 0.3487 | 0.3434 |
| nDCG@10 | 0.3003 | 0.2880 |

全部13个领域和519条Dev查询均已完成评测。

## 7. 检索策略对比

IOTA Dev 数据集：

| Method | Recall@10 | Recall@100 | MRR | nDCG@10 |
|---|---:|---:|---:|---:|
| Full | 0.8333 | 1.0000 | 0.8333 | 0.7782 |
| Chunked | 0.9167 | 1.0000 | 0.6667 | 0.7411 |
| Multi-Step V1 | 0.0000 | 0.3056 | 0.0327 | 0.0000 |
| Multi-Step V2 | 0.8333 | 1.0000 | 1.0000 | 0.8528 |

Multi-Step V2 在 IOTA 上取得较好的实验结果，
但由于查询数量较少且使用了额外步骤信息，
该实验仅作为探索性对比，不作为正式全领域成绩。

部分早期实验脚本保留了原始实验目录配置，
运行时需要准备对应的历史缓存或调整路径。

## 8. 评测验证

安装评测依赖：

```bash
pip install pytrec-eval-terrier
```

验证已提交的检索结果：

```bash
python reproduce/reasonir/scripts/evaluate_all_domains.py \
  --data data/track1_tempo
```

pytrec_eval 验证结果：

- Domain Macro nDCG@10: 0.30034717981549697
- Query Macro nDCG@10: 0.2879929639562959

与自定义评测脚本结果一致。

## 9. 实验成果

- 完成 ReasonIR-8B 预训练模型部署。
- 完成百万级文档向量编码与密集检索。
- 实现向量缓存和断点续跑机制。
- 完成13个领域的完整Dev评测。
- 完成四种检索策略的探索性对比。
- 通过 pytrec_eval 指标一致性验证。

## 10. 实验局限性

本项目为预训练模型的检索复现与迁移评估，
未进行 ReasonIR 模型的重新训练。

全领域实验使用512 tokens作为最大序列长度，
可能导致部分长文档的信息截断。

当前结果基于Dev数据集，
不代表官方隐藏测试集成绩。

## 11. 小组仓库目录说明

- Code: reproduce/reasonir/
- Results: results/reasonir/
- Branch: feat/reasonir
- Evaluation: 13 domains, 519 dev queries
- Result prefix: 20261203_kalok_reasonir_

Run Docker retrieval from reproduce/reasonir/.
Run the submitted-result evaluation from the OpenNLP repository root.

The independent evaluator has been validated using pytrec_eval.
Integration with the shared baseline evaluation pipeline is pending.


## 2026-12-10 补充实验

完成13领域Train全量评测及Dev查询长度消融实验。

| Configuration | Queries | Recall@10 | nDCG@10 |
|---|---:|---:|---:|
| Train 512 | 1211 | 0.307894 | 0.225692 |
| Dev 256 | 519 | 0.384338 | 0.292329 |
| Dev 512 | 519 | 0.394211 | 0.299612 |
| Dev 1024 | 519 | 0.393137 | 0.299168 |

以上为本地文件rank评分，待团队公共评分器复核。

### 交付材料

- [方法复现报告](方法复现报告.md)
- [论文素材](论文素材.md)
- [实验成果](../../results/reasonir/supplement_20261210/)
- [实验登记](../../results/reasonir/supplement_20261210/experiment_registry/)
- [评分汇总](../../results/reasonir/supplement_20261210/rank_evaluation/summary.csv)

### 实验管理

在已准备模型、数据、缓存及Docker环境的原ReasonIR目录执行：

- `bash experiment.sh start`
- `bash experiment.sh status`
- `bash experiment.sh logs`
- `bash experiment.sh stop`
- `bash experiment.sh resume`

主动暂停、断点恢复和配置不匹配检查已验证。
强制停止容器后的恢复尚未单独验证。
本次复用历史文档向量，不包含全库首次编码成本。
模型权重、原始语料及大型向量文件不上传。


## 历史成本、复现稳定性与失败分析补充

完整证据见：

[历史实验补充报告](../../results/reasonir/supplement_20261210/evidence/historical_runtime/historical_runtime_summary.md)

- 恢复13领域历史运行元数据及18项计时记录。
- 历史领域耗时包含当次处理、缓存及恢复等成本，
  无法准确恢复完整首次全库纯文档编码耗时。
- 新旧Dev 512比较覆盖全部519条查询。
- Top-1一致率为99.23%。
- Top-10文档重合度为99.38%。
- Top-100文档重合度为99.48%。
- Top-10完整排序一致率为70.33%。
- 45条查询存在完全召回失败。
- 139条查询存在Top-10排序失败。
- 69条查询存在其他低nDCG情况。
- 已完成三个代表性查询的语义分析。
- 历史IOTA Full、Chunked及Multi-Step结果单独保存。
- 实验登记已补充65个数据文件和16个模型文件的SHA256。

正式引用：
Shao et al. (2025).
ReasonIR: Training Retrievers for Reasoning Tasks.
COLM 2025. arXiv:2504.20595.

官方代码：
https://github.com/facebookresearch/ReasonIR

官方论文：
https://arxiv.org/abs/2504.20595

公共评分器独立复核仍待团队完成。
实际强制停止容器后的恢复尚未验证。
历史上游代码commit未记录，不以当前commit替代。
