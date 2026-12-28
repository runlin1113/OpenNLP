# Main 系统发布记录

## 2026-12-24｜阶段一版本核验

- 工作分支：feat/release-management
- 发布基准：75a3b39b4912be525b4bb0ff02a1133e78239518
- 运行平台：NVIDIA DGX Spark / Linux aarch64
- Python：3.12.3
- LightGBM：4.7.0
- NumPy：2.3.5
- SciPy：1.17.1

### 验证结果

- 三个发布模型哈希核验通过。
- 23 项模型特征及特征顺序核验通过。
- 160 轮模型配置核验通过。
- 固定评分器 SHA-256 核验通过。
- 发布测试及特征测试共 5 项全部通过。
- 已发布 Main dev nDCG@10 为 0.4113007062372993。
- 已完成公开仓库敏感文件名初步筛查。
- 未修改核心算法、模型及候选排序。

### 交付物

- release_manifest.json
- rules.md
- release_log.md

### 待完成

- 原始数据与本地 MiniLM 快照校验。
- 全流程独立复现。
- 主备系统演练与冻结。
- 正式竞赛规则更新及提交验收。
- 成员 D 独立复核。

当前状态：Development / Pending Review

## 2026-12-28｜原始数据校验与主备方案准备

### 原始数据完整性核验

- 数据集：RETECO v1.1 Track 1
- 数据目录：track1_tempo
- 校验算法：SHA-256
- 核验依据：data/metadata/reteco_v11/data_validation.json
- 覆盖领域：13
- 核验文件：156
- 通过文件：156
- 异常文件：0

本次对本地 Track 1 原始数据逐文件计算 SHA-256，
与仓库已有校验记录进行比对，全部一致。

### 发布管理更新

- 更新 release_manifest.json 数据核验状态。
- 补充 fallback.md 主备系统切换方案。
- 成员 D 已完成第一阶段独立复核，证据见 PR #6。
- MiniLM 远端固定 revision 已确认，本地文件完整性待核验。
- 未修改核心算法、模型参数及已有实验结果。

### 后续待完成事项

- 确认队名及正式注册成员信息。
- MiniLM 本地模型快照完整性校验。
- 无标签全链路演练。
- 主系统及至少一个备用系统实际演练。
- 独立验包、版本冻结及正式提交归档。

当前状态：Development / Pending Integration

## 2026-12-28｜MiniLM 模型快照完整性核验

- 模型：cross-encoder/ms-marco-MiniLM-L6-v2
- Revision：233902d25c440f23af6f7d6e94d2946bac0bee0a
- 核验文件：6
- 通过文件：6
- 异常文件：0

已完成模型权重、配置文件及分词器相关文件的完整性核验。
本地文件与指定版本的官方文件元数据一致，各文件 SHA-256
已记录至 release_manifest.json。

原始数据集及 MiniLM 模型快照均已完成本地核验。
后续仍需完成全链路复现、主备系统演练及正式提交验收。
