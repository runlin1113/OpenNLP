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
