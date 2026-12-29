# 从新克隆运行 Main

本分支交付固定候选池上的监督重排、训练代码、三个已训练模型、评分器和研究证据。输入是每域每题 100 个 ReasonIR 候选，输出是保持该集合的 TREC 排名。新题的 8B 首阶段召回由[任务 B](../docs/MAIN_SYSTEM_TEAM_PLAN.md)接入。下列 PowerShell 命令在项目根目录执行。

## 1　无需赛题语料即可检查发布文件

发布测试推荐使用 Python 3.12。已在 Linux ARM64 Python 3.12.3 及 Windows x86_64 Python 3.12.7 环境独立验证通过。原指南使用 Python 3.11，神经推理环境仍按下文配置。

```powershell
git clone --single-branch --branch feat/main-reranker-release-20261223 https://github.com/runlin1113/OpenNLP.git OpenNLP-main
Set-Location OpenNLP-main
py -3.12 -m venv .venv-rank
$rank = '.\.venv-rank\Scripts\python.exe'
& $rank -m pip install -r rerank/requirements.txt
& $rank -m unittest -v rerank.test_release rerank.test_system.FeatureTests
```

五项检查涵盖模型哈希和特征顺序、合成数据推理、评分器文件校验、逐题宏均值复算及特征边界。它们不下载数据，也不重新生成正式 dev 成绩。`AcceptanceTests` 另需原实验目录与独立重放目录。

## 2　获取 dev 重排输入

以下示例分开使用特征及评分环境、神经打分环境和第 1 步的树模型环境。先按组内授权获取数据及模型。准备兼容设备的 PyTorch 构建，原机为 2.5.1+cu121。CPU 可用于小范围排查，数值和速度可能不同。

```powershell
py -3.12 -m venv .venv312
$base = '.\.venv312\Scripts\python.exe'
& $base -m pip install numpy==2.5.5 scipy==1.18.1 pytrec-eval-terrier==0.5.11 huggingface_hub==2.4.0
& $base -m baseline.download_data --out data/raw/reteco_v1.1
py -3.11 -m venv .venv-neural
$neural = '.\.venv-neural\Scripts\python.exe'
& $neural -m pip install torch==2.5.1 transformers==5.14.1
$env:RETECO_MINILM = '.local/minilm'
& $base -c "from huggingface_hub import snapshot_download; snapshot_download('cross-encoder/ms-marco-MiniLM-L6-v2', revision='233902d25c440f23af6f7d6e94d2946bac0bee0a', local_dir='.local/minilm', allow_patterns=['*.json','vocab.txt','model.safetensors'])"
```

候选来自同仓库 `feat/reasonir` 的固定提交。下面以稀疏检出取回小组已经跑好的排名，避免把不同长度配置混在一起。保留原始 score，不能用名次替代相似度。已持有该快照时直接设置 `$pool` 即可。

```powershell
$rev = '5fb710288e24951f399ef7b86dc344110faf3131'
$rel = 'results/reasonir/supplement_20261210'
git clone -c core.autocrlf=false --no-checkout --filter=blob:none --single-branch --branch feat/reasonir https://github.com/runlin1113/OpenNLP.git .local/reasonir
git -C .local/reasonir sparse-checkout set "$rel/dev_q512_d512" "$rel/train_q512_d512"
git -C .local/reasonir checkout --detach $rev
$pool = ".local/reasonir/$rel"
```

## 3　计算神经分、重排、独立评分

```powershell
.\rerank\run.ps1 -Split dev -Runs "$pool/dev_q512_d512" -Python $rank -FeaturePython $base -NeuralPython $neural -Output results/replay_dev
& $base -m baseline.score --data data/raw/reteco_v1.1 --runs results/replay_dev/runs/Main --split dev --out results/replay_dev/official
```

以 [Main 官方评分器记录](evidence/20261223/metrics_dev.json) 为对照，核对 13 域、519 题、51,900 行、100% 查询覆盖与宏平均 0.4113007062372993。复跑请换新的输出目录。如有差异，依次比对候选哈希、MiniLM 原分、特征列、模型版本和最终排序。`.npz` 中包含用于消融的年份列，Main 按模型中的 23 个列名取值。

新查询只需要 `-Data` 下的 `<域>/examples_<split>.jsonl` 和 `<域>/documents.jsonl`、`-Runs` 下的 `<域>/run_1a_<split>.trec`。前两者分别读取 `id/query` 与 `id/content`，TREC 每行 `qid Q0 docid rank score tag`。需齐备 13 域。推理不读取 qrels。隐藏集不要运行本地评分器，也不要复用开发分数。`-UseExistingDevScores` 仅供拥有原机器默认路径和相应缓存的成员使用。

## 4　重训主模型与消融

```powershell
.\rerank\run.ps1 -Split train -Runs "$pool/train_q512_d512" -Python $rank -FeaturePython $base -NeuralPython $neural -Output results/refit
$env:RETECO_OUT = 'results/refit'
Copy-Item rerank/evidence/20261223/selected.json results/refit/selected.json
& $rank -m rerank.system fit
Remove-Item Env:RETECO_OUT
```

第一条生成 `train.npz` 并用发布模型做一次推理。`fit` 使用[固定划分](evidence/20261223/split_manifest.csv)的 863 题和训练标签，新模型写入 `results/refit/models`。如需重跑原选型，在设置 `RETECO_OUT` 后用 `rerank.learn`、`rerank.select_model` 代替复制配置。新实验不要把 `RETECO_MODELS` 指向发布模型目录。历史对照 `compare`、`verify.ps1` 和打包脚本另依赖旧 BM25 缓存、其他组 run 及归档目录。
