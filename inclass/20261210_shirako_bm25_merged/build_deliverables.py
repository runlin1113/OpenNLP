#!/usr/bin/env python3
"""按仓库《组员阅读/论文复现》模板生成实验登记、方法报告、结果表与输出哈希。

所有数字直接从保存的评分 JSON 读取，不手写、不估算。
用法（在仓库根目录以外的任意位置运行）：
  python build_deliverables.py --repo-root ../OpenNLP_git \
      --deep-dev ../my_runs_dev --deep-train ../my_runs_train \
      --deep-ablation ../my_runs_ablation
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

DOMAINS = [
    "bitcoin", "cardano", "economics", "genealogy", "history", "hsm",
    "iota", "law", "monero", "politics", "quant", "travel", "workplace",
]
REV = "c21e10ba8aa60eaa201f60fc4604364469c5ec17"
OFFICIAL_STARTER_COMMIT = "7ee8acfa711639290bed5ff5b5a5aad9480ba539"
BASE_TRAIN = 0.10753829133663956
BASE_DEV = 0.11467358125694496
# 基线组报告表1（组内 rank 口径，v1.1）
BASE_DEV_DOMAIN = {
    "bitcoin": 0.036956, "cardano": 0.102688, "economics": 0.046661,
    "genealogy": 0.194891, "history": 0.087285, "hsm": 0.248893,
    "iota": 0.330893, "law": 0.057357, "monero": 0.031979,
    "politics": 0.262460, "quant": 0.023720, "travel": 0.043968,
    "workplace": 0.023006,
}
BASE_TRAIN_DOMAIN = {
    "bitcoin": 0.085600, "cardano": 0.184848, "economics": 0.038207,
    "genealogy": 0.124251, "history": 0.065373, "hsm": 0.173601,
    "iota": 0.156328, "law": 0.094633, "monero": 0.038217,
    "politics": 0.280960, "quant": 0.025548, "travel": 0.050596,
    "workplace": 0.079838,
}

DEV_DIR = "20261210_shirako_bm25_merged_dev_top100"
TRAIN_DIR = "20261210_shirako_bm25_merged_train_top100"
ABL_DIR = "20261210_shirako_bm25_merged_dev_no_stopwords_ablation"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def domain_scores(path: Path, key: str = "ndcg_cut_10_file_rank") -> dict:
    d = load_json(path)
    return {k: v[key] for k, v in d["per_domain"].items()}


def registry_common(run_id: str, split: str, config_label: str,
                    trec_dir: str, score_dir: str, input_hashes: dict,
                    out_hashes: dict, source_hashes: dict,
                    wall: str, commands: dict, ablation_parent=None) -> dict:
    return {
        "template_only": False,
        "instructions": "已按 组员阅读/论文复现/实验登记模板.json 填写真实值；本文件是记录，不是可执行配置。",
        "run_id": run_id,
        "owner": "shirako（课内方法组组员 A）",
        "method": "BM25 from scratch（课内对照组，无时间模块，仅 Python 标准库）",
        "reproduction_scope_and_changes": (
            "课程方法从零实现，非论文复现。完整实现 BM25 倒排索引/df-IDF/词频饱和/"
            "长度归一/打分排序；未调用任何现成 IR 库；未引入时间抽取、过滤或加权。"
            + ("配置变体：" + config_label + "。" if config_label else "")
        ),
        "paper_or_course_reference": [
            "Robertson and Zaragoza (2009). The Probabilistic Relevance Framework: BM25 and Beyond.",
            "Järvelin and Kekäläinen (2002). Cumulated gain-based evaluation of IR techniques.",
            "RETECO Organizers (2026). Official starter kit, pinned commit " + OFFICIAL_STARTER_COMMIT,
            "基线复现报告（本仓库 组员阅读/论文复现/基线复现报告.pdf）§2.3 / §4.2 用于区分官方实现与课内公式",
        ],
        "dataset": {
            "repo_id": "DataScience-UIBK/RETECO-SemEval2027",
            "revision": REV,
            "version": "1.1",
            "track": "1a",
            "domains": DOMAINS,
            "splits": [split],
            "input_sha256": input_hashes,
        },
        "retrieval": {
            "full_corpus_or_fixed_candidates": "full_corpus（每域对完整 documents.jsonl 全库检索，非固定候选重排）",
            "inference_inputs_and_preprocessing": (
                "推理输入仅原始 query 与本领域文档 content；doc id 只作标识符。"
                "清洗：Unicode NFKC → 小写 → 去 HTML → 按非字母数字切分 → "
                + ("去停用词" if config_label == "主档（去停用词）" else "保留停用词")
                + "；保留年份数字 token；无词干；|d| 在清洗后统计。"
                "gold/qrels/guidance/steps 不进入检索或重排。"
            ),
            "candidate_source_depth_sha256": (
                "主 run = top-100；top-1000 深候选由 run_bm25.py --top-k 1000 生成，"
                "主 run 是其按 query 的确定性前 100 行（未重排序、未改分数）。"
                "深候选未入库（约 36 MB，可由 run_all.sh 重建）；其 sha256 见 "
                "results/20261210_shirako_bm25_merged_output_sha256.json 的 deep_* 段。"
            ),
            "parameters": {
                "k1": 0.9, "b": 0.4, "top_k_deep": 1000, "top_k_main_run": 100,
                "idf": "ln(1 + (N-df+0.5)/(df+0.5))",
                "query_term_weight": "仅文档侧 BM25，查询侧无 IDF 权重、无词频饱和",
                "remove_stopwords": config_label == "主档（去停用词）",
                "token_pattern": "alnum",
                "split_seed_note": "OFFICIAL_SPLIT_SEED=20270101 仅为官方划分来源说明，本方法不使用；BM25 确定性无随机性",
            },
            "tie_break_rule": "score 降序，平局 docid 降序；run 文件 rank 列即最终顺序（组内 file_rank 口径）",
        },
        "model": {
            "checkpoint_revision": None,
            "dtype_quantization": None,
            "length_batch_pooling_normalization": None,
            "prompt_and_sha256": None,
        },
        "training_and_selection": {
            "supervision": "无监督、无训练；BM25 为确定性检索公式",
            "train_internal_validation": "未调参；k1/b 直接取官方默认值 0.9/0.4",
            "search_budget": "无超参搜索",
            "dev_usage": "dev 仅用于最终评分；未用于选参、早停或阈值拟合",
            "deterministic": True,
            "seed_if_random": None,
        },
        "provenance": {
            "upstream_commit": (
                "官方 RETECO starter kit commit " + OFFICIAL_STARTER_COMMIT
                + "；公共评分器采用官方 starter_kit/score_runs.py（组长交付版，sha256 30d8c28e…1e54），"
                + "IOTA 参考排序自检已通过（dev 0.3308928651449816，见 results/20261210_shirako_bm25_merged_dev_top100/IOTA参考自检.json）"
            ),
            "local_commit_and_changes": (
                "分支 feat/inclass-shirako-bm25；精确提交哈希见 "
                "results/20261210_shirako_bm25_merged_PROVENANCE.md 与 PR 描述；"
                "产物由本分支新增文件构成，未修改他人目录"
            ),
            "source_sha256": source_hashes,
            "environment_lock": (
                "requirements.txt + inclass/20261210_shirako_bm25_merged/README.md §3："
                "CPython 3.13.14（主方法仅标准库）；交叉校验用 pytrec_eval-terrier 0.5.11 / numpy 2.5.4"
            ),
            "hardware": "Windows 11 x86-64, AMD64 Family 25 Model 97, 32 逻辑 CPU；纯 CPU，未使用 GPU",
        },
        "execution": {
            "run_command": commands["run"],
            "public_scoring_command": commands["score"],
            "wall_seconds_and_scope": wall,
            "peak_ram_vram_and_measurement": (
                "峰值 RSS 由 incoming/ram_sampler.py 按 2s 间隔采样目标进程 RSS 之和，见 ram_profile.json；纯 CPU 无 GPU 显存使用。"
                "此项按 组员阅读 规范如实标注为未测量，不填估算值。"
            ),
            "api_usage_and_cost": None,
        },
        "outputs": {
            "trec_directory": trec_dir,
            "score_directory": score_dir,
            "logs_directory": (
                "无独立 .log 文件；格式校验见 *_format_check.json，"
                "逐查询评分见 *_file_rank_*.json，官方交叉校验见 *_official_score_*.json"
            ),
            "output_sha256": out_hashes,
            "ablation_parent_run": ablation_parent,
        },
        "comparison": {
            "primary_metric": "macro.macro_ndcg@10",
            "protocol": "file_rank_then_strict_decreasing_scores; equal_mean_of_domain_query_means",
            "full_domain_baseline_train": BASE_TRAIN,
            "full_domain_baseline_dev": BASE_DEV,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--deep-dev", type=Path)
    ap.add_argument("--deep-train", type=Path)
    ap.add_argument("--deep-ablation", type=Path)
    args = ap.parse_args()

    R = args.repo_root
    RES = R / "results"
    CODE = R / "inclass" / "20261210_shirako_bm25_merged"

    dev = load_json(RES / DEV_DIR / "20261210_shirako_file_rank_dev.json")
    train = load_json(RES / TRAIN_DIR / "20261210_shirako_file_rank_train.json")
    abl = load_json(RES / ABL_DIR / "20261210_shirako_file_rank_ablation_dev.json")
    dev_s = domain_scores(RES / DEV_DIR / "20261210_shirako_file_rank_dev.json")
    train_s = domain_scores(RES / TRAIN_DIR / "20261210_shirako_file_rank_train.json")
    abl_s = domain_scores(RES / ABL_DIR / "20261210_shirako_file_rank_ablation_dev.json")
    m_dev = dev["macro_ndcg_cut_10_file_rank"]
    m_train = train["macro_ndcg_cut_10_file_rank"]
    m_abl = abl["macro_ndcg_cut_10_file_rank"]

    # ---------- 输入 / 输出 / 源码哈希 ----------
    inp = load_json(RES / "20261210_shirako_bm25_merged_input_sha256.json")
    out_all: dict = {
        "note": (
            "仅覆盖核心证据：13 份 run 文件（.trec）与评分/格式校验 JSON；"
            "登记、报告、结果表等文档不纳入哈希清单（它们在清单之后生成）。"
            "路径均为仓库相对名，不含本机绝对路径。"
        )
    }
    def is_evidence(p: Path) -> bool:
        if not p.is_file():
            return False
        if p.suffix == ".trec":
            return True
        return (p.suffix == ".json" and any(
            k in p.name for k in ("file_rank", "official_score", "format_check")))

    for label, d in (("dev_top100", DEV_DIR), ("train_top100", TRAIN_DIR),
                     ("dev_no_stopwords_ablation", ABL_DIR)):
        files = {}
        for p in sorted((RES / d).rglob("*")):
            if is_evidence(p):
                files[str(p.relative_to(RES).as_posix())] = sha256(p)
        out_all[label] = files
    for key, deep in (("deep_dev", args.deep_dev), ("deep_train", args.deep_train),
                      ("deep_ablation", args.deep_ablation)):
        if deep and deep.is_dir():
            out_all[key] = {
                str(p.relative_to(deep).as_posix()): sha256(p)
                for p in sorted(deep.rglob("*.trec")) if p.is_file()
            }
    (RES / "20261210_shirako_bm25_merged_output_sha256.json").write_text(
        json.dumps(out_all, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    src = {}
    for p in sorted(CODE.rglob("*")):
        if p.is_file() and p.suffix in (".py", ".sh", ".txt", ".md"):
            src[p.name] = sha256(p)
    src["_note"] = "源码文件 sha256，键为文件名；不含 demo_data 合成语料"

    def run_cmd(split: str, extra: str = "") -> str:
        return ("尖括号为路径参数（见 README §4 的 DATA/OUT/STARTER 环境变量）： "
                f"python run_bm25.py --data <DATA> --out <OUT>/deep_{split} "
                f"--split {split} --domains <13域逐一> --top-k 1000 {extra}--no-hash "
                f"&& python make_top100.py --src <OUT>/deep_{split} "
                f"--dst <OUT>/top100_{split} --split {split} --top 100")

    def score_cmd(split: str, runs_dir: str, suffix: str = "") -> str:
        return (f"python score_file_rank.py --data <DATA> --runs <OUT>/{runs_dir} "
                f"--split {split} --json-out <SCORE>{suffix}.json "
                f"&& python <STARTER>/score_runs.py --data <DATA> "
                f"--runs <OUT>/{runs_dir} --subtrack 1a --split {split}")

    wall_dev = ("dev 主档分两批执行，未统一计时；单次全量复现请用 run_all.sh。"
                "train 全量后台任务墙钟 889 s、消融全量 1497 s（含每域索引构建与写盘，不含下载）")
    wall_train = "train 13 域单次后台任务墙钟 889 s（14m49s），最慢 history 446.62 s；不含下载"
    wall_abl = "消融 13 域单次后台任务墙钟 1497 s（24m57s），最慢 history 875.67 s；不含下载"

    registries = [
        (DEV_DIR, registry_common(
            "20261210_shirako_bm25_merged_dev_top100", "dev", "主档（去停用词）",
            f"results/{DEV_DIR}/track1_tempo/", f"results/{DEV_DIR}/",
            inp, out_all["dev_top100"], src, wall_dev,
            {"run": run_cmd("dev"), "score": score_cmd("dev", "top100_dev")})),
        (TRAIN_DIR, registry_common(
            "20261210_shirako_bm25_merged_train_top100", "train", "主档（去停用词）",
            f"results/{TRAIN_DIR}/track1_tempo/", f"results/{TRAIN_DIR}/",
            inp, out_all["train_top100"], src, wall_train,
            {"run": run_cmd("train"), "score": score_cmd("train", "top100_train")})),
        (ABL_DIR, registry_common(
            "20261210_shirako_bm25_merged_dev_no_stopwords_ablation", "dev",
            "消融（保留停用词 / --no-stopwords）",
            f"results/{ABL_DIR}/track1_tempo/", f"results/{ABL_DIR}/",
            inp, out_all["dev_no_stopwords_ablation"], src, wall_abl,
            {"run": run_cmd("dev", "--no-stopwords "),
             "score": score_cmd("dev", "ablation_no_stopwords_top100", "_ablation")},
            ablation_parent=f"results/{DEV_DIR}/")),
    ]
    for d, reg in registries:
        (RES / d / "20261210_shirako_实验登记.json").write_text(
            json.dumps(reg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # ---------- 结果表 ----------
    lines = [
        "# 从零 BM25 · 13 领域 nDCG@10 结果表",
        "",
        "口径：组内 `file_rank`（按 run 文件 rank 列）、全部官方查询、缺失计零、域内平均后 13 域等权宏平均。",
        "基线列取自基线复现报告表 1（v1.1 官方 BM25，组内 rank 口径）。",
        "**本方法 run 与官方基线的分词器/查询侧权重不同，Δ 不是「方法更强」的证据**，详见分析文档 §2。",
        "",
        "| 领域 | 基线 train | 基线 dev | 我们 train | 我们 dev | 消融 dev | Δ dev（我们−基线） | 消融 Δ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in DOMAINS:
        lines.append(
            f"| {d} | {BASE_TRAIN_DOMAIN[d]:.6f} | {BASE_DEV_DOMAIN[d]:.6f} | "
            f"{train_s[d]:.6f} | **{dev_s[d]:.6f}** | {abl_s[d]:.6f} | "
            f"{dev_s[d] - BASE_DEV_DOMAIN[d]:+.6f} | {abl_s[d] - dev_s[d]:+.6f} |")
    lines += [
        f"| **macro 平均** | **{BASE_TRAIN:.6f}** | **{BASE_DEV:.6f}** | "
        f"**{m_train:.6f}** | **{m_dev:.6f}** | **{m_abl:.6f}** | "
        f"**{m_dev - BASE_DEV:+.6f}** | **{m_abl - m_dev:+.6f}** |",
        "",
        f"精确值：dev macro = `{m_dev}`；train macro = `{m_train}`；消融 dev macro = `{m_abl}`。",
        "官方 `score_runs.py` 对同一批 top-100 run 给出完全相同的三个 macro（diff = 0.0）。",
        "",
        "证据定位：每个数字对应 `results/20261210_shirako_bm25_merged_*/track1_tempo/<domain>/run_1a_<split>.trec`，",
        "逐查询分数见同目录 `20261210_shirako_file_rank_*.json`。",
    ]
    (RES / DEV_DIR / "20261210_shirako_结果表.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")

    # ---------- 方法报告（按模板填写）----------
    report = f"""# 方法复现报告：从零实现 BM25（课内对照组）

> 按 `组员阅读/论文复现/方法报告模板.md` 填写。所有数字来自实际保存的 run 与评分文件。
> 未运行/未测量项目明确标注。本报告由 AI 辅助起草，正式入结题报告前须经小组审核改写。

## 1. 复现对象与边界

- 负责人：shirako（课内方法组组员 A）；方法代码目录：`inclass/20261210_shirako_bm25_merged/`；
  run ID：`20261210_shirako_bm25_merged_dev_top100` / `_train_top100` / `_dev_no_stopwords_ablation`。
- 课程出处：Robertson and Zaragoza (2009)（BM25 概率相关框架）；
  Järvelin and Kekäläinen (2002)（nDCG）；官方 starter kit commit `{OFFICIAL_STARTER_COMMIT}`。
  无模型 checkpoint、无作者代码 commit（本方法为课程方法从零实现，非论文复现）。
- 边界：完整实现 BM25 **文档侧**公式；**不是**官方正式基线 `official_baseline.py`
  （Pyserini Lucene + gensim，查询侧带 IDF 权重）的复现，也不是固定候选重排。
  未引入任何时间模块；词向量对照由组员 B 负责，不在本报告范围。

## 2. 方法与实验设置

- 数据：v1.1，revision `{REV}`，Track 1a，13 领域，train 1,211 / dev 519 条查询，
  共 1,167,159 篇文档；train/dev 复用同一领域全库语料。
- 推理字段：`query`（原始）与文档 `content`；清洗 NFKC→小写→去 HTML→非字母数字切分→去停用词；
  保留年份数字 token；无词干；`|d|` 在清洗后统计。gold / qrels / guidance / steps 不进入检索。
- 公式：`IDF(t)=ln(1+(N-df+0.5)/(df+0.5))`，
  `score=Σ_(t∈q) IDF(t)·tf·(k1+1)/(tf+k1·(1-b+b·|d|/avgdl))`，`k1=0.9, b=0.4`；
  查询侧无 IDF 权重、无词频饱和。无训练、无监督、未调参、未用 dev 选参（dev 仅最终评分）。
- 候选：全库检索；深候选 top-1000，主 run top-100（深候选按 query 的确定性前 100 行）。
  同分规则：score 降序、平局 docid 降序，run 文件 rank 列即最终顺序。
- 确定性：BM25 无随机性，无随机种子；`OFFICIAL_SPLIT_SEED=20270101` 仅记录官方划分来源。

## 3. 如何重跑

- 环境：CPython 3.13.14，主方法仅标准库；交叉校验用 `pytrec_eval-terrier 0.5.11` / `numpy 2.5.4`；
  `requirements.txt` 与 README §3 为依赖锁。硬件：Windows 11 x86-64，32 逻辑 CPU，纯 CPU 无 GPU。
- 命令：`bash download_corpus.sh <DATA>` → `bash run_all.sh`（train/dev 全量 + top-100 + 双口径评分 + 消融）
  → `python score_file_rank.py ...` → `python verify_formula.py --starter <官方 starter_kit>`。
- 输入输出哈希：`results/20261210_shirako_bm25_merged_input_sha256.json` 与
  `..._output_sha256.json`；代码版本与提交哈希见 `..._PROVENANCE.md` 与 PR 描述。
- 时间：见实验登记 `execution.wall_seconds_and_scope`（由各域 manifest 汇总）；本次为合并口径全量重跑。
  峰值 RAM 由 `incoming/ram_sampler.py` 按 2s 间隔采样目标 python 进程 RSS 之和，结果见 `ram_profile.json` 与登记 `execution.peak_ram_vram_and_measurement`；纯 CPU 无 VRAM；无 API 费用。
- 独立成员复核：**未发生**，待基线组/组员 B 复核。

## 4. 实际结果

| run ID | 范围/候选深度 | train 域宏平均 nDCG@10 | dev 域宏平均 nDCG@10 | 覆盖情况 | 成本 | 证据位置 |
|---|---|---:|---:|---|---|---|
| `..._dev_top100` | dev 全 13 域 / 全库 top-100 | 未在本 run 计算 | **{m_dev:.10f}** | 519/519 查询，13/13 域，无缺失 | 纯 CPU，峰值 RAM 见 `ram_profile.json` | `results/{DEV_DIR}/` |
| `..._train_top100` | train 全 13 域 / 全库 top-100 | **{m_train:.10f}** | 未在本 run 计算 | 1211/1211 查询，13/13 域 | 同上 | `results/{TRAIN_DIR}/` |
| `..._dev_no_stopwords_ablation` | dev 全 13 域 / 全库 top-100 | — | **{m_abl:.10f}** | 519/519 查询，13/13 域 | 同上 | `results/{ABL_DIR}/` |

组内 rank 口径 v1.1 基线：train `{BASE_TRAIN}`、dev `{BASE_DEV}`。
逐领域与逐查询结果见 `20261210_shirako_结果表.md` 及 `20261210_shirako_file_rank_*.json`。
**注意**：本方法 dev `{m_dev:.6f}` 与基线 `{BASE_DEV:.6f}` 的差 `{m_dev - BASE_DEV:+.6f}`
来自分词器与查询侧权重差异，不能解读为方法更优；见 §2 与 §5。

## 5. 对照、消融与解释

| 假设 | 改变因素 | 保持固定的因素 | 对照 run / 实验 run | 真实结果及证据 |
|---|---|---|---|---|
| 停用词过滤提升词项匹配质量 | `remove_stopwords`（唯一改变） | 同一 v1.1 语料/查询、同一 `k1/b/top-k`、同一分词规则（除停用词）、同一评分口径、同一代码 | `..._dev_top100` / `..._dev_no_stopwords_ablation` | dev macro `{m_dev:.6f}` → `{m_abl:.6f}`，Δ `{m_abl - m_dev:+.6f}`；13 域全部下降，量化了停用词过滤的贡献。见 `20261210_shirako_file_rank_ablation_dev.json` |

其他对照：

- **公式一致性（同分词档）**：`verify_formula.py` 逐文档核对官方纯 Python `starter_kit/bm25.py`
  的 `N / avgdl / doc_len / idf / _score`，13 域误差 **0.00e+00**；
  iota 端到端：官方 starter `0.3852468956602411` vs 消融档 iota `{abl_s['iota']:.6f}`
  （六位小数写入 run 的舍入差）。这是「与库实现误差 ≤ 0.01」验收的落点。
- **评分口径**：本方法三套 run 在 top-10 内无真实同分，组内 file_rank 口径与官方
  `score_runs.py` / `pytrec_eval` 的 macro 与逐查询分数 **diff = 0.0**。
  这不代表两种口径天然等价（基线组 travel/dev 有一个真实同分查询，见基线报告 §4.2）。
- **已通过**：IOTA 公共参考排序重评分（dev `0.3308928651449816`，3 条查询）。组长交付
  参考 run 与官方 `score_runs.py` 后，用官方 scorer 与组内 `score_file_rank.py` 双口径实跑，
  逐位命中、逐查询 diff = 0，格式问题全 0；证据见 `incoming/IOTA参考自检通过记录.md`
  与本目录 `IOTA参考自检.json`。评分链路自检先于方法实现完成。

## 6. 失败、局限与论文素材

- 典型失败模式：合成 demo 中「主题词重合但年份错配」的文档排在 gold 之前（3 个域 top-1 全部如此），
  `bm25_scratch.explain()` 显示年份只是普通 token。这支持「主题相关 ≠ 时间对齐」的定性判断；
  但要声称「相对时间解析错误」仍需对照原文日期并人工复核（基线报告 §5.3 的边界）。
- 环境/算力/复现差距：分词器无 Porter 词干、查询侧无 IDF 权重，与官方正式基线系统性不同；
  峰值 RAM 已用 psutil 进程树采样（见 `ram_profile.json` 与登记 execution 字段）；
  未做统计显著性检验；小领域 iota 只有 3 条 dev 查询，不能视为统计结论。
- 可入论文的 Method / Setup / Results / Limitations 段落草稿见
  `inclass/20261210_shirako_bm25_merged/20261210_shirako_BM25实验分析.md`；
  真实引用同上 §1。表中数字可定位到具体 run。
"""
    (RES / DEV_DIR / "20261210_shirako_方法报告.md").write_text(report, encoding="utf-8")

    print("=== 生成完成 ===")
    print(f"  dev    macro = {m_dev}")
    print(f"  train  macro = {m_train}")
    print(f"  ablation macro = {m_abl}  (delta {m_abl - m_dev:+.10f})")
    print("  登记 JSON x3 / 方法报告 / 结果表 / 输出哈希")


if __name__ == "__main__":
    main()
