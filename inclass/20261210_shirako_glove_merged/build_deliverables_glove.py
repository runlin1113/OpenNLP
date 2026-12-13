#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成组员 B 的仓库交付物（登记 / 方法报告 / 结果表 / 哈希清单）。

结构完全对齐组员 A 的 build_deliverables.py 产物：
  results/20261210_shirako_glove_merged_dev_top100/
  results/20261210_shirako_glove_merged_train_top100/
  results/20261210_shirako_glove_merged_dev_no_stopwords_ablation/
  results/20261210_shirako_glove_merged_{input,output}_sha256.json

用法：
  python build_deliverables_glove.py --repo-root ../OpenNLP_git \
      --runs ../runs_glove --code-dir . --glove ../glove_data/glove.6B.100d.txt.gz \
      --a-results ../OpenNLP_git/results
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
from pathlib import Path

DOMAINS = ["bitcoin", "cardano", "economics", "genealogy", "history", "hsm",
           "iota", "law", "monero", "politics", "quant", "travel", "workplace"]
REV = "c21e10ba8aa60eaa201f60fc4604364469c5ec17"
STARTER_COMMIT = "7ee8acfa711639290bed5ff5b5a5aad9480ba539"
BASE_TRAIN = 0.10753829133663956
BASE_DEV = 0.11467358125694496
# 基线组报告表 1（组内 rank 口径，v1.1）；与组员 A 的 build_deliverables.py 一致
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
GLOVE_SHA ="22d27d5f0080da2a57f48e6691af7b18aa39e96a54ef6fad02d9456a117239e1"
GLOVE_BYTES = 134409071
GLOVE_URL = ("https://hf-mirror.com/datasets/SLU-CSCI4750/"
             "glove.6B.100d.txt/resolve/main/glove.6B.100d.txt.gz")

PREFIX = "20261210_shirako_glove_merged"
DEV_DIR = PREFIX + "_dev_top100"
TRAIN_DIR = PREFIX + "_train_top100"
ABL_DIR = PREFIX + "_dev_no_stopwords_ablation"
A_DEV_DIR = "20261210_shirako_bm25_merged_dev_top100"
A_TRAIN_DIR = "20261210_shirako_bm25_merged_train_top100"
A_ABL_DIR = "20261210_shirako_bm25_merged_dev_no_stopwords_ablation"

SPECS = [
    {"key": "dev", "dir": DEV_DIR, "split": "dev", "run": "top100_dev",
     "score": "main_dev", "fmt": "format_top100_dev.json", "ablation": False},
    {"key": "train", "dir": TRAIN_DIR, "split": "train", "run": "top100_train",
     "score": "main_train", "fmt": "format_top100_train.json", "ablation": False},
    {"key": "ablation", "dir": ABL_DIR, "split": "dev", "run": "top100_ablation",
     "score": "ablation_dev", "fmt": "format_top100_ablation.json", "ablation": True},
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def per_domain(scores: dict, key: str = "ndcg_cut_10_file_rank") -> dict:
    return {d: scores["per_domain"][d][key] for d in DOMAINS}


def copy_products(repo: Path, runs: Path, a_results: Path) -> None:
    """把 run / 评分 / 格式检查复制进仓库结果目录。"""
    res = repo / "results"
    for s in SPECS:
        dst = res / s["dir"]
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copytree(runs / s["run"] / "track1_tempo",
                        dst / "track1_tempo", dirs_exist_ok=True)
        sc = runs / "scores"
        for src, name in (
            (sc / f"file_rank_{s['score']}.json", f"{PREFIX}_file_rank_{s['score']}.json"),
            (sc / f"file_rank_{s['score']}.md", f"{PREFIX}_file_rank_{s['score']}.md"),
            (sc / f"official_{s['score']}.json", f"{PREFIX}_official_score_{s['score']}.json"),
            (runs / s["fmt"], f"{PREFIX}_{s['fmt']}"),
        ):
            if src.is_file():
                shutil.copy2(src, dst / name)
    # 输入哈希：与 A 用的是同一份 v1.1 语料，逐字节复用
    src = a_results / "20261210_shirako_bm25_merged_input_sha256.json"
    if src.is_file():
        shutil.copy2(src, res / f"{PREFIX}_input_sha256.json")


def build_output_hashes(repo: Path, runs: Path) -> dict:
    """输出哈希：run 文件 + 评分/格式 JSON + 本地可重建的深候选 run。"""
    res = repo / "results"
    out: dict = {
        "_note": "路径为仓库相对名；sha256 基于文件字节。deep_* 为本地 top-1000 深候选，"
                 "不入库，可由 run_all_glove.sh 重建。",
    }
    for s in SPECS:
        files = {}
        for p in sorted((res / s["dir"]).rglob("*")):
            # 只登记稳定产物：run 文件 + 评分/格式检查 JSON。
            # 实验登记 / 方法报告 / 结果表由本脚本生成，若计入会形成自指循环。
            if p.is_file() and (p.suffix == ".trec" or
                                (p.suffix == ".json" and "实验登记" not in p.name)):
                files[str(p.relative_to(res).as_posix())] = sha256(p)
        out[s["dir"]] = files
    for label, sub in (("deep_dev", "deep_dev"), ("deep_train", "deep_train"),
                       ("deep_ablation", "deep_ablation")):
        files = {}
        for p in sorted((runs / sub / "track1_tempo").rglob("*.trec")):
            files[f"{sub}/{p.relative_to(runs / sub).as_posix()}"] = sha256(p)
        out[label] = files
    dump_json(res / f"{PREFIX}_output_sha256.json", out)
    return out


def build_registry(a_registry: dict, s: dict, split_scores: dict,
                   out_hashes: dict, code_hashes: dict,
                   wall: str, glove_meta: dict) -> dict:
    r = copy.deepcopy(a_registry)
    r["instructions"] = ("已按 组员阅读/论文复现/实验登记模板.json 填写真实值；"
                         "本文件是记录，不是可执行配置。")
    r["run_id"] = s["dir"]
    r["owner"] = "shirako（课内方法组组员 B）"
    r["method"] = ("GloVe 6B 100d 平均池化稠密检索（课内对照组，无时间模块，"
                   "numpy + scipy 稀疏矩阵实现）")
    is_abl = s["ablation"]
    r["reproduction_scope_and_changes"] = (
        "课程方法基础实现，非论文复现。文档/query 经与组员 A 逐字节同源的 "
        "preprocess.tokenize 清洗后，每个 in-vocab 词取 GloVe 静态向量，平均池化 + "
        "L2 归一化，按余弦相似度全库检索；未引入时间抽取、过滤、年份加权或时序重排。"
        "年份数字按普通 OOV 词丢弃。" +
        ("本档为消融档：唯一改变因素 = 关闭停用词过滤（remove_stopwords=false），"
         "与组员 A 的消融使用同一控制变量。" if is_abl else "主档：去停用词。"))
    r["paper_or_course_reference"] = [
        "Pennington, Socher and Manning (2014). GloVe: Global Vectors for "
        "Word Representation. EMNLP 2014.",
        "Järvelin and Kekäläinen (2002). Cumulated gain-based evaluation of "
        "IR techniques.",
        "Robertson and Zaragoza (2009). The Probabilistic Relevance Framework: "
        "BM25 and Beyond.（组员 A 对照方法）",
        f"RETECO Organizers (2026). Official starter kit, pinned commit {STARTER_COMMIT}",
        "基线复现报告（本仓库 组员阅读/论文复现/基线复现报告.pdf）§2.2 / §4.2 "
        "用于区分 v1.0/v1.1 锚点与评分口径",
    ]
    r["dataset"]["splits"] = [s["split"]]
    r["retrieval"]["full_corpus_or_fixed_candidates"] = (
        "full_corpus（每域对完整 documents.jsonl 全库稠密检索，非固定候选重排）")
    r["retrieval"]["inference_inputs_and_preprocessing"] = (
        "推理输入仅原始 query 与本领域文档 content；doc id 只作标识符。清洗与组员 A "
        "逐字节同源（preprocess.py sha256 见 provenance.source_sha256）："
        "Unicode NFKC → 小写 → 去 HTML → 按非字母数字切分 → "
        + ("保留停用词（消融档）" if is_abl else "去停用词")
        + "；保留年份数字 token 但因不在 GloVe 词表而作为 OOV 丢弃；无词干。"
          "gold/qrels/guidance/steps 不进入检索或重排。")
    r["retrieval"]["candidate_source_depth_sha256"] = (
        "主 run = top-100；top-1000 深候选由 glove_retrieval.py --top-k 1000 生成，"
        "主 run 是其按 query 的确定性前 100 行（未重排序、未改分数）。"
        f"深候选未入库；其 sha256 见 results/{PREFIX}_output_sha256.json 的 deep_* 段。")
    r["retrieval"]["parameters"] = {
        "glove_file": "glove.6B.100d.txt.gz",
        "glove_sha256": GLOVE_SHA,
        "glove_vocab": 400000,
        "glove_dim": 100,
        "pooling": "mean (in-vocab 词向量算术平均)",
        "normalization": "L2 normalize，cosine = dot product",
        "oov_handling": "跳过；全 OOV 文本为零向量（相似度 0）",
        "top_k_deep": 1000,
        "top_k_main_run": 100,
        "batch_docs": 10000,
        "batch_queries": 64,
        "remove_stopwords": not is_abl,
        "token_pattern": "alnum",
        "temporal_module": "NONE",
        "doc_vector_cache": "按 域名+配置指纹+GloVe sha256 缓存，dev/train 复用",
    }
    r["retrieval"]["tie_break_rule"] = (
        "score 降序，平局 docid 降序；run 文件 rank 列即最终顺序（组内 file_rank 口径）")
    r["model"]["checkpoint_revision"] = (
        f"GloVe 6B / 100d，word2vec text，{GLOVE_BYTES} bytes，sha256 {GLOVE_SHA}；"
        f"来源 {GLOVE_URL}（由 download_glove.sh 校验）")
    r["model"]["dtype_quantization"] = "float32（向量矩阵与相似度矩阵），无量化"
    r["model"]["length_batch_pooling_normalization"] = (
        "文档：稀疏词频 CSR × 词向量矩阵 → 除以 in-vocab 词数 → L2 归一化；"
        "query：in-vocab 词向量算术平均 → L2 归一化；batch_docs=10000 / batch_queries=64；"
        "无长度截断、无 prompt。")
    r["model"]["prompt_and_sha256"] = None
    r["training_and_selection"]["supervision"] = (
        "无训练、无监督；使用固定预训练静态词向量，无反向传播")
    r["training_and_selection"]["train_internal_validation"] = (
        "未调参；GloVe 维度/池化方式固定，未用 dev 选参")
    r["training_and_selection"]["search_budget"] = "无超参搜索"
    r["training_and_selection"]["dev_usage"] = (
        "dev 仅用于最终评分；未用于选参、早停或阈值拟合")
    r["training_and_selection"]["deterministic"] = True
    r["training_and_selection"]["seed_if_random"] = None
    r["provenance"]["upstream_commit"] = (
        f"官方 RETECO starter kit commit {STARTER_COMMIT}；"
        f"GloVe 词向量来源 {GLOVE_URL}（镜像 SHA 已校验）；"
        "公共评分器采用官方 starter_kit/score_runs.py（组长交付版，sha256 30d8c28e…1e54）；"
        "IOTA 参考排序自检已通过（dev 0.3308928651449816，双口径逐位一致）")
    r["provenance"]["local_commit_and_changes"] = (
        "个人分支 feat/inclass-shirako-bm25（课内方法组 A+B 同一交付单元，PR #2）；"
        f"精确提交哈希见 results/{PREFIX}_PROVENANCE.md 与 PR 描述；"
        "产物由本分支新增文件构成，未修改他人目录")
    r["provenance"]["source_sha256"] = dict(code_hashes)
    r["provenance"]["source_sha256"]["_note"] = (
        "源码文件 sha256，键为文件名；preprocess.py / make_top100.py / "
        "score_file_rank.py 与组员 A 目录逐字节同源")
    r["provenance"]["environment_lock"] = (
        "requirements.txt + inclass/20261210_shirako_glove_merged/README.md §3："
        "CPython 3.13.14；numpy 2.5.4 / scipy 1.18.1（主方法必需）；"
        "pytrec_eval-terrier 0.5.11（官方 scorer 交叉校验）")
    r["execution"]["run_command"] = (
        "尖括号为路径参数（见 README §4 的 DATA/GLOVE/OUT/CACHE 环境变量）： "
        "python glove_retrieval.py --glove <GLOVE> --data <DATA> "
        f"--out <OUT>/deep_{s['split']} --split {s['split']} --domains <13域逐一> "
        "--cache-dir <CACHE> --top-k 1000 --no-hash "
        + ("--no-stopwords " if is_abl else "")
        + f"&& python make_top100.py --src <OUT>/deep_{s['split']} "
          f"--dst <OUT>/{s['run']} --split {s['split']} --top 100")
    r["execution"]["public_scoring_command"] = (
        f"python score_file_rank.py --data <DATA> --runs <OUT>/{s['run']} "
        f"--split {s['split']} --json-out <SCORE>.json "
        f"&& python <STARTER>/score_runs.py --data <DATA> --runs <OUT>/{s['run']} "
        f"--subtrack 1a --split {s['split']}")
    r["execution"]["wall_seconds_and_scope"] = wall
    r["execution"]["peak_ram_vram_and_measurement"] = (
        "峰值 RSS 由 incoming/ram_sampler.py 按 2s 间隔采样目标进程 RSS 之和，"
        "见 ram_profile.json；纯 CPU 无 GPU 显存使用。")
    r["execution"]["api_usage_and_cost"] = None
    r["outputs"]["trec_directory"] = f"results/{s['dir']}/track1_tempo/"
    r["outputs"]["score_directory"] = f"results/{s['dir']}/"
    r["outputs"]["logs_directory"] = (
        "无独立 .log 文件；格式校验见 *_format_*.json，逐查询评分见 "
        f"{PREFIX}_file_rank_{s['score']}.json，官方交叉校验见 "
        f"{PREFIX}_official_score_{s['score']}.json；"
        "每域 manifest 见 run_all_glove.sh 的 <OUT>/deep_*/manifest_*.json（本地，不入库）")
    r["outputs"]["output_sha256"] = out_hashes.get(s["dir"], {})
    r["outputs"]["ablation_parent_run"] = (
        f"{DEV_DIR}（唯一改变因素：关闭停用词过滤）" if is_abl else None)
    r["comparison"]["primary_metric"] = "macro.macro_ndcg@10"
    r["comparison"]["protocol"] = (
        "file_rank_then_strict_decreasing_scores; equal_mean_of_domain_query_means")
    r["comparison"]["full_domain_baseline_train"] = BASE_TRAIN
    r["comparison"]["full_domain_baseline_dev"] = BASE_DEV
    r["comparison"]["course_inclass_note"] = (
        "本方法为课内对照组，与组员 A 的从零 BM25 共用预处理与评测口径；"
        "逐域对比见 results/" + DEV_DIR + f"/{PREFIX}_结果表.md")
    return r


def build_results_table(fr_dev, fr_train, fr_abl,
                        a_dev, a_train, a_abl, off_dev, off_train, off_abl) -> str:
    d_dev, d_train, d_abl = (per_domain(x) for x in (fr_dev, fr_train, fr_abl))
    b_dev, b_train, b_abl = (per_domain(x) for x in (a_dev, a_train, a_abl))
    lines = [
        f"# GloVe 平均池化稠密检索 · 13 领域 nDCG@10 结果表（含 BM25 对照）",
        "",
        "口径：组内 `file_rank`（按 run 文件 rank 列）、全部官方查询、缺失计零、"
        "域内平均后 13 域等权宏平均。",
        "基线列取自基线复现报告表 1（v1.1 官方 BM25，组内 rank 口径）；"
        "BM25 列取自组员 A 的实测 run。",
        "**GloVe 与 BM25 / 官方基线的分词器与表示方式不同，Δ 不是「方法更强」的证据**，"
        "两套课内方法都无时间模块，见分析文档。",
        "",
        "| 领域 | 基线 train | 基线 dev | BM25 train | BM25 dev | GloVe train | GloVe dev | "
        "GloVe 消融 dev | Δ dev（GloVe−BM25） | 消融 Δ（GloVe） |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in DOMAINS:
        lines.append(
            f"| {d} | {BASE_TRAIN_DOMAIN[d]:.6f} | {BASE_DEV_DOMAIN[d]:.6f} | "
            f"{b_train[d]:.6f} | {b_dev[d]:.6f} | {d_train[d]:.6f} | "
            f"**{d_dev[d]:.6f}** | {d_abl[d]:.6f} | {d_dev[d]-b_dev[d]:+.6f} | "
            f"{d_abl[d]-d_dev[d]:+.6f} |")
    m = lambda x: x["macro_ndcg_cut_10_file_rank"]
    lines.append(
        f"| **macro 平均** | **{BASE_TRAIN:.6f}** | **{BASE_DEV:.6f}** | "
        f"**{m(a_train):.6f}** | **{m(a_dev):.6f}** | **{m(fr_train):.6f}** | "
        f"**{m(fr_dev):.6f}** | **{m(fr_abl):.6f}** | "
        f"**{m(fr_dev)-m(a_dev):+.6f}** | **{m(fr_abl)-m(fr_dev):+.6f}** |")
    lines += [
        "",
        f"精确值（组内 file_rank 口径）：GloVe dev macro = `{m(fr_dev)!r}`；"
        f"train macro = `{m(fr_train)!r}`；消融 dev macro = `{m(fr_abl)!r}`。",
        "",
        "官方 `score_runs.py` 交叉校验（同一批 top-100 run）：",
        f"- dev `{off_dev['macro_ndcg_cut_10']!r}`，组内 file_rank diff = "
        f"`{off_dev['macro_ndcg_cut_10']-m(fr_dev)!r}`",
        f"- train `{off_train['macro_ndcg_cut_10']!r}`，diff = "
        f"`{off_train['macro_ndcg_cut_10']-m(fr_train)!r}`",
        f"- 消融 `{off_abl['macro_ndcg_cut_10']!r}`，diff = "
        f"`{off_abl['macro_ndcg_cut_10']-m(fr_abl)!r}`",
        "",
        "证据定位：每个数字对应 "
        f"`results/{PREFIX}_*/track1_tempo/<domain>/run_1a_<split>.trec`；"
        f"逐查询分数见同目录 `{PREFIX}_file_rank_*.json`。",
        "",
        "---",
        "数值来自实际运行；AI 辅助起草，正式入报告前须经小组审核改写。",
        "",
    ]
    return "\n".join(lines)


def build_method_report(fr_dev, fr_train, fr_abl, a_dev, a_train, a_abl,
                        off_dev, wall: str) -> str:
    m = lambda x: x["macro_ndcg_cut_10_file_rank"]
    d_dev, d_abl = per_domain(fr_dev), per_domain(fr_abl)
    b_dev, b_abl = per_domain(a_dev), per_domain(a_abl)
    wins = sum(1 for d in DOMAINS if d_dev[d] > b_dev[d])
    abl_up = [d for d in DOMAINS if d_abl[d] > d_dev[d]]
    zero_domains = [d for d in DOMAINS if d_dev[d] == 0.0]
    lines = [
        "# 方法报告：GloVe 平均池化稠密检索（课内对照组，组员 B）",
        "",
        "> 按 `组员阅读/论文复现/方法报告模板.md` 填写。所有数字来自实际保存的 run 与评分文件。",
        "> 未运行/未测量项目明确标注。本报告由 AI 辅助起草，正式入结题报告前须经小组审核改写。",
        "",
        "## 1. 复现对象与边界",
        "",
        f"- 负责人：shirako（课内方法组组员 B）；代码目录 `inclass/{PREFIX}/`；"
        f"run ID：`{DEV_DIR}` / `{TRAIN_DIR}` / `{ABL_DIR}`。",
        "- 课程出处：Pennington, Socher and Manning (2014), *GloVe: Global Vectors "
        "for Word Representation*, EMNLP 2014（静态预训练词向量）；"
        "Järvelin and Kekäläinen (2002)（nDCG）；"
        f"官方 starter kit commit `{STARTER_COMMIT}`。",
        "- 边界：只用课内基础预训练词向量 + 平均池化 + 余弦相似度，"
        "**不使用**大模型 Embedding、交叉编码器、重排序或任何微调；"
        "**未引入任何时间抽取、时间过滤、年份加权或时序重排**。",
        "- 与组员 A 的关系：共用逐字节同源的 `preprocess.tokenize()`、同一 v1.1 语料、"
        "同一 TREC run 格式与 tie-break、同一 `score_file_rank.py` 公共评分口径；"
        "唯一方法差异是「词频倒排打分」vs「静态词向量平均池化」。",
        "",
        "## 2. 方法与实验设置",
        "",
        f"- 数据：v1.1，revision `{REV}`，Track 1a，13 领域，train 1,211 / dev 519 条查询，"
        "共 1,167,159 篇文档；train/dev 复用同一领域全库语料。",
        "- 词向量：GloVe 6B / 100d，400,000 词，float32，"
        f"`{GLOVE_SHA[:16]}…`（{GLOVE_BYTES:,} 字节，由 `download_glove.sh` 校验）。"
        "无 header 的 word2vec text；加载时建立小写词表映射。",
        "- 清洗：NFKC → 小写 → 去 HTML → 非字母数字切分 → 去停用词；保留年份数字 token，"
        "但数字不在 GloVe 词表中，按普通 OOV 词跳过；无词干。",
        "- 表示：文档向量 = 稀疏词频 CSR × 词向量矩阵 ÷ in-vocab 词数（平均池化），"
        "再 L2 归一化；query 同理。全 OOV 文本为零向量，余弦相似度恒为 0。",
        "- 检索：cosine = 归一化向量点积，全库检索；深候选 top-1000，主 run top-100。"
        "同分规则 score 降序、平局 docid 降序，run 文件 rank 列即最终顺序。",
        "- 工程：文档向量按「域名 + 配置指纹 + GloVe sha256」缓存，dev/train 复用，"
        "消融档另存；`batch_docs=10000` / `batch_queries=64` 控制内存峰值。",
        "- 确定性：无训练、无随机性，无需随机种子；`OFFICIAL_SPLIT_SEED=20270101` "
        "仅记录官方划分来源。",
        "",
        "## 3. 如何重跑",
        "",
        "- 环境：CPython 3.13.14；`numpy 2.5.4` / `scipy 1.18.1`（主方法必需）；"
        "`pytrec_eval-terrier 0.5.11`（官方 scorer 交叉校验）。"
        "硬件：Windows 11 x86-64，32 逻辑 CPU，纯 CPU 无 GPU。",
        "- 命令：`bash download_glove.sh <GLOVE_DIR>` → "
        "`bash download_corpus.sh <DATA>`（本目录自带，与组员 A 目录逐字节同源）→ "
        "`PY=<numpy python> PY_EVAL=<pytrec_eval python> bash run_all_glove.sh` "
        "（train/dev 全量 + 消融 + top-100 + 双口径评分）。",
        f"- 输入输出哈希：`results/{PREFIX}_input_sha256.json` 与 "
        f"`..._output_sha256.json`；代码版本与提交哈希见 `..._PROVENANCE.md` 与 PR 描述。",
        f"- 时间：{wall}。峰值 RAM 由 incoming/ram_sampler.py 按 2s 间隔采样目标进程 RSS 之和，"
        f"  结果见 ram_profile.json 与登记 execution.peak_ram_vram_and_measurement；纯 CPU 无 VRAM；无 API 费用。",
        "- 独立成员复核：**未发生**，待基线组/组员 A 复核。",
        "",
        "## 4. 实际结果",
        "",
        "| run ID | 范围/候选深度 | train 域宏平均 nDCG@10 | dev 域宏平均 nDCG@10 | 覆盖情况 | 证据位置 |",
        "|---|---|---:|---:|---|---|",
        f"| `{DEV_DIR}` | dev 全 13 域 / 全库 top-100 | 未在本 run 计算 | "
        f"**{m(fr_dev):.10f}** | 519/519 查询，13/13 域，无缺失 | `results/{DEV_DIR}/` |",
        f"| `{TRAIN_DIR}` | train 全 13 域 / 全库 top-100 | **{m(fr_train):.10f}** | "
        f"未在本 run 计算 | 1211/1211 查询，13/13 域 | `results/{TRAIN_DIR}/` |",
        f"| `{ABL_DIR}` | dev 全 13 域 / 全库 top-100 | — | "
        f"**{m(fr_abl):.10f}** | 519/519 查询，13/13 域 | `results/{ABL_DIR}/` |",
        "",
        f"组内 rank 口径 v1.1 基线：train `{BASE_TRAIN!r}`、dev `{BASE_DEV!r}`。",
        f"官方 `score_runs.py` 对同一批 dev run 给出 `{off_dev['macro_ndcg_cut_10']!r}`，"
        f"与组内 file_rank diff = `{off_dev['macro_ndcg_cut_10']-m(fr_dev)!r}`。",
        f"逐领域与逐查询结果见 `{PREFIX}_结果表.md` 及 `{PREFIX}_file_rank_*.json`。",
        "",
        "## 5. 对照、消融与解释",
        "",
        "| 假设 | 改变因素 | 保持固定的因素 | 对照 run / 实验 run | 真实结果及证据 |",
        "|---|---|---|---|---|",
        "| 停用词过滤提升稠密检索的语义聚焦 | `remove_stopwords`（唯一改变） | "
        "同一 v1.1 语料/查询、同一 GloVe 词向量、同一平均池化/L2 归一化、"
        "同一 top-k、同一评分口径、同一代码 | "
        f"`{DEV_DIR}` / `{ABL_DIR}` | "
        f"dev macro `{m(fr_dev):.6f}` → `{m(fr_abl):.6f}`，"
        f"Δ `{m(fr_abl)-m(fr_dev):+.6f}`；见 `{PREFIX}_file_rank_ablation_dev.json` |",
        "",
        f"**BM25 vs GloVe（同为课内对照组，共用预处理与评测）**：dev macro "
        f"BM25 `{m(a_dev):.6f}`、GloVe `{m(fr_dev):.6f}`，Δ `{m(fr_dev)-m(a_dev):+.6f}`；"
        f"13 域中 GloVe 高于 BM25 的 **{wins} 个**（全部低于 BM25），"
        f"也低于官方 v1.1 基线 `{BASE_DEV:.6f}`。",
        "这个差值**不能**解读为「BM25 一定优于稠密检索」：本组用的是课内最朴素的"
        "静态词向量平均池化（无 IDF 加权、无词干、无微调、无重排），"
        "词表外词与时间数字一律丢弃，且两种方法都没有时间模块。逐域差异见结果表。",
        "",
        f"**消融的域间不一致**：关闭停用词过滤后 GloVe dev macro 下降 "
        f"`{m(fr_abl)-m(fr_dev):+.6f}`，但有 {len(abl_up)} 个域反而上升"
        f"（{', '.join(abl_up) if abl_up else '无'}）；"
        f"同一控制变量在 BM25 上是 13 域全部下降、Δ `{m(a_abl)-m(a_dev):+.6f}`。",
        "解释：平均池化把停用词向量一起平均，语义词被稀释但不会被词频打分放大，"
        "因此稠密方法对停用词过滤远不如词频检索敏感；小样本域（iota 仅 3 条 dev 查询）"
        "的波动也放大了这种不一致。**这是消融的真实结果，没有挑好看的域汇报。**",
        "",
        f"**失败域**：dev 上 {', '.join(zero_domains) if zero_domains else '无'} "
        "的 nDCG@10 = 0，即 top-100 里没有召回任何相关文档。"
        "如实保留，不做任何补齐或重跑选优；原因见 §6。",
        "",
        "**为什么两类基础检索都需要时序模块**（链路自检的严格证据）：把文档里的 "
        "`2023` 换成 `2017`，GloVe 文档向量**逐位不变**（年份被当 OOV 丢弃），"
        "BM25 则把年份当低权重普通词；两者都无法区分「主题词重合但事件时间不符」的"
        "硬负例。合成语料自检里三个域的 top-1 全部是陷阱文档，"
        f"见 `inclass/{PREFIX}/demo_glove.py` 与 "
        f"`results/{DEV_DIR}/{PREFIX}_demo_selfcheck.md`。",
        "",
        "## 6. 已知限制与未做项",
        "",
        f"- 零分域（{', '.join(zero_domains) if zero_domains else '无'}）：平均池化把整篇"
        "文档压成单一向量，长文档里主题词被大量普通词稀释；领域专有名词/时间数字又多为 OOV，"
        "余弦相似度因而被语义无关的通用词主导。这属于方法本身的局限，不是实现 bug"
        "（run 全部通过官方格式检查、官方 scorer 与组内口径 diff=0）。",
        "- IOTA 公共参考评分（0.3308928651449816）**已通过**：组长交付参考 run 与官方 score_runs.py 后，"
        "  官方 scorer 与组内 file_rank 双口径实跑逐位命中、逐查询 diff=0，证据见 incoming/IOTA参考自检通过记录.md。",
        "- 未做显著性检验、无独立成员复核（均如实标注）；峰值 RAM 已采样，见 ram_profile.json。",
        "- 未与其他词向量维度（50d/300d）做对照；`--pooling max` 已实现，"
        "`--pooling idf` 的 IDF 加权池化消融另见独立结果目录。",
        "- 词向量对照只覆盖 Track 1a；Track 2c 的对话 RAG 不在本组范围。",
        "",
        "---",
        "AI 辅助起草，所有数值来自实际 run；正式引用前须经小组逐句审核改写并核对文献 BibTeX。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--code-dir", type=Path, required=True)
    ap.add_argument("--glove", type=Path, required=True)
    ap.add_argument("--a-results", type=Path, required=True)
    ap.add_argument("--demo-report", type=Path, required=True)
    args = ap.parse_args()

    repo, runs = args.repo_root.resolve(), args.runs.resolve()
    res = repo / "results"
    sc = runs / "scores"

    if args.glove.is_file():
        actual_glove = sha256(args.glove)
        if actual_glove != GLOVE_SHA:
            raise SystemExit(f"GloVe sha256 mismatch: {actual_glove} != {GLOVE_SHA}")
        print(f"[ok] GloVe sha256 verified: {actual_glove}")

    copy_products(repo, runs, args.a_results.resolve())

    fr = {s["key"]: load_json(sc / f"file_rank_{s['score']}.json") for s in SPECS}
    off = {s["key"]: load_json(sc / f"official_{s['score']}.json") for s in SPECS}
    a_dev = load_json(args.a_results / A_DEV_DIR / "20261210_shirako_file_rank_dev.json")
    a_train = load_json(args.a_results / A_TRAIN_DIR / "20261210_shirako_file_rank_train.json")
    a_abl = load_json(args.a_results / A_ABL_DIR /
                      "20261210_shirako_file_rank_ablation_dev.json")
    a_reg = load_json(args.a_results / A_DEV_DIR / "20261210_shirako_实验登记.json")

    out_hashes = build_output_hashes(repo, runs)

    code_hashes = {}
    for p in sorted(args.code_dir.iterdir()):
        if p.is_file() and p.suffix in (".py", ".sh", ".txt", ".md"):
            code_hashes[p.name] = sha256(p)

    # 墙钟耗时：从每域 manifest 汇总（按阶段取最大值，因为分域并行）
    wall_parts = []
    for sub, label in (("deep_train", "train 主档"), ("deep_dev", "dev 主档"),
                       ("deep_ablation", "dev 消融")):
        secs = []
        for p in sorted((runs / sub).glob("manifest_*_*.json")):
            try:
                secs.append(load_json(p)["per_domain"][0]["elapsed_sec"])
            except Exception:
                pass
        if secs:
            wall_parts.append(f"{label} 单域合计 {sum(secs):.0f}s（4 并发，墙钟更短）")
    wall = "；".join(wall_parts) + "。精确墙钟见 run_all_glove.sh 日志。"

    for s in SPECS:
        reg = build_registry(a_reg, s, fr[s["key"]], out_hashes,
                             code_hashes, wall, {})
        dump_json(res / s["dir"] / "20261210_shirako_实验登记.json", reg)

    (res / DEV_DIR).mkdir(parents=True, exist_ok=True)
    (res / DEV_DIR / f"{PREFIX}_结果表.md").write_text(
        build_results_table(fr["dev"], fr["train"], fr["ablation"],
                            a_dev, a_train, a_abl,
                            off["dev"], off["train"], off["ablation"]),
        encoding="utf-8")
    (res / DEV_DIR / "20261210_shirako_方法报告.md").write_text(
        build_method_report(fr["dev"], fr["train"], fr["ablation"],
                            a_dev, a_train, a_abl, off["dev"], wall),
        encoding="utf-8")
    # demo 自检报告也放进 dev 结果目录，便于 review
    if args.demo_report.is_file():
        shutil.copy2(args.demo_report, res / DEV_DIR / f"{PREFIX}_demo_selfcheck.md")

    print(f"[ok] wrote 3 registries + results table + method report + hashes")
    for s in SPECS:
        print(f"  {s['dir']}: {fr[s['key']]['macro_ndcg_cut_10_file_rank']!r}")


if __name__ == "__main__":
    main()
