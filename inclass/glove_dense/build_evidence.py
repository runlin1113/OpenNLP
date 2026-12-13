#!/usr/bin/env python3
"""生成可复现证据清单和两份实验登记 JSON。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = Path("/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1d5b-c83e387a4000/data/reteco")
GLOVE = Path("/root/.codebuddy/artifact/2f8a7d30-9c21-4f0b-1d5b-c83e387a4000/models/glove100/glove.6B.100d.txt.gz")
RUNS = {
    "mean": REPO / "results/20261205_memberB_glove100_mean",
    "idf_weighted": REPO / "results/20261205_memberB_glove100_idf_weighted",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_tree(root: Path, patterns: tuple[str, ...] = ("*",)) -> dict[str, str]:
    out = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and any(path.match(pattern) for pattern in patterns):
            out[str(path.relative_to(root))] = sha256(path)
    return out


def main():
    template = json.loads((REPO / "组员阅读/论文复现/实验登记模板.json").read_text(encoding="utf-8"))
    input_files = {}
    for path in sorted(DATA.rglob("*")):
        if path.is_file() and ".cache" not in path.parts:
            input_files[str(path.relative_to(DATA))] = sha256(path)
    code_files = hash_tree(REPO / "inclass/glove_dense")
    glove_hash = sha256(GLOVE)
    outputs = {}
    registrations = {}
    for name, run_root in RUNS.items():
        score = json.loads((run_root / "score/score_summary.json").read_text(encoding="utf-8"))
        retrieval = json.loads((run_root / "retrieval_summary.json").read_text(encoding="utf-8"))
        outputs[name] = {
            "run": hash_tree(run_root / "trec"),
            "score": hash_tree(run_root / "score"),
            "retrieval_summary": sha256(run_root / "retrieval_summary.json"),
        }
        item = json.loads(json.dumps(template))
        item["template_only"] = False
        item["run_id"] = f"20261205_memberB_glove100_{name}"
        item["owner"] = "jiangqianhua"
        item["method"] = f"GloVe 6B.100d average pooling + cosine ({'mean' if name == 'mean' else 'IDF-weighted mean'})"
        item["reproduction_scope_and_changes"] = (
            "课内词向量检索实现；完整13领域train/dev全库检索。非论文复现；未加入任何时间抽取、改写或重排序模块。"
            + ("主方法：等权平均池化。" if name == "mean" else "受控消融：仅将平均池化改为IDF加权的词项平均；其余设置与主方法完全相同。")
        )
        item["paper_or_course_reference"] = (
            "Pennington, Socher, Manning. GloVe: Global Vectors for Word Representation. EMNLP 2014, D14-1162. "
            "课程出处：NLP课堂词向量/分布式表示；词语义相似度。"
        )
        item["dataset"] = {
            "repo_id": "DataScience-UIBK/RETECO-SemEval2027",
            "revision": "c21e10ba8aa60eaa201f60fc4604364469c5ec17",
            "version": "1.1",
            "track": "1a",
            "domains": sorted(retrieval["domains"]),
            "splits": ["train", "dev"],
            "input_sha256": input_files,
        }
        item["retrieval"] = {
            "full_corpus_or_fixed_candidates": "full domain corpus; top-100 saved",
            "inference_inputs_and_preprocessing": retrieval["preprocessing"],
            "candidate_source_depth_sha256": None,
            "parameters": {
                "dim": 100, "pooling": name, "similarity": "cosine", "topk": 100,
                "tie_break": retrieval["tie_break"], "run_score": retrieval["run_score"],
            },
            "tie_break_rule": retrieval["tie_break"],
        }
        item["model"] = {
            "checkpoint_revision": "SLU-CSCI4750/glove.6B.100d.txt@1947a5a81ebbd83f2c831b58f308d1f11d6c6954",
            "dtype_quantization": "float32",
            "length_batch_pooling_normalization": "no truncation; L2-normalized document and query vectors; mean pooling over known tokens",
            "prompt_and_sha256": None,
        }
        item["training_and_selection"] = {
            "supervision": "none; fixed pre-trained embeddings",
            "train_internal_validation": "none; no train-based parameter search",
            "search_budget": "none",
            "dev_usage": "final evaluation only; no parameter selection on dev",
            "deterministic": True,
            "seed_if_random": 0,
        }
        item["provenance"] = {
            "upstream_commit": "local retrieval code under inclass/glove_dense; no upstream paper implementation",
            "local_commit_and_changes": "uncommitted local branch when run; see evidence manifest for code hashes",
            "source_sha256": {"glove.6B.100d.txt.gz": glove_hash},
            "environment_lock": "inclass/glove_dense/requirements.txt",
            "hardware": "Linux; AMD EPYC 9K65, 32 vCPU; 123 GiB RAM; BLAS threads=8",
        }
        item["execution"] = {
            "run_command": (
                "OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 python3.11 inclass/glove_dense/retrieve.py "
                f"--data-root <DATA> --glove <GLOVE> --output results/{run_root.name} --pooling {name} && "
                f"python3.11 inclass/glove_dense/score.py --data-root <DATA> --run-root results/{run_root.name} "
                f"--output results/{run_root.name}/score"
            ),
            "public_scoring_command": "pytrec_eval via inclass/glove_dense/score.py (local implementation of team file-rank protocol)",
            "wall_seconds_and_scope": {
                "retrieval_total": retrieval["wall_seconds"],
                "per_domain": {domain: value["wall_seconds"] for domain, value in retrieval["domains"].items()},
            },
            "peak_ram_vram_and_measurement": "not measured; CPU-only",
            "api_usage_and_cost": "none",
        }
        item["outputs"] = {
            "trec_directory": f"results/{run_root.name}/trec",
            "score_directory": f"results/{run_root.name}/score",
            "logs_directory": f"results/{run_root.name}/run.log",
            "output_sha256": outputs[name],
            "ablation_parent_run": "20261205_memberB_glove100_mean" if name == "idf_weighted" else None,
        }
        item["comparison"] = {
            "primary_metric": "macro.macro_ndcg@10",
            "protocol": "file_rank_then_strict_decreasing_scores; equal_mean_of_domain_query_means",
            "full_domain_baseline_train": 0.10753829133663956,
            "full_domain_baseline_dev": 0.11467358125694496,
            "this_run_train": score["train"]["macro_ndcg@10"],
            "this_run_dev": score["dev"]["macro_ndcg@10"],
            "delta_dev_vs_bm25": score["dev"]["macro_ndcg@10"] - 0.11467358125694496,
        }
        registrations[name] = item
        (run_root / "experiment_registration.json").write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
    evidence = {
        "date": "2026-12-05",
        "owner": "jiangqianhua",
        "repo": "https://github.com/runlin1113/OpenNLP",
        "branch": "feat/inclass-memberb-glove100",
        "dataset": {"repo_id": "DataScience-UIBK/RETECO-SemEval2027", "revision": "c21e10ba8aa60eaa201f60fc4604364469c5ec17", "files": input_files},
        "model": {"repo_id": "SLU-CSCI4750/glove.6B.100d.txt", "revision": "1947a5a81ebbd83f2c831b58f308d1f11d6c6954", "sha256": glove_hash},
        "code_sha256": code_files,
        "outputs": outputs,
        "python": "3.11.1",
        "numpy": "2.3.5",
        "pytrec_eval": "0.5 local build with trec_eval v9.0.8",
    }
    (REPO / "results/20261205_memberB_glove100_evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: {"train": registrations[k]["comparison"]["this_run_train"], "dev": registrations[k]["comparison"]["this_run_dev"]} for k in registrations}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
