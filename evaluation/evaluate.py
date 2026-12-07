"""
evaluation: ROUGE, BERTScore, ClinicalBERT similarity, NLI evidence support.

Each run writes to evaluation/results/eval_<UTC timestamp>/:
    run_config.json  models, thresholds, seeds, split info, integrity report, versions
    scores.jsonl     one line per scored case (appended as it goes)
    failures.jsonl   one line per failed case: category, stage, error
    summary.json     aggregate metrics + failure counts
Earlier results (evaluation/results/scores.json, summary.json) are never touched.

The run refuses to start if the retrieval index and the test set share
images or studies, or if an index no longer matches index_set.csv.

Run: python -m evaluation.evaluate --samples 200
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import mlflow
from bert_score import score as bert_score_fn
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer

import config
from evaluation.failures import (
    DATA_LOADING_ERROR,
    METRIC_CALCULATION_ERROR,
    append_jsonl,
    classify_completed,
    classify_exception,
    failure_record,
    summarize_failures,
)
from orchestrator.pipeline import Pipeline
from shared.split_integrity import check_index_test_integrity

ROUGE_TYPES = ["rouge1", "rougeL"]
BERTSCORE_MODEL = "distilbert-base-uncased"

METRIC_DEFINITIONS = {
    "rouge1/rougeL": "word / in-order word overlap with the reference impression (F, stemmed)",
    "bertscore": f"token-embedding overlap with the reference ({BERTSCORE_MODEL}, no baseline rescaling)",
    "clinical_bert": "ClinicalBERT mean-pooled cosine, prediction vs reference; compressed high range, compare relatively",
    "faithfulness_support_rate": "mean fraction of impression sentences entailed (NLI) by >=1 retrieved report; "
                                 "evidence support, NOT accuracy vs the reference",
    "faithful_case_fraction": "fraction of completed cases with no contradicted sentence and support_rate >= "
                              "FAITHFULNESS_MIN_SUPPORT",
    "contradiction_rate": "mean fraction of impression sentences contradicted by retrieved evidence and not supported",
    "evidence_similarity": "ClinicalBERT cosine, prediction vs retrieved reports; similarity, NOT support",
}


def _cosine(a, b) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def _text_or_none(value):
    """CSV cell -> stripped string, or None for NaN/empty (str(NaN) would be 'nan')."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    value = str(value).strip()
    return value or None


def input_mode(has_image: bool, has_text: bool) -> str:
    return {
        (True, True): "image+text",
        (True, False): "image_only",
        (False, True): "text_only",
    }.get((has_image, has_text), "none")


def run_case(pipe, i, row, rouge, clinical_bert):
    """Run and score one case. Returns ("ok", score_row) or ("failed", failure_record)."""
    img_id = str(row.get("image_id", ""))
    img_path = os.path.join(config.IMAGES_DIR, f"{img_id}.png")
    img_path = img_path if os.path.exists(img_path) else None
    report_txt = _text_or_none(row.get("report_text"))
    gold = _text_or_none(row.get("impression"))
    study = row.get("uid")
    case = {
        "case_index": int(i),
        "image_id": img_id,
        "study_id": int(study) if pd.notna(study) else None,
        "input_mode": input_mode(bool(img_path), bool(report_txt)),
    }

    if not img_path and not report_txt:
        return "failed", failure_record(
            case, DATA_LOADING_ERROR, "data_loading",
            ValueError("no image file on disk and no report text"),
        )
    if not gold:
        return "failed", failure_record(
            case, DATA_LOADING_ERROR, "data_loading",
            ValueError("empty reference impression; case cannot be scored"),
        )

    try:
        t0 = time.time()
        out = pipe.run(image_path=img_path, report_text=report_txt)
        elapsed = round(time.time() - t0, 2)
    except Exception as e:
        stage = (getattr(e, "pipeline_stage", None)
                 or getattr(pipe, "last_stage", None) or "unknown")
        return "failed", failure_record(case, classify_exception(e, stage), stage, e)

    unusable = classify_completed(out)
    if unusable:
        category, stage = unusable
        so = out.structured_output or {}  # Agent 4 reports LLM errors here without raising
        return "failed", failure_record(
            case, category, stage, pipeline_run_id=out.run_id,
            error_type=so.get("error_type"), message=so.get("error"),
        )

    try:
        pred = out.summary
        r = rouge.score(gold, pred)
        embs = clinical_bert.encode([pred, gold])
        faith = out.faithfulness
        return "ok", {
            **case,
            "run_id": out.run_id,
            "rouge1": round(r["rouge1"].fmeasure, 4),
            "rougeL": round(r["rougeL"].fmeasure, 4),
            "clinical_bert_sim": round(_cosine(embs[0], embs[1]), 4),
            "faithfulness_status": faith.status,
            "faithful": bool(faith.is_faithful),
            "faith_support_rate": faith.support_rate,
            "contradiction_rate": faith.contradiction_rate,
            "evidence_similarity": faith.evidence_similarity,
            "visual_evidence": out.visual is not None,
            "text_evidence": out.text is not None,
            "time_taken": elapsed,
            "num_entities": len(out.knowledge.extracted_entities) if out.knowledge else 0,
            "prediction": pred,
            "reference": gold,
        }
    except Exception as e:
        return "failed", failure_record(
            case, METRIC_CALCULATION_ERROR, "metrics", e, out.run_id
        )


def _git(*args):
    try:
        return subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=10
        ).stdout.strip()
    except Exception:
        return None


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _versions(*packages) -> dict:
    out = {}
    for p in packages:
        try:
            out[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            out[p] = None
    return out


def build_run_config(eval_id, test_csv, n_samples, n_rows, integrity) -> dict:
    split_info = None
    if os.path.exists(config.SPLIT_INFO_JSON):
        with open(config.SPLIT_INFO_JSON) as f:
            split_info = json.load(f)
    return {
        "eval_id": eval_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_uncommitted_changes": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "test_csv": test_csv,
        "test_csv_sha256": _sha256(test_csv),
        "n_samples_requested": n_samples,
        "n_rows_evaluated": n_rows,
        "seed": config.SEED,
        "models": {
            "visual": config.BIOVIL_MODEL,
            "text": config.TEXT_MODEL,
            "reranker": config.RERANKER_MODEL,
            "knowledge_embedder": config.SAPBERT_MODEL,
            "scispacy": config.SCISPACY_MODEL,
            "llm_primary": config.GROQ_MODEL_PRIMARY,
            "llm_fallback": config.GROQ_MODEL_FALLBACK,
            "nli": config.NLI_MODEL,
            "clinical_bert": config.CLINICALBERT_MODEL,
        },
        "generation": {
            "temperature": config.GROQ_TEMPERATURE,
            "max_tokens": config.GROQ_MAX_TOKENS,
            "seed": config.GROQ_SEED,
        },
        "retrieval": {
            "top_k_visual": config.TOP_K_VISUAL,
            "top_k_text_initial": config.TOP_K_TEXT_INITIAL,
            "top_k_text_reranked": config.TOP_K_TEXT_RERANKED,
            "top_k_knowledge": config.TOP_K_KNOWLEDGE,
        },
        "metrics": {
            "rouge_types": ROUGE_TYPES,
            "rouge_use_stemmer": True,
            "bertscore_model": BERTSCORE_MODEL,
            "bertscore_rescale_with_baseline": False,
            "nli_support_threshold": config.NLI_SUPPORT_THRESHOLD,
            "nli_contradiction_threshold": config.NLI_CONTRADICTION_THRESHOLD,
            "faithfulness_min_support": config.FAITHFULNESS_MIN_SUPPORT,
            "definitions": METRIC_DEFINITIONS,
        },
        "split_info": split_info,
        "data_integrity": integrity,
        "library_versions": _versions(
            "torch", "transformers", "sentence-transformers", "faiss-cpu",
            "open_clip_torch", "langchain-groq", "langchain-core", "scispacy",
            "bert-score", "rouge-score", "mlflow", "pandas", "numpy", "scikit-learn",
        ),
    }


def summarize(results, failures, n_attempted, bert) -> dict:
    def mean(key):
        return round(float(np.mean([r[key] for r in results])), 4) if results else None

    fs = summarize_failures(failures)
    return {
        "attempted_cases": n_attempted,
        "completed_cases": len(results),
        "failed_cases": len(failures),
        "abstained_cases": fs["abstained"],
        "error_cases": fs["errors"],
        "failures_by_category": fs["by_category"],
        "rouge1": mean("rouge1"),
        "rougeL": mean("rougeL"),
        "clinical_bert": mean("clinical_bert_sim"),
        **bert,
        "faithfulness_support_rate": mean("faith_support_rate"),
        "faithful_case_fraction": mean("faithful"),
        "contradiction_rate": mean("contradiction_rate"),
        "evidence_similarity": mean("evidence_similarity"),
        "avg_time_sec": mean("time_taken"),
        "avg_entities": mean("num_entities"),
    }


def _bertscore(results) -> dict:
    if not results:
        return {"bertscore_precision": None, "bertscore_recall": None, "bertscore_f1": None}
    try:
        print("Computing BERTScore...")
        P, R, F1 = bert_score_fn(
            [r["prediction"] for r in results],
            [r["reference"] for r in results],
            lang="en", model_type=BERTSCORE_MODEL, verbose=False, batch_size=16,
        )
        return {
            "bertscore_precision": round(float(P.mean()), 4),
            "bertscore_recall": round(float(R.mean()), 4),
            "bertscore_f1": round(float(F1.mean()), 4),
        }
    except Exception as e:
        print(f"BERTScore failed: {type(e).__name__}: {e}")
        return {"bertscore_precision": None, "bertscore_recall": None,
                "bertscore_f1": None, "bertscore_error": str(e)[:300]}


def run_evaluation(test_csv=None, n_samples=200):
    test_csv = test_csv or config.TEST_CSV

    # ── 1. Data integrity: refuse to evaluate on a leaky or stale setup ──── #
    integrity = check_index_test_integrity(
        config.INDEX_CSV, test_csv, config.IMG_PATHS_NPY,
        config.TXT_REPORTS_NPY, config.INDIANA_PROJ_CSV,
    )
    print("Data integrity:", {k: integrity[k] for k in (
        "indexed_images", "indexed_studies", "eval_images", "eval_studies",
        "image_overlap", "study_overlap")})
    if integrity["violations"]:
        raise RuntimeError(
            "Data integrity check failed:\n  - " + "\n  - ".join(integrity["violations"])
        )

    df = pd.read_csv(test_csv).head(n_samples)
    print(f"Evaluating {len(df)} cases from {test_csv}")

    # ── 2. Pipeline: refuse to evaluate a silently degraded pipeline ─────── #
    pipe = Pipeline()
    missing = [n for n in ("a1", "a2", "a3", "a4") if getattr(pipe, n, None) is None]
    if missing:
        raise RuntimeError(f"Pipeline components failed to load: {missing}")

    # ── 3. Per-run output directory + config ─────────────────────────────── #
    eval_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = os.path.join("evaluation", "results", f"eval_{eval_id}")
    os.makedirs(out_dir)  # no exist_ok: never overwrite an earlier run
    run_config = build_run_config(eval_id, test_csv, n_samples, len(df), integrity)
    with open(os.path.join(out_dir, "run_config.json"), "w") as f:
        json.dump(run_config, f, indent=2)
    scores_path = os.path.join(out_dir, "scores.jsonl")
    failures_path = os.path.join(out_dir, "failures.jsonl")

    rouge = rouge_scorer.RougeScorer(ROUGE_TYPES, use_stemmer=True)
    clinical_bert = SentenceTransformer(config.CLINICALBERT_MODEL)

    # ── 4. Cases ──────────────────────────────────────────────────────────── #
    results, failures = [], []
    for i, row in df.iterrows():
        status, rec = run_case(pipe, i, row, rouge, clinical_bert)
        if status == "ok":
            results.append(rec)
            append_jsonl(scores_path, rec)
        else:
            failures.append(rec)
            append_jsonl(failures_path, rec)
            print(f"  Case {i} FAILED [{rec['category']} @ {rec['stage']}] "
                  f"{rec['error_type'] or ''}: {rec['error_message'] or ''}")

        done = len(results) + len(failures)
        if done % 10 == 0 and results:
            print(f"  {done}/{len(df)} | ok={len(results)} failed={len(failures)} | "
                  f"R1:{np.mean([r['rouge1'] for r in results]):.3f} | "
                  f"Support:{np.mean([r['faith_support_rate'] for r in results]):.3f}")

    # ── 5. Aggregate ─────────────────────────────────────────────────────── #
    summary = summarize(results, failures, len(df), _bertscore(results))
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "-" * 60)
    for k, v in summary.items():
        print(f"  {k:<28} {v}")
    print("-" * 60)

    # ── 6. MLflow: one run holding params, metrics and artifacts ─────────── #
    # (The old code called mlflow.end_run() inside the loop, which closed the
    # evaluation run: params and metrics ended up in different runs.)
    mlflow.set_tracking_uri(config.MLFLOW_DIR)
    mlflow.set_experiment("radiology_rag_evaluation")
    with mlflow.start_run(run_name=f"evaluation_{eval_id}"):
        mlflow.log_params({
            "eval_id": eval_id,
            "n_samples": n_samples,
            "test_csv": test_csv,
            "seed": config.SEED,
            "agent1_model": config.BIOVIL_MODEL,
            "agent2_model": config.TEXT_MODEL,
            "agent4_model": config.GROQ_MODEL_PRIMARY,
            "nli_model": config.NLI_MODEL,
            "bertscore_model": BERTSCORE_MODEL,
            "faithfulness_min_support": config.FAITHFULNESS_MIN_SUPPORT,
        })
        for k, v in summary.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                mlflow.log_metric(k, v)
        for cat, count in summary["failures_by_category"].items():
            mlflow.log_metric(f"failures_{cat}", count)
        mlflow.log_artifacts(out_dir)

    print(f"Results: {out_dir}")
    print(f"MLflow run saved to: {config.MLFLOW_DIR}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--csv", type=str, default=None)
    args = parser.parse_args()
    run_evaluation(test_csv=args.csv, n_samples=args.samples)
