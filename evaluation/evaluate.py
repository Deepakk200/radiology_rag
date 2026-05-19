"""
evaluation: ROUGE, BERTScore, ClinicalBERT, faithfulness.
Uses data/test_set.csv (never seen by index).
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import mlflow
from bert_score import score as bert_score_fn
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer

import config
from orchestrator.pipeline import Pipeline


def run_evaluation(test_csv=None, n_samples=200):
    test_csv = test_csv or config.TEST_CSV
    df = pd.read_csv(test_csv)
    print(f"Test set loaded: {len(df)} cases")
    print("NOTE: Test set is SEPARATE from index (no leakage)")

    df = df.head(n_samples)
    pipe = Pipeline()

    rouge = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    clinical_bert = SentenceTransformer(config.CLINICALBERT_MODEL)

    results = []
    failed = 0

    mlflow.set_tracking_uri(config.MLFLOW_DIR)
    mlflow.set_experiment("radiology_rag_evaluation")

    with mlflow.start_run(run_name="evaluation"):
        mlflow.log_param("n_samples", n_samples)
        mlflow.log_param("test_csv", test_csv)
        mlflow.log_param("agent1_model", getattr(config, "BIOVIL_MODEL", "N/A"))
        mlflow.log_param("agent2_model", config.TEXT_MODEL)

        for i, row in df.iterrows():
            mlflow.end_run()  # ensure no stale run is active

            img_id = str(row.get("image_id", ""))
            img_path = os.path.join(
                config.IMAGES_DIR, f"{img_id}.png"
            )
            img_path = img_path if os.path.exists(img_path) else None
            report_txt = (
                str(row["report_text"])
                if "report_text" in df.columns and pd.notna(row.get("report_text"))
                else None
            )
            gold = str(row.get("impression", ""))

            try:
                t0 = time.time()
                out = pipe.run(image_path=img_path, report_text=report_txt)
                elapsed = round(time.time() - t0, 2)
                pred = out.summary

                r_scores = rouge.score(gold, pred)
                r1 = round(r_scores["rouge1"].fmeasure, 4)
                rL = round(r_scores["rougeL"].fmeasure, 4)

                embs = clinical_bert.encode([pred, gold])
                clin_sim = round(
                    float(
                        np.dot(embs[0], embs[1])
                        / (
                            np.linalg.norm(embs[0])
                            * np.linalg.norm(embs[1])
                            + 1e-8
                        )
                    ),
                    4,
                )
                faithful = out.is_faithful
                faith_score = (
                    out.faithfulness.combined_score
                    if out.faithfulness
                    else 0.0
                )

                results.append(
                    {
                        "run_id": out.run_id,
                        "rouge1": r1,
                        "rougeL": rL,
                        "clinical_bert_sim": clin_sim,
                        "faithful": faithful,
                        "faith_score": round(faith_score, 4),
                        "time_taken": elapsed,
                        "num_entities": (
                            len(out.knowledge.extracted_entities)
                            if out.knowledge
                            else 0
                        ),
                        "prediction": pred,
                        "reference": gold,
                    }
                )
            except Exception as e:
                print(f"  Case {i} failed: {e}")
                failed += 1

            if (len(results) + failed) % 10 == 0 and results:
                n = len(results)
                print(
                    f"  {len(results)+failed}/{n_samples} | "
                    f"R1:{sum(r['rouge1'] for r in results)/n:.3f} | "
                    f"RL:{sum(r['rougeL'] for r in results)/n:.3f} | "
                    f"ClinBERT:{sum(r['clinical_bert_sim'] for r in results)/n:.3f}"
                )

        # Compute BERTScore on all predictions at once
        all_preds = [r['prediction'] for r in results
                     if 'prediction' in r and r['prediction']
                     != 'GENERATION_FAILED']
        all_refs  = [r['reference']  for r in results
                     if 'prediction' in r and r['prediction']
                     != 'GENERATION_FAILED']

        bert_f1 = 0.0
        bert_p  = 0.0
        bert_r  = 0.0

        if all_preds and all_refs:
            print('Computing BERTScore...')
            P, R, F1 = bert_score_fn(
                all_preds,
                all_refs,
                lang='en',
                model_type='distilbert-base-uncased',
                verbose=False,
                batch_size=16
            )
            bert_f1 = round(float(F1.mean()), 4)
            bert_p  = round(float(P.mean()),  4)
            bert_r  = round(float(R.mean()),  4)

        n = max(len(results), 1)
        avg = lambda k: round(sum(r[k] for r in results) / n, 4)
        summary = {
            "rouge1": avg("rouge1"),
            "rougeL": avg("rougeL"),
            "clinical_bert": avg("clinical_bert_sim"),
            "faithfulness": avg("faith_score"),
            "faithful_pct": round(
                sum(r["faithful"] for r in results) / n, 4
            ),
            "avg_time_sec": avg("time_taken"),
            "avg_entities": avg("num_entities"),
            "failed_cases": failed,
            "total_evaluated": len(results),
        }
        summary['bertscore_precision'] = bert_p
        summary['bertscore_recall']    = bert_r
        summary['bertscore_f1']        = bert_f1

        print("\n" + "-" * 50)
        print("  METRIC                    SCORE")
        print(f"  ROUGE-1                   {summary['rouge1']}")
        print(f"  ROUGE-L                   {summary['rougeL']}")
        print(
            f"  ClinicalBERT Similarity   {summary['clinical_bert']}"
        )
        print(f'  BERTScore Precision       {bert_p}')
        print(f'  BERTScore Recall          {bert_r}')
        print(f'  BERTScore F1              {bert_f1}')
        print(f"  Faithfulness Score        {summary['faithfulness']}")
        print(
            f"  Faithful Cases (%)        {summary['faithful_pct']:.1%}"
        )
        print(f"  Avg time/case             {summary['avg_time_sec']}s")
        print(f"  Avg entities extracted    {summary['avg_entities']}")
        print(f"  Failed cases              {failed}")
        print("-" * 50)

        for k, v in summary.items():
            if isinstance(v, (int, float)):
                mlflow.log_metric(k, v)
        mlflow.log_metric('bertscore_f1', bert_f1)
        mlflow.log_metric('bertscore_p',  bert_p)
        mlflow.log_metric('bertscore_r',  bert_r)

        os.makedirs("evaluation/results", exist_ok=True)
        with open("evaluation/results/scores.json", "w") as f:
            json.dump(results, f, indent=2)
        with open("evaluation/results/summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        mlflow.log_artifact("evaluation/results/summary.json")
        print("Saved evaluation/results/scores.json")
        print("Saved evaluation/results/summary.json")
        print(f"MLflow run saved to: {config.MLFLOW_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--csv", type=str, default=None)
    args = parser.parse_args()
    run_evaluation(test_csv=args.csv, n_samples=args.samples)