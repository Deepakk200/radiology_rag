"""
Faithfulness checker - combined NLI + entity overlap.
Import from config and shared.data_format.
"""
import numpy as np

import config
from shared.data_format import FaithfulnessResult


class FaithfulnessChecker:
    def __init__(self):
        from transformers import pipeline
        from sentence_transformers import SentenceTransformer
        import torch

        device = 0 if torch.cuda.is_available() else -1
        self.nli = pipeline(
            "text-classification",
            model=config.NLI_MODEL,
            device=device,
        )
        self.clinical_bert = SentenceTransformer(config.CLINICALBERT_MODEL)
        print("Faithfulness checker ready (NLI + ClinicalBERT).")

    def _nli_check(self, hypothesis: str, premise: str) -> dict:
        """Run NLI on a single hypothesis vs premise."""
        inp = f"{premise[:400]} [SEP] {hypothesis[:200]}"
        res = self.nli(inp, truncation=True, max_length=512)
        return {"label": res[0]["label"], "score": round(res[0]["score"], 4)}

    def _entity_overlap(self, summary: str, evidence: str) -> float:
        """Cosine similarity between summary and evidence using ClinicalBERT."""
        embs = self.clinical_bert.encode([summary, evidence])
        cos_sim = float(
            np.dot(embs[0], embs[1])
            / (np.linalg.norm(embs[0]) * np.linalg.norm(embs[1]) + 1e-8)
        )
        return round(cos_sim, 4)

    def check(self, summary: str, evidence: str) -> FaithfulnessResult:
        """Combined NLI + entity overlap check."""
        overall_nli = self._nli_check(summary, evidence)

        sentences = [
            s.strip() for s in summary.split(".") if len(s.strip()) > 10
        ]
        sentence_results = []
        flagged = []
        for sent in sentences:
            res = self._nli_check(sent, evidence)
            is_ok = res["label"] != "CONTRADICTION"
            sentence_results.append(
                {
                    "sentence": sent,
                    "is_faithful": is_ok,
                    "label": res["label"],
                    "score": res["score"],
                }
            )
            if not is_ok:
                flagged.append(sent)

        entity_score = self._entity_overlap(summary, evidence)

        nli_numeric = (
            overall_nli["score"]
            if overall_nli["label"] != "CONTRADICTION"
            else (1 - overall_nli["score"])
        )
        combined = round(0.6 * nli_numeric + 0.4 * entity_score, 4)
        is_faithful = (
            overall_nli["label"] != "CONTRADICTION" and combined > 0.5
        )

        return FaithfulnessResult(
            is_faithful=is_faithful,
            nli_label=overall_nli["label"],
            nli_score=overall_nli["score"],
            entity_overlap_score=entity_score,
            combined_score=combined,
            sentence_results=sentence_results,
            flagged_sentences=flagged,
        )


if __name__ == "__main__":
    checker = FaithfulnessChecker()
    evidence = (
        "The lungs are clear. No pleural effusion. "
        "Heart size normal. No acute cardiopulmonary findings."
    )
    faithful_summary = (
        "No acute cardiopulmonary abnormality. "
        "Lungs are clear without effusion."
    )
    unfaithful_summary = (
        "Large pleural effusion and pneumonia present. "
        "Cardiomegaly identified."
    )
    print("--- Faithful example ---")
    r1 = checker.check(faithful_summary, evidence)
    print(f"is_faithful: {r1.is_faithful}")
    print(f"nli_label: {r1.nli_label}, nli_score: {r1.nli_score}")
    print(f"entity_overlap: {r1.entity_overlap_score}")
    print(f"combined: {r1.combined_score}")
    print("--- Unfaithful example ---")
    r2 = checker.check(unfaithful_summary, evidence)
    print(f"is_faithful: {r2.is_faithful}")
    print(f"nli_label: {r2.nli_label}, nli_score: {r2.nli_score}")
    print(f"entity_overlap: {r2.entity_overlap_score}")
    print(f"combined: {r2.combined_score}")
