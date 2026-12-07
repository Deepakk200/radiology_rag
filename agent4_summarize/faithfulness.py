"""
Faithfulness checker - sentence-level NLI support against retrieved reports.

What it measures: is each impression sentence ENTAILED by at least one of the
retrieved reports that were shown to the LLM? This is evidence support, not
agreement with the reference impression and not diagnostic accuracy.

Fixes vs. the previous version (all verified against saved runs):
  - Premise/hypothesis were concatenated with a literal "[SEP]" string. The
    NLI model is RoBERTa-based, so "[SEP]" was read as plain text and the
    pair was never separated. Pairs are now passed as real sentence pairs.
  - Labels were compared to "CONTRADICTION" but the model emits lowercase,
    so contradictions were never flagged. Labels are now normalised from the
    model config at load time and validated.
  - The top-label confidence was used as support ("neutral 0.9" counted as
    0.9 support) and blended with an embedding cosine. Support now uses
    P(entailment) only; the cosine is reported separately as similarity.
  - Empty predictions / empty evidence now score 0 and are never faithful.
"""
import re
from typing import Dict, List, Sequence, Tuple, Union

import numpy as np

import config
from shared.data_format import FaithfulnessResult

NLI_LABELS = {"entailment", "neutral", "contradiction"}

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def normalize_nli_labels(id2label: Dict) -> List[str]:
    """Model id2label -> lowercase labels in class-index order; reject anything unexpected."""
    labels = [str(id2label[k]).strip().lower() for k in sorted(id2label, key=int)]
    if set(labels) != NLI_LABELS or len(labels) != len(NLI_LABELS):
        raise ValueError(
            f"Unexpected NLI labels {labels}; expected {sorted(NLI_LABELS)}"
        )
    return labels


def split_sentences(text: str) -> List[str]:
    """Split on sentence-ending punctuation followed by whitespace (keeps '2.5 cm' intact)."""
    if not isinstance(text, str):
        return []
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if re.search(r"[A-Za-z]", s)]


class FaithfulnessChecker:
    def __init__(self):
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.nli = CrossEncoder(config.NLI_MODEL)
        self.nli_labels = normalize_nli_labels(self.nli.config.id2label)
        self.clinical_bert = SentenceTransformer(config.CLINICALBERT_MODEL)
        print("Faithfulness checker ready (sentence-level NLI vs retrieved reports).")

    def _nli_probs(self, pairs: List[Tuple[str, str]]) -> List[Dict[str, float]]:
        """(premise, hypothesis) pairs -> {label: probability} per pair."""
        probs = self.nli.predict(pairs, apply_softmax=True, show_progress_bar=False)
        return [
            dict(zip(self.nli_labels, map(float, row)))
            for row in np.atleast_2d(probs)
        ]

    def _similarity(self, a: str, b: str) -> float:
        """ClinicalBERT cosine. Similarity only: it is NOT evidence of support."""
        embs = self.clinical_bert.encode([a, b])
        return float(
            np.dot(embs[0], embs[1])
            / (np.linalg.norm(embs[0]) * np.linalg.norm(embs[1]) + 1e-8)
        )

    def check(
        self, summary: str, evidence: Union[str, Sequence[str]]
    ) -> FaithfulnessResult:
        """
        summary  : generated impression.
        evidence : retrieved report texts (each scored separately as a premise).
        """
        if isinstance(evidence, str):
            evidence = [evidence]
        passages = [p.strip() for p in (evidence or []) if isinstance(p, str) and p.strip()]

        sentences = [] if summary == "GENERATION_FAILED" else split_sentences(summary)
        if not sentences:
            return FaithfulnessResult(status="EMPTY_PREDICTION")
        if not passages:
            return FaithfulnessResult(
                status="EMPTY_EVIDENCE", flagged_sentences=sentences
            )

        pairs = [(p, s) for s in sentences for p in passages]
        probs = self._nli_probs(pairs)
        n_p = len(passages)

        sentence_results, flagged = [], []
        n_supported = n_contradicted = 0
        for i, sent in enumerate(sentences):
            block = probs[i * n_p:(i + 1) * n_p]
            entail = max(p["entailment"] for p in block)
            contra = max(p["contradiction"] for p in block)
            if entail >= config.NLI_SUPPORT_THRESHOLD:
                label = "supported"
                n_supported += 1
            elif contra >= config.NLI_CONTRADICTION_THRESHOLD:
                label = "contradicted"
                n_contradicted += 1
            else:
                label = "unsupported"
            if label != "supported":
                flagged.append(sent)
            sentence_results.append({
                "sentence": sent,
                "label": label,
                "max_entailment": round(entail, 4),
                "max_contradiction": round(contra, 4),
            })

        n = len(sentences)
        support_rate = n_supported / n
        return FaithfulnessResult(
            is_faithful=(
                n_contradicted == 0
                and support_rate >= config.FAITHFULNESS_MIN_SUPPORT
            ),
            status="OK",
            support_rate=round(support_rate, 4),
            contradiction_rate=round(n_contradicted / n, 4),
            evidence_similarity=round(
                self._similarity(summary, " ".join(passages)), 4
            ),
            sentence_results=sentence_results,
            flagged_sentences=flagged,
        )


if __name__ == "__main__":
    checker = FaithfulnessChecker()
    evidence = [
        "The lungs are clear. No pleural effusion. Heart size normal.",
        "No acute cardiopulmonary findings.",
    ]
    for name, summ in [
        ("faithful", "No pleural effusion. The lungs are clear."),
        ("unfaithful", "Large pleural effusion and pneumonia present. Cardiomegaly identified."),
    ]:
        r = checker.check(summ, evidence)
        print(f"--- {name}: is_faithful={r.is_faithful} support={r.support_rate} "
              f"contradiction={r.contradiction_rate} similarity={r.evidence_similarity}")
        for s in r.sentence_results:
            print("   ", s)
