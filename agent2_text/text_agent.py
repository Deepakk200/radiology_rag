"""
Text Agent (Agent 2) - CXR-BERT + cross-encoder reranker.
Two-stage retrieval: initial FAISS, then reranking.
Import ONLY from config and shared.data_format.
"""
from typing import List

import numpy as np
import faiss
import torch

import config
from shared.data_format import TextOutput


class TextAgent:
    def __init__(self):
        from transformers import AutoTokenizer, AutoModel
        from sentence_transformers import CrossEncoder

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(
            config.TEXT_MODEL, trust_remote_code=True
        )
        self.embed_model = AutoModel.from_pretrained(
            config.TEXT_MODEL, trust_remote_code=True
        )
        self.embed_model.to(device).eval()

        self.reranker = CrossEncoder(config.RERANKER_MODEL)

        self.index = faiss.read_index(config.TXT_INDEX_PATH)
        self.reports = np.load(config.TXT_REPORTS_NPY, allow_pickle=True)

        if self.index.ntotal == 0:
            raise FileNotFoundError(
                "Text index empty. Run: python -m agent2_text.build_index"
            )
        print(f"Text Agent ready (CXR-BERT + reranker). N reports: {len(self.reports)}")

    def _embed_text(self, text: str) -> np.ndarray:
        """CXR-BERT [CLS] embedding, normalized."""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.embed_model(**inputs)
            emb = out.last_hidden_state[:, 0, :].cpu().numpy()
        emb = emb.astype(np.float32)
        faiss.normalize_L2(emb)
        return emb

    def _rerank(
        self,
        query: str,
        candidates: List[str],
        scores: List[float],
    ) -> tuple:
        """Rerank top-20 candidates using cross-encoder."""
        pairs = [[query, c] for c in candidates]
        reranker_scores = self.reranker.predict(pairs)
        ranked = sorted(
            zip(candidates, reranker_scores.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        top = ranked[: config.TOP_K_TEXT_RERANKED]
        return [r[0] for r in top], [r[1] for r in top]

    def _extract_key_findings(self, reports: List[str]) -> List[str]:
        sentences = []
        for r in reports:
            sentences.extend(
                [s.strip() for s in str(r).split(".") if len(s.strip()) > 20]
            )
        return list(dict.fromkeys(sentences))[:10]  # ordered dedupe; set() order is per-process random

    def run(
        self,
        report_text: str = None,
        fallback_reports: List[str] = None,
    ) -> TextOutput:
        """Two-stage retrieval with reranking."""
        if report_text:
            query = report_text
            note = None
        elif fallback_reports:
            query = " ".join(fallback_reports[:2])
            note = "image_fallback"
        else:
            raise ValueError("Provide report_text or fallback_reports")

        # Stage 1: FAISS initial retrieval
        emb = self._embed_text(query)
        k_init = min(config.TOP_K_TEXT_INITIAL, self.index.ntotal)
        init_scores, idxs = self.index.search(emb, k_init)
        candidates = [str(self.reports[i]) for i in idxs[0]]

        # Stage 2: Rerank
        reranked, reranker_scores = self._rerank(
            query, candidates, init_scores[0].tolist()
        )
        key = self._extract_key_findings(reranked)

        print(f"  Reranker: {len(candidates)} -> {len(reranked)} reports")

        return TextOutput(
            retrieved_reports=candidates,
            reranked_reports=reranked,
            key_findings=key,
            reranker_scores=reranker_scores,
            note=note,
        )


if __name__ == "__main__":
    import sys

    txt = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Bilateral pleural effusion. Right lower lobe consolidation."
    )
    agent = TextAgent()
    out = agent.run(report_text=txt)
    print(f"Reranked {len(out.reranked_reports)} reports, {len(out.key_findings)} key findings")
