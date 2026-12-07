"""
Knowledge Agent (Agent 3) - scispaCy NER + RadLex FAISS.
Extracts biomedical entities, matches to RadLex concepts.
Import ONLY from config and shared.data_format.
"""
from typing import List

import numpy as np
import faiss

import config
from shared.data_format import KnowledgeOutput


class KnowledgeAgent:
    def __init__(self):
        import spacy

        try:
            self.nlp = spacy.load(config.SCISPACY_MODEL)
            try:
                from scispacy.abbreviation import AbbreviationDetector
                self.nlp.add_pipe("abbreviation_detector")
            except (ImportError, ValueError):
                pass
            self.use_scispacy = True
            print("scispaCy NER loaded.")
        except OSError:
            print("WARNING: en_core_sci_sm not found.")
            print(
                "Install: pip install https://s3-us-west-2.amazonaws.com/"
                "ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz"
            )
            self.use_scispacy = False

        from sentence_transformers import SentenceTransformer

        self.embed_model = SentenceTransformer(config.SAPBERT_MODEL)
        self.index = faiss.read_index(config.RAD_INDEX_PATH)
        self.terms = np.load(config.RAD_TERMS_NPY, allow_pickle=True)

        if self.index.ntotal == 0:
            raise FileNotFoundError(
                "RadLex index empty. Run: python -m agent3_knowledge.build_radlex_index"
            )
        print(f"Knowledge Agent ready. {len(self.terms)} RadLex terms.")

    def _extract_entities_scispacy(self, text: str) -> List[str]:
        """Use scispaCy NER to extract biomedical entities."""
        doc = self.nlp(text)
        entities = [
            ent.text.lower().strip()
            for ent in doc.ents
            if len(ent.text.strip()) > 3
        ]
        if hasattr(doc._, "abbreviations"):
            for abbr in doc._.abbreviations:
                long_form = getattr(abbr._.long_form, "text", str(abbr._.long_form))
                entities.append(long_form.lower().strip())
        return list(dict.fromkeys(entities))  # ordered dedupe; set() order is per-process random

    def _extract_entities_fallback(self, text: str) -> List[str]:
        """Fallback: split by period and filter long phrases."""
        return list(dict.fromkeys(
            s.strip().lower() for s in text.split(".") if len(s.strip()) > 20
        ))[:10]

    def _match_to_radlex(self, entity: str) -> dict:
        """Match a single entity to closest RadLex term."""
        emb = np.array([self.embed_model.encode(entity)]).astype(np.float32)
        faiss.normalize_L2(emb)
        k = min(config.TOP_K_KNOWLEDGE, self.index.ntotal)
        scores, idxs = self.index.search(emb, k)
        top_terms = [str(self.terms[i]) for i in idxs[0]]
        top_scores = scores[0].tolist()
        return {
            "entity": entity,
            "matched": top_terms[0],
            "related": top_terms[1:],
            "score": top_scores[0],
        }

    def run(self, findings: List[str]) -> KnowledgeOutput:
        """Extract entities with scispaCy, match to RadLex."""
        all_text = " ".join(str(f) for f in findings)

        if self.use_scispacy:
            entities = self._extract_entities_scispacy(all_text)
            print(f"  scispaCy extracted {len(entities)} entities")
        else:
            entities = self._extract_entities_fallback(all_text)
            print(f"  Fallback extracted {len(entities)} phrases")

        matched_concepts = []
        related_terms = []
        sim_scores = {}

        for entity in entities[:15]:
            result = self._match_to_radlex(entity)
            matched_concepts.append(result["matched"])
            related_terms.extend(result["related"])
            sim_scores[result["matched"]] = result["score"]
            print(
                f"  {entity[:40]:<40} -> {result['matched']} ({result['score']:.3f})"
            )

        return KnowledgeOutput(
            extracted_entities=entities[:15],
            matched_concepts=list(dict.fromkeys(matched_concepts)),
            related_terms=list(dict.fromkeys(related_terms))[:10],
            similarity_scores=sim_scores,
        )


if __name__ == "__main__":
    agent = KnowledgeAgent()
    test_findings = [
        "Bilateral pleural effusion with right lower lobe consolidation.",
        "Cardiomegaly with pulmonary vascular congestion.",
        "No pneumothorax or pleural effusion.",
        "Mild atelectasis at the lung bases.",
        "Stable calcified granuloma in the right upper lobe.",
    ]
    out = agent.run(test_findings)
    print("Matched concepts:", out.matched_concepts)
