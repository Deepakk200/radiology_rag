"""
Data format definitions for multimodal RAG pipeline.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Dict
import dataclasses
import json


@dataclass
class VisualOutput:
    """Agent 1 (BioViL-T). Medical image embeddings + retrieved reports."""
    agent: str = "visual"
    retrieved_reports: List[str] = field(default_factory=list)
    retrieved_image_ids: List[str] = field(default_factory=list)
    findings: List[str] = field(default_factory=list)
    embedding_dim: int = 128
    retrieval_scores: List[float] = field(default_factory=list)


@dataclass
class TextOutput:
    """Agent 2 (CXR-BERT + reranker). Semantically retrieved reports."""
    agent: str = "text"
    retrieved_reports: List[str] = field(default_factory=list)
    reranked_reports: List[str] = field(default_factory=list)
    key_findings: List[str] = field(default_factory=list)
    reranker_scores: List[float] = field(default_factory=list)
    note: Optional[str] = None


@dataclass
class KnowledgeOutput:
    """Agent 3 (scispaCy NER + RadLex). Clinical entity grounding."""
    agent: str = "knowledge"
    extracted_entities: List[str] = field(default_factory=list)
    matched_concepts: List[str] = field(default_factory=list)
    related_terms: List[str] = field(default_factory=list)
    similarity_scores: Dict[str, float] = field(default_factory=dict)


@dataclass
class FaithfulnessResult:
    """
    Evidence support of the generated impression, judged by NLI.

    support_rate is the faithfulness score: the fraction of impression
    sentences entailed by at least one retrieved report. It measures support
    by retrieved evidence, NOT agreement with the reference impression and
    NOT diagnostic accuracy. evidence_similarity is an embedding cosine and
    is reported separately because similarity is not support.
    """
    is_faithful: bool = False
    status: str = "OK"                 # OK | EMPTY_PREDICTION | EMPTY_EVIDENCE
    support_rate: float = 0.0
    contradiction_rate: float = 0.0
    evidence_similarity: float = 0.0
    sentence_results: List[dict] = field(default_factory=list)
    flagged_sentences: List[str] = field(default_factory=list)


@dataclass
class PipelineResult:
    """Final output of the full research pipeline."""
    summary: str = ""
    structured_output: Optional[Dict] = None
    faithfulness: Optional["FaithfulnessResult"] = None
    is_faithful: bool = False
    visual: Optional[VisualOutput] = None
    text: Optional[TextOutput] = None
    knowledge: Optional[KnowledgeOutput] = None
    run_id: str = ""
    time_taken: float = 0.0
    agent_times: Dict[str, float] = field(default_factory=dict)
    model_versions: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def __str__(self) -> str:
        concepts = (
            ", ".join(self.knowledge.matched_concepts)
            if self.knowledge
            else "N/A"
        )
        entities = (
            ", ".join(self.knowledge.extracted_entities[:5])
            if self.knowledge
            else "N/A"
        )
        faith = "YES" if self.is_faithful else "NO"
        combined = (
            self.faithfulness.support_rate
            if self.faithfulness
            else 0.0
        )
        return (
            f"IMPRESSION:\n{self.summary}\n"
            f"Faithful: {faith} (score: {combined:.3f})\n"
            f"Entities extracted: {entities}\n"
            f"RadLex concepts: {concepts}\n"
            f"Time: {self.time_taken}s | RunID: {self.run_id}"
        )


if __name__ == "__main__":
    v = VisualOutput(
        retrieved_reports=["Report A", "Report B"],
        retrieved_image_ids=["img1", "img2"],
        findings=["opacity", "cardiomegaly"],
        embedding_dim=128,
        retrieval_scores=[0.95, 0.92],
    )
    t = TextOutput(
        retrieved_reports=["R1", "R2"],
        reranked_reports=["R1", "R2"],
        key_findings=["atelectasis"],
        reranker_scores=[0.98, 0.96],
        note=None,
    )
    k = KnowledgeOutput(
        extracted_entities=["pneumonia", "consolidation"],
        matched_concepts=["RID10322", "RID10323"],
        related_terms=["opacity", "infiltrate"],
        similarity_scores={"RID10322": 0.9, "RID10323": 0.85},
    )
    f = FaithfulnessResult(
        is_faithful=True,
        support_rate=1.0,
        contradiction_rate=0.0,
        evidence_similarity=0.88,
        sentence_results=[],
        flagged_sentences=[],
    )
    p = PipelineResult(
        summary="No acute cardiopulmonary finding.",
        structured_output={"impression": "No acute findings."},
        faithfulness=f,
        is_faithful=True,
        visual=v,
        text=t,
        knowledge=k,
        run_id="test-001",
        time_taken=1.23,
        agent_times={"agent1": 0.5, "agent2": 0.3},
        model_versions={"agent1": "BioViL-T", "agent2": "CXR-BERT"},
    )
    print("VisualOutput:", dataclasses.asdict(v))
    print("TextOutput:", dataclasses.asdict(t))
    print("KnowledgeOutput:", dataclasses.asdict(k))
    print("FaithfulnessResult:", dataclasses.asdict(f))
    print("PipelineResult to_dict:", p.to_dict())
    print("\nPipelineResult __str__:")
    print(p)
