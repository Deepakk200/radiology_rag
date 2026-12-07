"""
Summarize Agent (Agent 4) - LangChain + Groq, structured JSON output.
Primary/fallback model switching, faithfulness check.
Generates both a clinical impression AND a plain-English explanation.
"""
from langchain_core.runnables.base import RunnableSerializable
from typing import Any, List, Optional
import os
import time
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

import config
from shared.data_format import VisualOutput, TextOutput, KnowledgeOutput
from agent4_summarize.faithfulness import FaithfulnessChecker
from agent4_summarize.label_detector import detect_labels, format_labels_for_prompt


class RadiologyImpression(BaseModel):
    impression: str = Field(
        description="3-5 sentence clinical impression in standard radiology language"
    )
    plain_english: str = Field(
        description=(
            "Plain-language explanation of the same findings. "
            "Written for patients and non-medical readers. "
            "No abbreviations, no Latin, no jargon. "
            "Explain what is normal, what (if anything) looks unusual, "
            "and what it might mean in everyday words."
        )
    )
    key_findings: List[str] = Field(
        description="Bullet list of key radiological findings"
    )
    confidence: str = Field(
        description="HIGH, MEDIUM, or LOW based on evidence quality"
    )
    evidence_source: str = Field(
        description="DIRECT_REPORT, IMAGE_RETRIEVAL, or BOTH"
    )


# Prompt template — both clinical impression and plain-English are required fields
_PROMPT_TEMPLATE = (
    "You are a radiologist writing a clinical report.\n"
    "{fallback_note}\n\n"
    "RETRIEVED EVIDENCE:\n{evidence}\n\n"
    "CONFIRMED CLINICAL ENTITIES: {entities}\n\n"
    "DETECTED CONDITIONS: {labels}\n\n"
    "Instructions:\n"
    "- Write 2-4 sentences as the clinical impression (standard radiology vocabulary).\n"
    "- You MUST use the exact condition names from DETECTED CONDITIONS in your impression.\n"
    "- Lead with the most critical finding.\n"
    "- Base ONLY on evidence provided.\n"
    "- For plain_english: rewrite the same findings in simple everyday language "
    "that a patient with no medical background can understand. "
    "Avoid ALL medical abbreviations and jargon. "
    "Explain what each finding means in practical terms "
    "(e.g. instead of 'no focal airspace consolidation', say "
    "'there are no signs of pneumonia or infection in the lungs'). "
    "Keep it warm, clear, and reassuring where findings are normal. "
    "If something is abnormal, explain it simply and calmly.\n\n"
    "{format_instructions}\n\nJSON OUTPUT:"
)


class SummarizeAgent:
    def __init__(self):
        load_dotenv()
        key = os.getenv("GROQ_API_KEY")
        if not key or not str(key).strip():
            raise EnvironmentError(
                "GROQ_API_KEY missing. Get free at console.groq.com"
            )

        self.llm_primary = ChatGroq(
            model=config.GROQ_MODEL_PRIMARY,
            temperature=config.GROQ_TEMPERATURE,
            max_tokens=config.GROQ_MAX_TOKENS,
            model_kwargs={"seed": config.GROQ_SEED},
        )
        self.llm_fallback = ChatGroq(
            model=config.GROQ_MODEL_FALLBACK,
            temperature=config.GROQ_TEMPERATURE,
            max_tokens=config.GROQ_MAX_TOKENS,
            model_kwargs={"seed": config.GROQ_SEED},
        )
        self.parser = JsonOutputParser(pydantic_object=RadiologyImpression)
        self.prompt = PromptTemplate(
            input_variables=[
                "evidence",
                "fallback_note",
                "entities",
                "labels",
                "format_instructions",
            ],
            template=_PROMPT_TEMPLATE,
        )
        self.chain_primary = self.prompt | self.llm_primary | self.parser
        self.chain_fallback = self.prompt | self.llm_fallback | self.parser
        self.checker = FaithfulnessChecker()
        print("Summarize Agent ready (structured output).")

    def _build_evidence(
        self,
        v: Optional[VisualOutput] = None,
        t: Optional[TextOutput] = None,
        k: Optional[KnowledgeOutput] = None,
    ) -> tuple:
        """Build evidence block + entity string + CheXpert labels + the report
        texts shown to the LLM (the premises for the faithfulness check)."""
        sections = []
        reports = []
        if v:
            sections.append("VISUAL: Similar X-ray findings:")
            sections.extend(v.retrieved_reports[:2])
            reports.extend(v.retrieved_reports[:2])
        if t:
            top_reports = t.reranked_reports or t.retrieved_reports
            sections.append("TEXT: Reranked similar reports:")
            sections.extend(top_reports[:3])
            reports.extend(top_reports[:3])
        if k:
            sections.append("RADLEX CONCEPTS:")
            sections.append(", ".join(k.matched_concepts))

        evidence = "\n".join(sections)
        entities = (
            ", ".join(k.extracted_entities[:10]) if k else "N/A"
        )

        # Labels come from report sentences only. The RadLex concept and entity
        # lists are bare terms with negation stripped ("pleural effusion" from
        # "no pleural effusion"), so scanning them confirmed findings the
        # reports deny: Pleural Effusion in 155/165 historical eval cases.
        chexpert_labels = detect_labels("\n".join(reports))
        label_str = format_labels_for_prompt(chexpert_labels)

        return evidence, entities, label_str, reports

    def run(
        self,
        v: Optional[VisualOutput] = None,
        t: Optional[TextOutput] = None,
        k: Optional[KnowledgeOutput] = None,
    ) -> tuple:
        """Generate structured radiology impression with fallback."""
        fallback = t is not None and t.note == "image_fallback"
        note = (
            " NOTE: Evidence derived from visual retrieval only."
            if fallback
            else ""
        )

        evidence, entities, labels, reports = self._build_evidence(v, t, k)

        invoke_args = {
            "evidence": evidence,
            "fallback_note": note,
            "entities": entities,
            "labels": labels,
            "format_instructions": self.parser.get_format_instructions(),
        }

        for attempt, (chain, model_name) in enumerate[tuple[RunnableSerializable[dict, Any], str]](
            [
                (self.chain_primary, config.GROQ_MODEL_PRIMARY),
                (self.chain_fallback, config.GROQ_MODEL_FALLBACK),
            ]
        ):
            try:
                result = chain.invoke(invoke_args)
                print(f"  Generated with {model_name}")

                if not isinstance(result, dict) and hasattr(result, "model_dump"):
                    result = result.model_dump()

                if not isinstance(result, dict):
                    raise ValueError(f"Model output is {type(result).__name__}, not a JSON object")
                imp = result.get("impression")
                if not isinstance(imp, str) or not imp.strip():
                    raise ValueError("Missing or invalid impression field")

                # Ensure plain_english field always exists (safety fallback)
                if "plain_english" not in result or not result["plain_english"]:
                    result["plain_english"] = (
                        "The radiologist reviewed your chest X-ray. "
                        "Please ask your doctor to explain the findings in more detail."
                    )

            except Exception as e:
                if attempt == 0:
                    print(f"  {model_name} failed: {e}. Trying fallback...")
                    time.sleep(1)
                    continue
                else:
                    print(f"  Both models failed: {e}")
                    return {
                        "impression": "GENERATION_FAILED",
                        "plain_english": (
                            "We were unable to generate an explanation at this time. "
                            "Please consult your doctor for interpretation of your X-ray."
                        ),
                        "key_findings": [],
                        "confidence": "LOW",
                        "evidence_source": "ERROR",
                        # Kept so evaluation failure records carry the cause.
                        "error_type": type(e).__name__,
                        "error": f"primary and fallback failed; last error: {e}"[:300],
                    }, None

            # Outside the model try-block: a checker error is not a model
            # failure, so it must not trigger the fallback model or turn into
            # GENERATION_FAILED. Faithfulness is judged against the retrieved
            # reports only, not the headers or RadLex term list in the prompt.
            try:
                faith = self.checker.check(result["impression"], reports)
            except Exception as e:
                e.pipeline_stage = "faithfulness"  # read by evaluation/failures.py
                raise
            return result, faith


if __name__ == "__main__":
    from shared.data_format import VisualOutput, TextOutput, KnowledgeOutput

    agent = SummarizeAgent()
    v = VisualOutput(
        retrieved_reports=["Lungs clear. No effusion.", "Heart normal."],
        findings=["clear lungs", "no effusion"],
    )
    t = TextOutput(
        reranked_reports=["No acute finding."],
        key_findings=["no acute process"],
    )
    k = KnowledgeOutput(
        extracted_entities=["lungs", "heart"],
        matched_concepts=["RID1", "RID2"],
    )
    result, faith = agent.run(v, t, k)
    print("Result:", result)
    print("Faithful:", faith.is_faithful if faith else "N/A")