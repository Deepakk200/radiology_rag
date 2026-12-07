"""
shared/medical_validator.py
----------------------------
Validates that input text is a genuine radiology / chest X-ray report.

Two-layer defence:

  Layer 1A — LLM guard  (PRIMARY):
      Sends the input to Groq with a strict yes/no prompt.
      Catches everything — "tell me about iran", "write a poem", etc.
      Fast: uses llama-3.1-8b-instant with max_tokens=5.

  Layer 1B — Keyword fallback (BACKUP):
      Used only if the Groq API call fails (network issue, quota, etc.).
      Keyword heuristic — catches obvious non-medical signals.

  Layer 2 — Output guard:
      Checks the generated impression after Agent 4.
      Keyword-based only (no extra API call needed for output).

Raises:
    NonMedicalInputError  — input is not a radiology report.
    NonMedicalOutputError — generated impression is not medical.
"""

import os
import re
from typing import Tuple, Optional


# ─────────────────────────────────────────────────────────────────────────── #
#  Exceptions                                                                  #
# ─────────────────────────────────────────────────────────────────────────── #

class NonMedicalInputError(ValueError):
    """Raised when the report text is not medically relevant."""
    def __init__(self, reason: str = ""):
        self.reason = reason
        super().__init__(f"NON_MEDICAL_INPUT: {reason}")


class NonMedicalOutputError(ValueError):
    """Raised when the generated impression is not medically relevant."""
    def __init__(self, reason: str = ""):
        self.reason = reason
        super().__init__(f"NON_MEDICAL_OUTPUT: {reason}")


# ─────────────────────────────────────────────────────────────────────────── #
#  Layer 1A — LLM guard (primary)                                             #
# ─────────────────────────────────────────────────────────────────────────── #

_LLM_CHECK_PROMPT = (
    "You are a strict medical content filter for a radiology AI system.\n\n"
    "Your ONLY job: decide if the input text is radiology/medical content.\n\n"
    "Answer with exactly one word — YES or NO.\n"
    "- YES = radiology findings, chest X-ray report, or clinical medical observations\n"
    "- NO  = anything else (questions, geography, politics, stories, "
    "greetings, general knowledge, etc.)\n\n"
    'Input text: "{text}"\n\n'
    "Answer (YES or NO only):"
)


def _llm_is_medical(text: str) -> Tuple[Optional[bool], str]:
    """
    Ask Groq llama3-8b whether the text is medical radiology content.
    Returns (is_medical, reason).
      - True  → definitely medical
      - False → definitely not medical
      - None  → LLM unavailable, fall back to keywords
    """
    try:
        from dotenv import load_dotenv
        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            return None, "GROQ_API_KEY not set — using keyword fallback"

        from groq import Groq
        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "user",
                    "content": _LLM_CHECK_PROMPT.format(text=text[:400])
                }
            ],
            max_tokens=5,
            temperature=0.0,
        )

        answer = response.choices[0].message.content.strip().upper()

        if answer.startswith("YES"):
            return True, "LLM confirmed: medical radiology content"
        elif answer.startswith("NO"):
            return False, "LLM confirmed: not a radiology report"
        else:
            return None, f"LLM gave ambiguous response — using keyword fallback"

    except Exception as e:
        # Extract only a clean reason — never expose raw API error JSON
        msg = str(e).lower()
        if "decommissioned" in msg or "model_decommissioned" in msg:
            reason = "LLM model unavailable — using keyword fallback"
        elif "rate_limit" in msg or "429" in msg:
            reason = "LLM rate limit — using keyword fallback"
        elif "invalid_api_key" in msg or "401" in msg:
            reason = "LLM API key error — using keyword fallback"
        elif "connection" in msg or "timeout" in msg:
            reason = "LLM connection error — using keyword fallback"
        else:
            reason = "LLM check unavailable — using keyword fallback"
        return None, reason


# ─────────────────────────────────────────────────────────────────────────── #
#  Layer 1B — Keyword fallback (backup only)                                  #
# ─────────────────────────────────────────────────────────────────────────── #

_MEDICAL_KEYWORDS = {
    # Anatomy
    "lung", "lungs", "lobe", "pleural", "pleura", "chest", "thorax",
    "thoracic", "mediastinum", "mediastinal", "cardiac", "heart",
    "cardiomegaly", "diaphragm", "rib", "ribs", "trachea", "bronch",
    "hilum", "hilar", "aorta", "aortic", "pulmonary", "vascular",
    "vertebra", "spine", "clavicle", "scapula", "costophrenic",
    # Findings
    "consolidation", "infiltrate", "infiltrates", "opacity", "opacities",
    "effusion", "effusions", "pneumonia", "pneumothorax", "atelectasis",
    "edema", "nodule", "nodules", "mass", "masses", "lesion", "lesions",
    "fibrosis", "emphysema", "carcinoma", "malignancy", "metastasis",
    "granuloma", "calcification", "airspace", "ground-glass", "interstitial",
    "bilateral", "unilateral", "hemithorax", "perihilar", "peribronchial",
    "cavitation", "abscess", "hyperinflation", "hyperlucent", "silhouette",
    # Procedure / report terms
    "x-ray", "xray", "radiograph", "radiography", "ct scan", "mri",
    "imaging", "impression", "findings", "radiology", "radiologist",
    "patient", "clinical", "diagnosis", "acute", "chronic", "stable",
    "unremarkable", "mild", "moderate", "severe",
}

_NON_MEDICAL_SIGNALS = {
    "poem", "poetry", "write me", "essay", "story", "recipe",
    # "film" and "history of" removed: radiology wording ("prior film",
    # "history of pneumonia"); they rejected 9 of 3,307 IU X-ray reports.
    "capital of", "president of", "weather", "sports", "movie",
    "song", "lyrics", "joke", "funny", "hello", "hi there", "how are you",
    "translate", "javascript", "html", "css", "stock", "bitcoin", "crypto",
    "investment", "politics", "election", "celebrity", "actor", "music",
    "game", "gaming", "news", "headline", "tweet", "social media",
    "tell me about", "what is", "who is", "where is", "explain to me",
    "country", "city", "geography", "culture", "religion",
}

# Whole words/phrases only. Substring matching rejected real reports:
# "opacity" contains "city", "history" contains "story", "films" -> "film".
_NON_MEDICAL_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(s) for s in sorted(_NON_MEDICAL_SIGNALS)) + r")\b"
)

_MIN_MEDICAL_WORD_RATIO = 0.05
_MIN_TEXT_LENGTH = 5


def _keyword_is_medical(text: str) -> Tuple[bool, str]:
    """
    Keyword heuristic check — backup when LLM is unavailable.
    Returns (is_medical, reason).
    """
    if not text or not text.strip():
        return False, "empty text"

    text_lower = text.lower()

    m = _NON_MEDICAL_RE.search(text_lower)
    if m:
        return False, f"detected non-medical phrase: '{m.group(0)}'"

    words = re.findall(r"[a-z]+", text_lower)
    if len(words) < _MIN_TEXT_LENGTH:
        return True, "text too short to validate conclusively"

    medical_hits = sum(
        1 for w in words
        if any(kw in w or w in kw for kw in _MEDICAL_KEYWORDS)
    )
    ratio = medical_hits / len(words)

    if ratio < _MIN_MEDICAL_WORD_RATIO:
        return False, (
            f"only {ratio:.0%} of words are medical "
            f"({medical_hits}/{len(words)} matched)"
        )

    return True, f"keyword ratio {ratio:.0%} passes threshold"


# ─────────────────────────────────────────────────────────────────────────── #
#  Public API                                                                  #
# ─────────────────────────────────────────────────────────────────────────── #

def validate_medical_input(text: str) -> None:
    """
    Layer 1 — Input guard. Call BEFORE running the pipeline.

    Primary:  LLM yes/no classification via Groq (catches everything).
    Fallback: Keyword heuristic (if Groq API is unavailable).

    Raises:
        NonMedicalInputError if the text is not a radiology report.
    """
    if not text or not text.strip():
        return

    # ── Primary: LLM check ───────────────────────────────────────────────── #
    is_medical, reason = _llm_is_medical(text)

    if is_medical is not None:
        # LLM gave a clear YES or NO — trust it completely
        if not is_medical:
            raise NonMedicalInputError(reason)
        return  # confirmed medical — proceed

    # ── Fallback: keyword check (LLM unavailable) ────────────────────────── #
    print(f"  [validator] {reason}")
    is_medical_kw, kw_reason = _keyword_is_medical(text)
    if not is_medical_kw:
        # Say which guard refused, so failure logs show a degraded guard.
        raise NonMedicalInputError(f"{kw_reason} (keyword fallback; {reason})")


def validate_medical_output(impression: str) -> None:
    """
    Layer 2 — Output guard. Call AFTER Agent 4 generates the impression.
    Uses keyword check only — fast, no extra API call needed.

    Raises:
        NonMedicalOutputError if the generated text is not medical.
    """
    if not impression or impression in ("GENERATION_FAILED", ""):
        return

    is_medical, reason = _keyword_is_medical(impression)
    if not is_medical:
        raise NonMedicalOutputError(reason)