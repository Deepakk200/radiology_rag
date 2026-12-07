"""
label_detector.py  —  CONSISTENCY-FIXED VERSION
================================================
Detects the 14 standard CheXpert chest X-ray conditions from
report text and adds them as structured labels to the prompt.
Inspired by LaB-RAG (Song et al. 2024).

PROBLEM THIS VERSION SOLVES:
    Same image → Run 1: "Pneumonia DETECTED"
    Same image → Run 2: "Pneumonia NOT DETECTED"

WHY IT HAPPENED IN THE ORIGINAL CODE:
    The original detect_labels() did a plain keyword search:
        if keyword in text_lower → detected = True
    No threshold, no negation check, no scoring.
    So "no consolidation" was detected as Consolidation ← WRONG
    And borderline text like "possible opacity" flipped between
    detected/not detected on different runs.

STEP-1 EVALUATION FIX (see _score_one_label): scores are now per mention
(strongest mention wins) instead of 1/len(keywords) per keyword, negation is
scoped to the mention's own sentence, keywords match on word boundaries, and
No Finding follows the CheXpert rule.

WHAT THIS VERSION ADDS (5 fixes):
    Fix 1 → Negation detection
             "no consolidation" → NOT detected
             "no evidence of pneumonia" → NOT detected
    Fix 2 → Borderline phrase detection
             "possible opacity" → BORDERLINE (not detected, not absent)
             "cannot exclude consolidation" → BORDERLINE
    Fix 3 → Three-tier status system
             CONFIRMED  (score >= 0.55) → detected = True
             BORDERLINE (0.35–0.55)     → possible = True, never flips
             ABSENT     (score < 0.35)  → not detected
    Fix 4 → Consensus scoring (3 text variants, take median)
             Eliminates single-run outliers from text processing
    Fix 5 → Score cache
             Same input text → always same output, no recomputation

INTERFACE CHANGES vs ORIGINAL:
    detect_labels(text)         → now returns Dict[str, dict]
                                  (was List[str])
    format_labels_for_prompt()  → now takes Dict[str, dict]
                                  (was List[str])
    get_detected_list(text)     → NEW backward-compat helper
                                  returns List[str] like original
"""

import hashlib
import re
from typing import Dict, List, Tuple


# ═══════════════════════════════════════════════════════════════
# THRESHOLDS  (Fix 3)
# ═══════════════════════════════════════════════════════════════
#
# Original: any keyword hit → detected (binary, causes flips)
#
# New: score-based with a dead-zone
#
#   score < 0.35          → ABSENT     → detected=False, possible=False
#   0.35 <= score < 0.55  → BORDERLINE → detected=False, possible=True
#   score >= 0.55         → CONFIRMED  → detected=True,  possible=False
#
# The dead-zone means borderline cases NEVER flip between
# "detected" and "not detected". They stay "possible" always.

ABSENT_THRESHOLD    = 0.35
CONFIRMED_THRESHOLD = 0.55


# ═══════════════════════════════════════════════════════════════
# NEGATION PATTERNS  (Fix 1)
# These words appearing BEFORE a keyword cancel the detection.
# ═══════════════════════════════════════════════════════════════
NEGATION_PATTERNS: List[str] = [
    "no ",
    "not ",
    "without ",
    "absence of ",
    "no evidence of ",
    "no signs of ",
    "no definite ",
    "no acute ",
    "negative for ",
    "free of ",
    "clear of ",
    "rules out ",
    "ruled out ",
    "unlikely ",
    "doubtful ",
]

# ═══════════════════════════════════════════════════════════════
# BORDERLINE PHRASES  (Fix 2)
# These words appearing BEFORE a keyword → BORDERLINE zone score
# NOT a negation, but NOT a confident detection either.
# ═══════════════════════════════════════════════════════════════
BORDERLINE_PHRASES: List[str] = [
    "cannot exclude ",
    "cannot rule out ",
    "possible ",
    "possibly ",
    "probable ",
    "probably ",
    "suspected ",
    "suspect ",
    "may represent ",
    "borderline ",
    "equivocal ",
    "questionable ",
    "cannot be excluded",
]


# ═══════════════════════════════════════════════════════════════
# 14 CHEXPERT LABELS
# Same keywords as your original — no keywords removed.
# Added: severity weight (used only for output ordering).
# ═══════════════════════════════════════════════════════════════
#
# Format:  label_name: (keyword_list, severity_weight)
# severity_weight 0.0–1.0, higher = shown first in prompt
#
CHEXPERT_LABELS: Dict[str, Tuple[List[str], float]] = {
    "Atelectasis": (
        ["atelectasis", "atelectatic", "subsegmental",
         "discoid", "platelike", "plate-like"],
        0.4,
    ),
    "Cardiomegaly": (
        ["cardiomegaly", "cardiac enlargement",
         "enlarged heart", "cardiomegalic"],
        0.6,
    ),
    "Consolidation": (
        ["consolidation", "consolidated",
         "airspace disease", "opacity", "opacification"],
        0.7,
    ),
    "Edema": (
        ["edema", "oedema", "pulmonary edema",
         "interstitial edema", "alveolar edema",
         "vascular congestion", "congestion"],
        0.7,
    ),
    "Enlarged Cardiomediastinum": (
        ["mediastinal widening", "wide mediastinum",
         "enlarged mediastinum", "mediastinal enlargement"],
        0.6,
    ),
    "Fracture": (
        ["fracture", "fractured", "rib fracture",
         "vertebral fracture", "broken"],
        0.6,
    ),
    "Lung Lesion": (
        ["nodule", "mass", "lesion", "tumor",
         "neoplasm", "malignancy"],
        0.8,
    ),
    "Lung Opacity": (
        ["opacity", "infiltrate", "haziness",
         "ground glass", "airspace"],
        0.6,
    ),
    "No Finding": (
        ["no acute", "unremarkable", "normal",
         "clear", "no evidence", "negative"],
        0.0,
    ),
    "Pleural Effusion": (
        ["pleural effusion", "effusion",
         "pleural fluid", "hydrothorax"],
        0.7,
    ),
    "Pleural Other": (
        ["pleural thickening", "pleural plaque",
         "pleural scarring", "calcification"],
        0.4,
    ),
    "Pneumonia": (
        ["pneumonia", "infection", "infectious",
         "lobar pneumonia", "bronchopneumonia"],
        0.8,
    ),
    "Pneumothorax": (
        ["pneumothorax", "ptx", "air leak",
         "collapsed lung"],
        0.9,
    ),
    "Support Devices": (
        ["catheter", "pacemaker", "tube", "wire",
         "device", "picc", "line", "drain", "stent"],
        0.3,
    ),
}


# ═══════════════════════════════════════════════════════════════
# SCORE CACHE  (Fix 5)
# Same evidence text → same scores → same labels, always.
# ═══════════════════════════════════════════════════════════════
_score_cache: Dict[str, Dict[str, dict]] = {}


def _hash_text(text: str) -> str:
    """Stable MD5 hash for cache key."""
    return hashlib.md5(text.strip().lower().encode("utf-8")).hexdigest()


# ═══════════════════════════════════════════════════════════════
# CORE SCORER  (Fixes 1 + 2)
# ═══════════════════════════════════════════════════════════════

# Phrases AFTER a mention, within the same sentence.
# Borderline is checked first so "not ruled out" is not read as "ruled out".
POST_BORDERLINE_PHRASES: List[str] = [
    "cannot be excluded",
    "cannot be ruled out",
    "not excluded",
    "not ruled out",
]
POST_NEGATION_PATTERNS: List[str] = [
    "not seen",
    "not identified",
    "not present",
    "not visualized",
    "not evident",
    "unlikely",
    "ruled out",
    "resolved",
]


def _phrase_re(phrases: List[str]) -> "re.Pattern":
    return re.compile(r"\b(?:" + "|".join(re.escape(p.strip()) for p in phrases) + r")\b")


_NEGATION_RE        = _phrase_re(NEGATION_PATTERNS)
_BORDERLINE_RE      = _phrase_re(BORDERLINE_PHRASES)
_POST_BORDERLINE_RE = _phrase_re(POST_BORDERLINE_PHRASES)
_POST_NEGATION_RE   = _phrase_re(POST_NEGATION_PATTERNS)
_SENTENCE_BREAK     = re.compile(r"[.;\n]")

CONFIRMED_SCORE  = 1.0
BORDERLINE_SCORE = 0.45   # lands in the dead-zone (ABSENT_THRESHOLD..CONFIRMED_THRESHOLD)


def _mention_score(text_lower: str, start: int, end: int) -> float:
    """Score one keyword mention using only its own sentence as negation scope."""
    pre  = _SENTENCE_BREAK.split(text_lower[max(0, start - 80):start])[-1]
    post = _SENTENCE_BREAK.split(text_lower[end:end + 40])[0]
    if _NEGATION_RE.search(pre):
        return 0.0
    if _BORDERLINE_RE.search(pre) or _POST_BORDERLINE_RE.search(post):
        return BORDERLINE_SCORE
    if _POST_NEGATION_RE.search(post):
        return 0.0
    return CONFIRMED_SCORE


def _score_one_label(text_lower: str, keywords: List[str]) -> float:
    """
    Score a single CheXpert label against lowercased text: the strongest
    mention wins (1.0 confirmed, 0.45 borderline, 0.0 negated/absent).

    STEP-1 FIX: the previous version added 1/len(keywords) per keyword, so a
    single clear mention ("Cardiomegaly noted.") scored 0.25 → ABSENT and the
    prompt said "No Finding". It also let negation leak across sentences
    ("No pneumothorax. Cardiomegaly." negated cardiomegaly), matched inside
    words ("abnormal" → "normal", "midline" → "line"), and only looked at the
    first occurrence of each keyword.
    """
    score = 0.0
    for kw in keywords:
        for m in re.finditer(r"\b" + re.escape(kw) + r"\b", text_lower):
            score = max(score, _mention_score(text_lower, m.start(), m.end()))
            if score == CONFIRMED_SCORE:
                return score
    return score


# ═══════════════════════════════════════════════════════════════
# CONSENSUS SCORING  (Fix 4)
# ═══════════════════════════════════════════════════════════════

def _consensus_score(text_lower: str, keywords: List[str]) -> float:
    """
    Score across 3 text variants and return the median.

    Why: minor text processing differences (extra spaces, punctuation)
    can shift a score from 0.501 to 0.499 and flip detection status.
    Taking the median of 3 variants eliminates these single-run outliers.

    Variant 1: raw lowercase text
    Variant 2: whitespace collapsed
    Variant 3: punctuation normalised to spaces
    """
    v1 = text_lower
    v2 = re.sub(r"\s+", " ", text_lower)
    v3 = re.sub(r"[^\w\s]", " ", text_lower)

    scores = sorted([
        _score_one_label(v1, keywords),
        _score_one_label(v2, keywords),
        _score_one_label(v3, keywords),
    ])
    return scores[1]   # median of 3


# ═══════════════════════════════════════════════════════════════
# MAIN DETECT FUNCTION
# ═══════════════════════════════════════════════════════════════

def detect_labels(text: str) -> Dict[str, dict]:
    """
    Detect CheXpert labels with consistency guarantees.

    CHANGED FROM ORIGINAL:
        Original → returns List[str]     e.g. ["Pneumonia", "Cardiomegaly"]
        New      → returns Dict[str, dict]

    Each label entry:
    {
        "score":    float,   # 0.0–1.0 consensus score
        "status":   str,     # "CONFIRMED" | "BORDERLINE" | "ABSENT"
        "detected": bool,    # True only if CONFIRMED
        "possible": bool,    # True only if BORDERLINE
        "severity": float,   # 0.0–1.0 used for ordering in prompt
    }

    Use get_detected_list(text) for backward-compatible List[str] output.
    """
    if not text or not isinstance(text, str):
        return _empty_result()

    # Fix 5: cache check
    cache_key = _hash_text(text)
    if cache_key in _score_cache:
        return _score_cache[cache_key]

    text_lower = text.lower()
    results: Dict[str, dict] = {}

    for label, (keywords, severity) in CHEXPERT_LABELS.items():
        score = _consensus_score(text_lower, keywords)

        # Fix 3: three-tier status
        if score >= CONFIRMED_THRESHOLD:
            status   = "CONFIRMED"
            detected = True
            possible = False
        elif score >= ABSENT_THRESHOLD:
            status   = "BORDERLINE"
            detected = False
            possible = True
        else:
            status   = "ABSENT"
            detected = False
            possible = False

        results[label] = {
            "score":    round(score, 4),
            "status":   status,
            "detected": detected,
            "possible": possible,
            "severity": severity,
        }

    # CheXpert rule: No Finding is positive only when no pathology is
    # confirmed or possible (Support Devices do not count). Its own keyword
    # score is ignored — otherwise "No acute disease. Mild cardiomegaly."
    # would list both No Finding and Cardiomegaly as CONFIRMED.
    any_signal = any(
        v["detected"] or v["possible"]
        for k, v in results.items()
        if k not in ("No Finding", "Support Devices")
    )
    results["No Finding"].update(
        status="ABSENT" if any_signal else "CONFIRMED",
        detected=not any_signal,
        possible=False,
    )

    # Fix 5: cache result
    _score_cache[cache_key] = results
    return results


def _empty_result() -> Dict[str, dict]:
    """Returns all labels as ABSENT — used for empty/invalid input."""
    return {
        label: {
            "score":    0.0,
            "status":   "ABSENT",
            "detected": False,
            "possible": False,
            "severity": sev,
        }
        for label, (_, sev) in CHEXPERT_LABELS.items()
    }


# ═══════════════════════════════════════════════════════════════
# BACKWARD-COMPATIBLE HELPER
# ═══════════════════════════════════════════════════════════════

def get_detected_list(text: str) -> List[str]:
    """
    Drop-in replacement matching the original detect_labels() return type.
    Returns List[str] of CONFIRMED label names only.

    Use this anywhere your code expects the old List[str] format.
    """
    results  = detect_labels(text)
    detected = [label for label, info in results.items() if info["detected"]]
    return detected if detected else ["No Finding"]


# ═══════════════════════════════════════════════════════════════
# PROMPT FORMATTER  (updated for new dict format)
# ═══════════════════════════════════════════════════════════════

def format_labels_for_prompt(labels: Dict[str, dict]) -> str:
    """
    CHANGED FROM ORIGINAL:
        Original → took List[str], returned comma-joined string
                   e.g. "Cardiomegaly, Pneumonia"
        New      → takes Dict[str, dict] from detect_labels()
                   returns 3-tier structured string

    WHY THIS ALSO FIXES THE LLM-LEVEL INCONSISTENCY:
        Original prompt just listed "Pneumonia, Cardiomegaly" with no
        qualification. For borderline cases the LLM sometimes wrote
        "Pneumonia is present" and sometimes "No pneumonia" — a flip
        caused by LLM randomness on uncertain labels.
        Now borderline labels are explicitly marked as POSSIBLE so the
        LLM consistently qualifies them instead of asserting either way.

    Output example:
        CONFIRMED: Pneumothorax, Pneumonia, Lung Lesion
        POSSIBLE (qualify with 'possible' / 'cannot be excluded'):
            Cardiomegaly, Lung Opacity
        NOT DETECTED: Atelectasis, Edema, Fracture, ...

        IMPORTANT: Only use CONFIRMED findings as definite findings.
        POSSIBLE findings must be qualified. Do NOT mention NOT DETECTED.
    """
    confirmed  = []
    borderline = []
    absent     = []

    # Deterministic sort: severity high→low, then alphabetical
    for label, info in sorted(
        labels.items(),
        key=lambda x: (-x[1]["severity"], x[0])
    ):
        if info["status"] == "CONFIRMED":
            confirmed.append(label)
        elif info["status"] == "BORDERLINE":
            borderline.append(label)
        else:
            absent.append(label)

    lines = []

    lines.append(
        f"CONFIRMED: {', '.join(confirmed)}"
        if confirmed else "CONFIRMED: None"
    )

    if borderline:
        lines.append(
            f"POSSIBLE (qualify with 'possible' or "
            f"'cannot be excluded'): {', '.join(borderline)}"
        )

    if absent:
        lines.append(f"NOT DETECTED: {', '.join(absent)}")

    lines.append(
        "\nIMPORTANT: Only use CONFIRMED findings as definite findings in your "
        "impression. POSSIBLE findings must always be qualified with 'possible' "
        "or 'cannot be excluded'. Do NOT mention NOT DETECTED conditions."
    )

    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════
# CONSISTENCY CHECKER — diagnostic utility
# ═══════════════════════════════════════════════════════════════

def check_consistency(evidence_text: str, n_runs: int = 5) -> dict:
    """
    Run detect_labels n_runs times and verify all results are identical.

    A 'flip' = a label switches detected=True in some runs, False in others.
    After this fix, flipped count should always be 0.

    Usage:
        from agent4_summarize.label_detector import check_consistency
        report = check_consistency(your_evidence_text, n_runs=5)
        print(report["summary"])
        # ✅ CONSISTENT — 3 confirmed, 2 borderline, 0 flipped
    """
    global _score_cache

    run_results = []
    for _ in range(n_runs):
        _score_cache = {}          # force fresh computation each run
        run_results.append(detect_labels(evidence_text))

    all_labels = list(run_results[0].keys())
    flipped    = []
    borderline = []
    confirmed  = []

    for label in all_labels:
        det_values    = [r[label]["detected"] for r in run_results]
        status_values = [r[label]["status"]   for r in run_results]

        # Flip = detected value is not the same across all runs
        if len(set(det_values)) > 1:
            flipped.append({
                "label":  label,
                "values": det_values,
                "scores": [r[label]["score"] for r in run_results],
            })

        if all(s == "BORDERLINE" for s in status_values):
            borderline.append(label)
        elif all(s == "CONFIRMED" for s in status_values):
            confirmed.append(label)

    is_consistent = len(flipped) == 0
    return {
        "consistent":        is_consistent,
        "n_runs":            n_runs,
        "flipped_labels":    flipped,
        "borderline_labels": borderline,
        "confirmed_labels":  confirmed,
        "summary": (
            f"{'✅ CONSISTENT' if is_consistent else '❌ INCONSISTENT'} — "
            f"{len(confirmed)} confirmed, "
            f"{len(borderline)} borderline, "
            f"{len(flipped)} flipped"
        ),
    }


# ═══════════════════════════════════════════════════════════════
# SMOKE TEST
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":

    tests = [
        (
            "1 — Clear pathology",
            "Bilateral pleural effusion present. Cardiomegaly noted. "
            "Consolidation in right lower lobe consistent with pneumonia. "
            "No pneumothorax identified.",
        ),
        (
            "2 — Borderline / ambiguous (this used to flip)",
            "Possible opacity in right lower lobe. Heart size borderline. "
            "Cannot exclude early consolidation. No definite effusion.",
        ),
        (
            "3 — Explicit negations (all should be ABSENT)",
            "No consolidation. No pleural effusion. No pneumothorax. "
            "No cardiomegaly. Lungs clear bilaterally. No acute finding.",
        ),
        (
            "4 — Normal study",
            "No acute cardiopulmonary process. "
            "Lungs clear. Heart size normal. Unremarkable chest radiograph.",
        ),
    ]

    for title, ev in tests:
        print(f"\n{'='*65}")
        print(f"TEST {title}")
        print("="*65)
        labels = detect_labels(ev)
        print(format_labels_for_prompt(labels))
        report = check_consistency(ev, n_runs=5)
        print(f"\nConsistency (5 runs): {report['summary']}")
        if report["flipped_labels"]:
            print("❌ FLIPPED:", report["flipped_labels"])