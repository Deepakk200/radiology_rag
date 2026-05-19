"""
shared/text_cleaner.py
-----------------------
Cleans anonymization artifacts from Indiana University chest X-ray dataset.

The IU dataset replaces PHI (Protected Health Information) with 'xxxx':
  - Patient names       → "xxxx xxxx"
  - Doctor names        → "dr. xxxx"
  - Dates               → "xxxx/xxxx/xxxx"
  - Hospital references → "xxxx hospital"
  - Any other PHI       → "xxxx"

These tokens leak into:
  - Agent 2 retrieved report text
  - Agent 3 extracted entities  (e.g. "pulmonary xxxx")
  - Agent 4 LLM prompt context

This module cleans them at every stage so they never appear in output.

Usage:
    from shared.text_cleaner import clean_report_text, clean_entity_list

    text     = clean_report_text(raw_report_text)
    entities = clean_entity_list(raw_entities)
"""

import re
from typing import List


# ── Patterns to remove / replace ── #

# Matches: xxxx, XXXX, Xxxx, xxxx-xxxx, xxxx/xxxx, xx/xx/xxxx, etc.
_XXXX_PATTERN = re.compile(
    r'\bx{2,}\b'           # standalone xxxx
    r'|x{2,}[-/]x{2,}'    # xxxx-xxxx or xxxx/xxxx
    r'|(?:\d{1,2}/){1,2}x{2,}',  # date like 01/xxxx
    re.IGNORECASE
)

# Matches entities that are purely xxxx noise after stripping
_NOISE_ENTITY_PATTERNS = re.compile(
    r'^[x\s\-/\d]+$',     # only x's, spaces, dashes, slashes, digits
    re.IGNORECASE
)

# Trailing/leading junk after xxxx removal
_WHITESPACE_CLEANUP = re.compile(r'\s{2,}')
_PUNCT_CLEANUP      = re.compile(r'\s([,\.;:])')


def clean_report_text(text: str) -> str:
    """
    Remove all xxxx anonymization tokens from a report text string.
    Preserves surrounding context and cleans up resulting whitespace.

    Args:
        text: Raw report text possibly containing xxxx tokens.

    Returns:
        Cleaned text with xxxx removed and whitespace normalized.
    """
    if not text:
        return text

    cleaned = _XXXX_PATTERN.sub(' ', text)

    cleaned = _WHITESPACE_CLEANUP.sub(' ', cleaned)

    cleaned = _PUNCT_CLEANUP.sub(r'\1', cleaned)

    return cleaned.strip()


def clean_entity_list(entities: List[str]) -> List[str]:
    """
    Remove or clean entities that contain xxxx anonymization tokens.

    Keeps entities where xxxx is a minor suffix/prefix but the core
    medical term is still valid (e.g. "pulmonary xxxx" → "pulmonary").
    Drops entities that are entirely xxxx noise.

    Args:
        entities: List of extracted entity strings.

    Returns:
        Cleaned list with xxxx removed from entity text,
        and purely-noise entities dropped entirely.
    """
    cleaned = []
    for entity in entities:
        # First clean out the xxxx tokens from the entity text
        e_clean = _XXXX_PATTERN.sub('', entity).strip(' -/')

        # Drop if nothing meaningful remains (e.g. "xxxx xxxx" → "")
        if not e_clean or _NOISE_ENTITY_PATTERNS.match(e_clean):
            continue

        # Drop if too short to be meaningful after cleaning (< 3 chars)
        if len(e_clean) < 3:
            continue

        e_clean = " ".join(e_clean.split())  # normalize spaces
        cleaned.append(e_clean)

    return cleaned


def clean_findings_list(findings: List[str]) -> List[str]:
    """
    Clean a list of finding strings (used between agents).
    Removes xxxx from each finding and drops empty results.
    """
    cleaned = []
    for f in findings:
        f_clean = clean_report_text(f)
        if f_clean and len(f_clean.strip()) >= 3:
            cleaned.append(f_clean)
    return cleaned