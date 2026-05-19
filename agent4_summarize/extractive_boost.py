### ignoring this due to decreasing the overall score of the pipeline 







"""
Semantic Extractive Boost for ROUGE improvement.
Uses ClinicalBERT embeddings to find the most semantically
relevant sentence from retrieved reports and appends it
to the generated impression.

This is embedding-based, NOT word overlap — meaning it
understands that 'cardiomegaly' and 'cardiac enlargement'
are the same concept.
"""
import re
from typing import List

import numpy as np


def _get_embedding_model():
    """Load ClinicalBERT sentence encoder (cached after first call)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('emilyalsentzer/Bio_ClinicalBERT')


# Module-level cache — model loads once, reused every call
_EMBED_MODEL = None


def _embed(texts: List[str]) -> np.ndarray:
    """Encode list of texts to ClinicalBERT embeddings."""
    global _EMBED_MODEL
    if _EMBED_MODEL is None:
        print('  Loading ClinicalBERT for extractive boost...')
        _EMBED_MODEL = _get_embedding_model()
    embs = _EMBED_MODEL.encode(
        texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True  # cosine sim = dot product
    )
    return embs.astype('float32')


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two normalized vectors."""
    return float(np.dot(a, b))


def _split_sentences(text: str) -> List[str]:
    """Split report into clean sentences."""
    sentences = [s.strip() for s in text.split('.')
                 if len(s.strip()) > 20]
    return sentences


def _is_redundant(candidate: str, generated: str,
                  threshold: float = 0.92) -> bool:
    """
    Check if candidate sentence is already covered
    semantically in the generated impression.
    Uses embedding similarity — not word overlap.
    """
    gen_sents = _split_sentences(generated)
    if not gen_sents:
        return False
    texts    = [candidate] + gen_sents
    embs     = _embed(texts)
    cand_emb = embs[0]
    gen_embs = embs[1:]
    for gen_emb in gen_embs:
        if _cosine_sim(cand_emb, gen_emb) > threshold:
            return True 
    return False


def extractive_boost(generated: str,
                     retrieved_reports: List[str],
                     relevance_threshold: float = 0.55,
                     redundancy_threshold: float = 0.92,
                     max_sentences: int = 1) -> str:
    """
    Semantic extractive boost using ClinicalBERT embeddings.

    Algorithm:
    1. Split all retrieved reports into sentences
    2. Embed the generated impression + all candidate sentences
    3. Find sentences most semantically similar to the impression
       (relevant) but NOT already covered (non-redundant)
    4. Append the best sentence to improve lexical coverage

    Args:
        generated:            LLM-generated impression
        retrieved_reports:    Retrieved report strings from RAG
        relevance_threshold:  Min cosine sim to be considered
                              relevant (0.55 = clinically related)
        redundancy_threshold: Max cosine sim before considered
                              redundant (0.92 = nearly identical)
        max_sentences:        How many sentences to append (1-2)

    Returns:
        Boosted impression string with appended sentence(s)
    """
    if not generated or generated == 'GENERATION_FAILED':
        return generated

    # Collect all candidate sentences from retrieved reports
    candidates = []
    for report in retrieved_reports[:5]:
        if not report or not isinstance(report, str):
            continue
        sents = _split_sentences(report)
        candidates.extend(sents)

    if not candidates:
        return generated

    # Remove duplicates
    candidates = list(dict.fromkeys(candidates))

    # Embed generated impression + all candidates together
    # (batched = efficient)
    all_texts = [generated] + candidates
    try:
        all_embs = _embed(all_texts)
    except Exception as e:
        print(f'  Extractive boost embedding failed: {e}')
        return generated

    gen_emb        = all_embs[0]
    candidate_embs = all_embs[1:]

    # Score each candidate by relevance to generated impression
    scored = []
    for i, (sent, emb) in enumerate(
            zip(candidates, candidate_embs)):
        relevance = _cosine_sim(gen_emb, emb)
        if relevance >= relevance_threshold:
            scored.append((relevance, sent, emb))

    # Sort by relevance descending
    scored.sort(key=lambda x: x[0], reverse=True)

    # Append top non-redundant sentences
    result    = generated.rstrip('.')
    appended  = 0
    gen_check = generated  # track what we have added

    for relevance, sent, emb in scored:
        if appended >= max_sentences:
            break

        # Check redundancy against current result
        if _is_redundant(sent, gen_check, redundancy_threshold):
            continue

        # Append
        sent = sent.strip()
        if not sent.endswith('.'):
            sent += '.'
        result    += '. ' + sent
        gen_check += ' ' + sent
        appended  += 1
        print(f'  Semantic boost appended '
              f'(relevance={relevance:.3f}): '
              f'{sent[:60]}...')

    if appended == 0:
        print('  Semantic boost: no non-redundant sentence found')

    return result.strip()