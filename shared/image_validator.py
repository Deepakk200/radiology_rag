"""
Image validator - ensures only chest X-rays are processed.
Uses BiomedCLIP retrieval scores to detect non-chest images.
Chest X-rays score ~0.90+ against the chest X-ray index.
Non-chest images (brain, abdomen, etc.) score ~0.40-0.45.
"""
import numpy as np

# BiomedCLIP similarity thresholds (based on observed scores)
# Chest X-rays:  ~0.96 average top-3 similarity
# Brain images:  ~0.42 average top-3 similarity
CHEST_SIMILARITY_THRESHOLD = 0.60  # Wide safety margin between ~0.42 and ~0.96


class NonChestImageError(ValueError):
    """Raised when the input image is not a chest X-ray."""

    def __init__(self, avg_score: float):
        self.avg_score = avg_score
        super().__init__(
            f"IMAGE_NOT_CHEST_XRAY: avg_similarity={avg_score:.3f} "
            f"(threshold={CHEST_SIMILARITY_THRESHOLD})"
        )


def validate_chest_xray(retrieval_scores: list, top_k: int = 3) -> float:
    """
    Validates that the image is a chest X-ray using FAISS retrieval scores.

    Args:
        retrieval_scores: List of cosine similarity scores from FAISS search
                          (Agent 1 already computes these - no extra model needed).
        top_k: Number of top scores to average for the check.

    Returns:
        avg_score (float) - the average top-k similarity score.

    Raises:
        NonChestImageError: If the image does not look like a chest X-ray.
    """
    if not retrieval_scores:
        raise NonChestImageError(0.0)

    avg_score = float(np.mean(retrieval_scores[:top_k]))

    if avg_score < CHEST_SIMILARITY_THRESHOLD:
        raise NonChestImageError(avg_score)

    return avg_score