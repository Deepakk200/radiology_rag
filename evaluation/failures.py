"""
Structured failure tracking for the evaluation loop.

Every attempted case ends as either a scored result or exactly one failure
record. Guard refusals (INPUT_REJECTED, IMAGE_REJECTED) are deliberate
abstentions and are counted separately from errors.

Pipeline stages, in order (Pipeline.run sets pipe.last_stage as it goes;
the faithfulness check inside Agent 4 tags its own exceptions):
    data_loading -> input_validation -> retrieval -> knowledge ->
    generation -> faithfulness -> output_validation -> logging -> metrics
"""
import json
from collections import Counter

from shared.image_validator import NonChestImageError
from shared.medical_validator import NonMedicalInputError, NonMedicalOutputError

DATA_LOADING_ERROR = "DATA_LOADING_ERROR"
PREPROCESSING_ERROR = "PREPROCESSING_ERROR"
INPUT_REJECTED = "INPUT_REJECTED"          # abstention: text guard refused
IMAGE_REJECTED = "IMAGE_REJECTED"          # abstention: chest-X-ray gate refused
RETRIEVAL_ERROR = "RETRIEVAL_ERROR"
EMPTY_RETRIEVAL = "EMPTY_RETRIEVAL"
KNOWLEDGE_ERROR = "KNOWLEDGE_ERROR"
GENERATION_ERROR = "GENERATION_ERROR"
INVALID_OUTPUT = "INVALID_OUTPUT"
LOGGING_ERROR = "LOGGING_ERROR"
METRIC_CALCULATION_ERROR = "METRIC_CALCULATION_ERROR"
UNKNOWN_ERROR = "UNKNOWN_ERROR"

ABSTENTIONS = {INPUT_REJECTED, IMAGE_REJECTED}

STAGES = (
    "data_loading", "input_validation", "retrieval", "knowledge",
    "generation", "faithfulness", "output_validation", "logging", "metrics",
)

_STAGE_CATEGORY = {
    "data_loading": DATA_LOADING_ERROR,
    "input_validation": PREPROCESSING_ERROR,
    "retrieval": RETRIEVAL_ERROR,
    "knowledge": KNOWLEDGE_ERROR,
    "generation": GENERATION_ERROR,
    "faithfulness": METRIC_CALCULATION_ERROR,
    "output_validation": INVALID_OUTPUT,
    "logging": LOGGING_ERROR,
    "metrics": METRIC_CALCULATION_ERROR,
}


def classify_exception(exc: BaseException, stage: str) -> str:
    """Guard refusals by type; everything else by the stage it was raised in."""
    if isinstance(exc, NonMedicalInputError):
        return INPUT_REJECTED
    if isinstance(exc, NonChestImageError):
        return IMAGE_REJECTED
    if isinstance(exc, NonMedicalOutputError):
        return INVALID_OUTPUT
    return _STAGE_CATEGORY.get(stage, UNKNOWN_ERROR)


def classify_completed(out):
    """
    A pipeline run that returned can still be unusable. Returns
    (category, stage) for such runs, or None if the output can be scored.
    """
    has_evidence = bool(
        (out.visual and any(str(r).strip() for r in out.visual.retrieved_reports))
        or (out.text and (out.text.reranked_reports or out.text.retrieved_reports))
    )
    if not has_evidence:
        return EMPTY_RETRIEVAL, "retrieval"
    if out.summary == "GENERATION_FAILED":
        return GENERATION_ERROR, "generation"
    if not isinstance(out.summary, str) or not out.summary.strip():
        return INVALID_OUTPUT, "output_validation"
    if out.faithfulness is None:
        return METRIC_CALCULATION_ERROR, "faithfulness"
    return None


def _past(stage: str, target: str) -> bool:
    """True if `stage` comes after `target`, i.e. `target` completed usably."""
    if stage not in STAGES:
        return False
    return STAGES.index(stage) > STAGES.index(target)


def failure_record(case: dict, category: str, stage: str,
                   error: BaseException = None, pipeline_run_id: str = None,
                   error_type: str = None, message: str = None) -> dict:
    """
    `case` holds identifiers only (no report text). Pass the exception, or
    error_type/message when the pipeline reported an error without raising.
    Success flags mean the stage finished with usable output, so
    EMPTY_RETRIEVAL has retrieval_succeeded=False even though the search ran.
    """
    if error is not None:
        error_type, message = type(error).__name__, str(error)
    return {
        **case,
        "category": category,
        "stage": stage,
        "error_type": error_type,
        "error_message": str(message)[:300] if message else None,
        "retrieval_succeeded": _past(stage, "retrieval"),
        "generation_succeeded": _past(stage, "generation"),
        "metric_succeeded": False,
        "pipeline_run_id": pipeline_run_id,
    }


def append_jsonl(path: str, record: dict) -> None:
    """Append one record and flush, so a crash mid-run keeps earlier cases."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def summarize_failures(failures: list) -> dict:
    by_cat = Counter(f["category"] for f in failures)
    abstained = sum(n for c, n in by_cat.items() if c in ABSTENTIONS)
    return {
        "by_category": dict(sorted(by_cat.items())),
        "abstained": abstained,
        "errors": sum(by_cat.values()) - abstained,
    }
