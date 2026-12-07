"""
Configuration for radiology RAG pipeline.
Indiana University chest X-ray dataset (Kaggle).

CHANGES FROM ORIGINAL:
    1. GROQ_TEMPERATURE   0.1 → 0
       Why: temperature > 0 means different tokens each run → disease
       detections flip. temperature=0 forces greedy decoding = fully
       deterministic output for the same prompt every time.

    2. GROQ_MAX_TOKENS    400 → 1024
       Why: 400 tokens is too short for structured JSON with 5 fields
       (impression + plain_english + key_findings + confidence +
       evidence_source). Truncation mid-JSON causes parse failures which
       trigger the fallback model → different model = different output =
       another source of inconsistency.

    3. GROQ_SEED           (NEW)
       Why: Groq API supports a seed parameter. Same seed + temperature=0
       = byte-identical output for identical input. Added as a constant
       here so it can be passed to ChatGroq(model_kwargs={"seed": GROQ_SEED}).

    4. LABEL_ABSENT_THRESHOLD / LABEL_CONFIRMED_THRESHOLD  (NEW)
       Why: these are the dead-zone thresholds used in label_detector.py.
       Keeping them in config.py makes them easy to tune for ablation
       experiments (vary threshold → measure flip rate → paper table).
"""
import os

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_DIR            = os.path.join("data")
IMAGES_DIR          = os.path.join(DATA_DIR, "images")
REPORTS_CSV         = os.path.join(DATA_DIR, "reports.csv")
INDEX_CSV           = os.path.join(DATA_DIR, "index_set.csv")
TEST_CSV            = os.path.join(DATA_DIR, "test_set.csv")
INDIANA_REPORTS_CSV = os.path.join(DATA_DIR, "indiana_reports.csv")
INDIANA_PROJ_CSV    = os.path.join(DATA_DIR, "indiana_projections.csv")
RADLEX_CSV          = os.path.join(DATA_DIR, "radlex_terms.csv")
SPLIT_INFO_JSON     = os.path.join(DATA_DIR, "split_info.json")
MLFLOW_DIR          = os.path.join("mlflow_runs")

# ── Reproducibility ───────────────────────────────────────────────────────────
# Single seed for the data split and LLM sampling.
SEED = 42

# ── Agent 1 — BiomedCLIP ──────────────────────────────────────────────────────
# BiomedCLIP: pretrained on 15M biomedical image-text pairs
BIOVIL_MODEL    = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
BIOVIL_PRETRAINED = "openai"
IMG_INDEX_PATH  = os.path.join("agent1_visual", "index", "image_index.faiss")
IMG_PATHS_NPY   = os.path.join("agent1_visual", "index", "image_paths.npy")
IMG_EMB_DIM     = 512

# ── Agent 2 — CXR-BERT + reranker ─────────────────────────────────────────────
TEXT_MODEL      = "microsoft/BiomedVLP-CXR-BERT-specialized"
RERANKER_MODEL  = "cross-encoder/ms-marco-MiniLM-L-6-v2"
TXT_INDEX_PATH  = os.path.join("agent2_text", "index", "text_index.faiss")
TXT_REPORTS_NPY = os.path.join("agent2_text", "index", "reports_list.npy")

# ── Agent 3 — scispaCy + RadLex ───────────────────────────────────────────────
SCISPACY_MODEL  = "en_core_sci_sm"
SAPBERT_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
RAD_INDEX_PATH  = os.path.join("agent3_knowledge", "index", "radlex_index.faiss")
RAD_TERMS_NPY   = os.path.join("agent3_knowledge", "index", "radlex_terms.npy")

# ── Agent 4 — LangChain + Groq ────────────────────────────────────────────────
GROQ_MODEL_PRIMARY  = "llama-3.1-8b-instant"
GROQ_MODEL_FALLBACK = "llama-3.3-70b-versatile"

# CHANGED: 0.1 → 0
# temperature=0 = greedy decoding = deterministic output every run.
# temperature > 0 samples different tokens each run → disease detection flips.
# For structured JSON (RadiologyImpression schema) this also improves
# parse reliability — no creative token choices that break JSON format.
GROQ_TEMPERATURE = 0

# CHANGED: 400 → 1024
# 400 tokens was too short for 5-field JSON output.
# Truncation caused JSON parse failures → fallback model used →
# different model output → inconsistency across runs.
# 1024 comfortably fits the full RadiologyImpression JSON.
GROQ_MAX_TOKENS = 1024

# NEW: seed for reproducibility
# Pass this to ChatGroq: ChatGroq(..., model_kwargs={"seed": GROQ_SEED})
# Same seed + temperature=0 = identical output for identical input.
GROQ_SEED = SEED

# ── NLI Faithfulness ──────────────────────────────────────────────────────────
NLI_MODEL           = "cross-encoder/nli-MiniLM2-L6-H768"
CLINICALBERT_MODEL  = "emilyalsentzer/Bio_ClinicalBERT"

# A sentence is SUPPORTED if any retrieved report entails it with P >= this,
# CONTRADICTED if not supported and any report contradicts it with P >= this.
NLI_SUPPORT_THRESHOLD       = 0.5
NLI_CONTRADICTION_THRESHOLD = 0.5
# A case is faithful only if no sentence is contradicted and this fraction of
# sentences is supported (1.0 = every sentence must be supported).
FAITHFULNESS_MIN_SUPPORT    = 1.0

# ── Retrieval settings ────────────────────────────────────────────────────────
TOP_K_VISUAL        = 10
TOP_K_TEXT_INITIAL  = 20
TOP_K_TEXT_RERANKED = 5
TOP_K_KNOWLEDGE     = 3

# ── Label detector thresholds (used in label_detector.py) ────────────────────
# NEW: moved here so they are easy to tune for ablation experiments.
#
# Below ABSENT     → ABSENT     (not detected)
# Between thresholds → BORDERLINE (possible — never flips)
# Above CONFIRMED  → CONFIRMED  (detected)
#
# Ablation idea: vary LABEL_CONFIRMED_THRESHOLD from 0.45 to 0.70,
# measure flip rate and faithfulness score → paper Table 2.
LABEL_ABSENT_THRESHOLD    = 0.35
LABEL_CONFIRMED_THRESHOLD = 0.55

# ── Indiana CSV column names ──────────────────────────────────────────────────
COL_UID        = "uid"
COL_FINDINGS   = "findings"
COL_IMPRESSION = "impression"
COL_PROJECTION = "projection"

# ── Data split ────────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.80


# ── Path validator ────────────────────────────────────────────────────────────
def validate_paths():
    """
    Check that all required paths exist.
    Prints [OK] if exists, [X] if missing.
    Returns True only if ALL exist.
    """
    required = [
        REPORTS_CSV,
        INDEX_CSV,
        TEST_CSV,
        RADLEX_CSV,
        IMG_INDEX_PATH,
        IMG_PATHS_NPY,
        TXT_INDEX_PATH,
        TXT_REPORTS_NPY,
        RAD_INDEX_PATH,
        RAD_TERMS_NPY,
    ]
    all_ok = True
    for path in required:
        if os.path.exists(path):
            print(f"  [OK] {path}")
        else:
            print(f"  [X]  {path}")
            all_ok = False
    return all_ok