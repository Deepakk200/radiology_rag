"""
Prepare RadLex ontology for RAG pipeline.
Filters and flags radiology-relevant terms.
Run: python scripts/prepare_radlex.py
"""
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
os.chdir(_PROJECT_ROOT)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pandas as pd

import config

RADIOLOGY_KEYWORDS = [
    "lung", "chest", "cardiac", "pleural", "pulmonary",
    "pneumo", "effusion", "nodule", "opacity", "infiltrate",
    "consolidat", "atelecta", "cardiomegaly", "trachea",
    "bronch", "mediastin", "diaphragm", "rib", "vertebr",
    "fracture", "mass", "lesion", "tumor", "adenopathy",
]


def main():
    try:
        # 1. Read radlex_terms.csv
        df = pd.read_csv(config.RADLEX_CSV)
        print(f"shape: {df.shape}")
        print(f"columns: {list(df.columns)}")

        if "term" not in df.columns:
            print("Expected 'term' column. Available:", list(df.columns))
            sys.exit(1)

        before = len(df)

        # 2. Filter English-only
        mask = df["term"].astype(str).str.match(
            r"^[a-zA-Z0-9\s\-/(),\.]+$", na=False
        )
        df = df[mask]
        after_en = len(df)
        print(f"before English filter: {before}, after: {after_en}")

        # 3. Remove terms shorter than 3 characters
        df = df[df["term"].astype(str).str.len() >= 3]

        # 4. Drop duplicate terms (keep first)
        df = df.drop_duplicates(subset=["term"], keep="first")

        # 5. Flag radiology-relevant terms
        def is_radiology(term):
            t = str(term).lower()
            return any(kw in t for kw in RADIOLOGY_KEYWORDS)

        df["is_radiology"] = df["term"].apply(is_radiology)
        rad_count = df["is_radiology"].sum()
        print(f"radiology-relevant terms: {rad_count}")

        # 6. Save
        df.to_csv(config.RADLEX_CSV, index=False)
        print(f"final row count: {len(df)}")
        print(f"radiology-relevant count: {rad_count}")

        sample = df[df["is_radiology"]]["term"].head(15).tolist()
        print("sample radiology-relevant terms:")
        for t in sample:
            print(f"  {t}")

        # 7. Sanity check
        queries = [
            "pneumonia",
            "consolidation",
            "pleural effusion",
            "cardiomegaly",
            "atelectasis",
            "pulmonary nodule",
        ]
        terms_lower = df["term"].astype(str).str.lower()
        print("\nSanity check:")
        for q in queries:
            found = (terms_lower == q.lower()).any()
            status = "FOUND" if found else "NOT FOUND"
            print(f"  {q}: {status}")

    except Exception as e:
        print(f"Error: {e}")
        raise


if __name__ == "__main__":
    main()
