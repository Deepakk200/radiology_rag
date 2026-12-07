"""
Prepare Indiana chest X-ray data for RAG pipeline.
Creates index_set.csv (~80%) and test_set.csv (~20%), split by STUDY (uid):
every frontal image of a study lands on the same side. Stratified by
normal/abnormal ('Problems' == 'normal'). Writes data/split_info.json.

The dataset has no patient identifier, so patient-level leakage (one patient,
two different studies) cannot be ruled out. See shared/split_integrity.py.

Previous version split per image, which put 38 studies (sibling frontal
images) in both the index and the test set.

Run: python scripts/prepare_indiana_data.py
"""
import json
import os
import sys
from datetime import datetime, timezone

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
os.chdir(_PROJECT_ROOT)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pandas as pd

import config
from shared.split_integrity import (
    PATIENT_ID_NOTE,
    assert_disjoint,
    describe_split,
    grouped_split,
    ids_sha256,
)


def main():
    try:
        # 1. Read both CSVs
        reports = pd.read_csv(config.INDIANA_REPORTS_CSV)
        proj = pd.read_csv(config.INDIANA_PROJ_CSV)
        print(f"reports shape: {reports.shape}")
        print(f"reports columns: {list(reports.columns)}")
        print(f"projections shape: {proj.shape}")
        print(f"projections columns: {list(proj.columns)}")

        if config.COL_FINDINGS not in reports.columns or config.COL_IMPRESSION not in reports.columns:
            print("Available reports columns:", list(reports.columns))
            sys.exit(1)
        if config.COL_UID not in proj.columns or "filename" not in proj.columns or config.COL_PROJECTION not in proj.columns:
            print("Available projections columns:", list(proj.columns))
            sys.exit(1)

        # 2. Filter projections to FRONTAL only
        frontal = proj[proj[config.COL_PROJECTION].str.upper() == "FRONTAL"]
        print(f"frontal count: {len(frontal)}")

        # 3. Merge reports + frontal on uid
        merged = reports.merge(
            frontal[[config.COL_UID, "filename"]],
            on=config.COL_UID,
            how="inner",
        )
        merged["image_id"] = merged["filename"].str.replace(".png", "", regex=False)
        print(f"merged count: {len(merged)}")

        # 4. Verify each image exists in data/images/
        def image_exists(row):
            p = os.path.join(config.IMAGES_DIR, row["filename"])
            return os.path.exists(p)

        mask = merged.apply(image_exists, axis=1)
        merged = merged[mask]
        kept = len(merged)
        dropped = len(reports.merge(frontal[[config.COL_UID, "filename"]], on=config.COL_UID, how="inner")) - kept
        print(f"kept count: {kept}, dropped count: {dropped}")

        # 5. Fill NaN, drop rows where BOTH findings AND impression empty
        merged = merged.copy()
        merged[config.COL_FINDINGS] = merged[config.COL_FINDINGS].fillna("")
        merged[config.COL_IMPRESSION] = merged[config.COL_IMPRESSION].fillna("")
        both_empty = (merged[config.COL_FINDINGS] == "") & (merged[config.COL_IMPRESSION] == "")
        merged = merged[~both_empty]

        # 6. Study-grouped, normal/abnormal-stratified split (deterministic seed)
        merged["is_normal"] = (
            merged["Problems"].fillna("").str.strip().str.lower().eq("normal")
        )
        index_df, test_df = grouped_split(
            merged,
            group_col=config.COL_UID,
            strata_col="is_normal",
            test_size=1 - config.TRAIN_RATIO,
            seed=config.SEED,
        )
        print(f"index set size: {len(index_df)}")
        print(f"test set size: {len(test_df)}")

        # 7. Verify zero overlap BEFORE writing anything
        assert_disjoint(index_df["image_id"], test_df["image_id"], "image_id")
        assert_disjoint(index_df[config.COL_UID], test_df[config.COL_UID], "study uid")

        # 8. Save files (uid appended last so existing column positions hold)
        out_cols = ["image_id", config.COL_FINDINGS, config.COL_IMPRESSION, config.COL_UID]
        index_df[out_cols].to_csv(config.INDEX_CSV, index=False)
        index_df[out_cols].to_csv(config.REPORTS_CSV, index=False)

        test_out = test_df[["image_id", config.COL_FINDINGS, config.COL_IMPRESSION, config.COL_UID]].copy()
        test_out.columns = ["image_id", "report_text", "impression", "uid"]
        test_out.to_csv(config.TEST_CSV, index=False)

        # Also save to test_cases.csv for backward compatibility
        test_cases_path = os.path.join(config.DATA_DIR, "test_cases.csv")
        test_out.to_csv(test_cases_path, index=False)

        # 9. Provenance record
        info = {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "method": "StratifiedGroupKFold, one fold held out as test",
            "group_column": f"{config.COL_UID} (study id)",
            "strata": "is_normal (Problems == 'normal')",
            "seed": config.SEED,
            "test_size": round(1 - config.TRAIN_RATIO, 4),
            "index": describe_split(index_df, config.COL_UID, "is_normal"),
            "test": describe_split(test_df, config.COL_UID, "is_normal"),
            "image_overlap": 0,
            "study_overlap": 0,
            "patient_overlap": PATIENT_ID_NOTE,
            "index_image_ids_sha256": ids_sha256(index_df["image_id"]),
            "test_image_ids_sha256": ids_sha256(test_df["image_id"]),
        }
        with open(config.SPLIT_INFO_JSON, "w") as f:
            json.dump(info, f, indent=2)

        # 10. Summary
        print(f"\nTotal usable cases: {len(merged)}")
        print(f"Index set: {info['index']} -> {config.INDEX_CSV}")
        print(f"Test set : {info['test']} -> {config.TEST_CSV}")
        print("Image overlap: 0 | Study overlap: 0 (asserted)")
        print(f"Patient overlap: {PATIENT_ID_NOTE}")
        print(f"Split info -> {config.SPLIT_INFO_JSON}")
        print("Rebuild the image and text indexes before evaluating.")

    except Exception as e:
        print(f"Error: {e}")
        raise


if __name__ == "__main__":
    main()
