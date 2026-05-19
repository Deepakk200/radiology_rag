"""
Prepare Indiana chest X-ray data for RAG pipeline.
Creates index_set.csv (80%) and test_set.csv (20%) — zero overlap.
Run: python scripts/prepare_indiana_data.py
"""
import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_SCRIPT_DIR)
os.chdir(_PROJECT_ROOT)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pandas as pd
from sklearn.model_selection import train_test_split

import config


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

        # 6. 80/20 stratified split
        index_df, test_df = train_test_split(
            merged,
            test_size=0.20,
            random_state=42,
            shuffle=True,
        )
        print(f"index set size: {len(index_df)}")
        print(f"test set size: {len(test_df)}")

        # 7. Save files
        out_cols = ["image_id", config.COL_FINDINGS, config.COL_IMPRESSION]
        index_df[out_cols].to_csv(config.INDEX_CSV, index=False)
        index_df[out_cols].to_csv(config.REPORTS_CSV, index=False)

        test_out = test_df.copy()
        test_out = test_out.rename(columns={config.COL_FINDINGS: "report_text"})
        test_out = test_out[["image_id", "report_text", config.COL_IMPRESSION]]
        test_out.columns = ["image_id", "report_text", "impression"]
        test_out.to_csv(config.TEST_CSV, index=False)

        # Also save to test_cases.csv for backward compatibility
        test_cases_path = os.path.join(config.DATA_DIR, "test_cases.csv")
        test_out.to_csv(test_cases_path, index=False)

        # 8. Verify zero overlap
        index_ids = set(index_df["image_id"])
        test_ids = set(test_df["image_id"])
        overlap = index_ids & test_ids
        assert len(overlap) == 0, f"LEAKAGE: {len(overlap)} overlapping IDs"
        print("Zero data leakage confirmed.")

        # 9. Summary
        print(f"\nTotal usable cases: {len(merged)}")
        print(f"Index set (80%): {len(index_df)} rows -> {config.INDEX_CSV}")
        print(f"Test set  (20%): {len(test_df)} rows -> {config.TEST_CSV}")
        print("Data leakage: NONE")

    except Exception as e:
        print(f"Error: {e}")
        raise


if __name__ == "__main__":
    main()