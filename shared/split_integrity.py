"""
Study-grouped train/test split and index/test leakage checks (IU chest X-ray).

The IU dataset (Kaggle release) has NO patient identifier. `uid` identifies
one study: one report with 1-4 frontal images. Grouping by uid keeps every
image of a study on the same side of the split. It cannot stop one patient's
*different* studies from landing in both splits; that needs a patient ID the
dataset does not provide.
"""
import hashlib
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PATIENT_ID_NOTE = (
    "unavailable: the IU X-ray dataset has no patient identifier, so "
    "patient-level overlap cannot be measured or ruled out"
)

OVERLAP_POLICY = (
    "image and study overlap between the retrieval index and the evaluation "
    "set is leakage and not permitted; identical report text from different "
    "studies (templated normal reports) is permitted and only reported"
)


def grouped_split(df, group_col, strata_col, test_size, seed):
    """Hold out one fold of a StratifiedGroupKFold: group-disjoint, strata-balanced."""
    sgkf = StratifiedGroupKFold(
        n_splits=round(1 / test_size), shuffle=True, random_state=seed
    )
    train_idx, test_idx = next(sgkf.split(df, df[strata_col], groups=df[group_col]))
    index_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
    assert_disjoint(index_df[group_col], test_df[group_col], group_col)
    return index_df, test_df


def assert_disjoint(a, b, name):
    overlap = set(a) & set(b)
    if overlap:
        raise AssertionError(
            f"LEAKAGE: {len(overlap)} {name} value(s) in both splits, "
            f"e.g. {sorted(map(str, overlap))[:5]}"
        )


def ids_sha256(ids) -> str:
    """Order-independent fingerprint of a split's IDs, for provenance."""
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode()).hexdigest()


def describe_split(df, group_col, strata_col) -> dict:
    return {
        "images": int(len(df)),
        "studies": int(df[group_col].nunique()),
        f"{strata_col}_fraction": round(float(df[strata_col].mean()), 4),
    }


def _image_id_from_path(path) -> str:
    name = re.split(r"[\\/]", str(path))[-1]   # paths were saved on Windows
    return name[:-4] if name.endswith(".png") else name


def check_index_test_integrity(
    index_csv, test_csv, img_paths_npy, txt_reports_npy, projections_csv
) -> dict:
    """
    Compare what the FAISS indexes actually contain with the evaluation set.
    The text index stores no IDs, so its studies are taken from index_csv,
    which is only valid if the corpus matches index_csv (checked below).
    """
    index_df = pd.read_csv(index_csv)
    test_df = pd.read_csv(test_csv)
    proj = pd.read_csv(projections_csv)
    uid_of = dict(zip(proj["filename"].str.replace(".png", "", regex=False), proj["uid"]))

    indexed_images = [_image_id_from_path(p) for p in np.load(img_paths_npy, allow_pickle=True)]
    corpus = [str(t) for t in np.load(txt_reports_npy, allow_pickle=True)]
    expected_corpus = [
        t.strip() for t in index_df["findings"].fillna("").astype(str) if t.strip()
    ]

    index_ids = set(indexed_images) | set(index_df["image_id"].astype(str))
    test_ids = set(test_df["image_id"].astype(str))
    index_studies = {uid_of.get(i) for i in index_ids}
    test_studies = {uid_of.get(i) for i in test_ids}
    corpus_set = set(corpus) - {""}

    report = {
        "indexed_images": len(indexed_images),
        "indexed_studies": len(index_studies - {None}),
        "text_corpus_reports": len(corpus),
        "eval_images": len(test_ids),
        "eval_studies": len(test_studies - {None}),
        "ids_without_study": sum(uid_of.get(i) is None for i in index_ids | test_ids),
        "image_overlap": len(index_ids & test_ids),
        "study_overlap": len((index_studies & test_studies) - {None}),
        "patient_overlap": PATIENT_ID_NOTE,
        "image_index_matches_index_csv": set(indexed_images) == set(index_df["image_id"].astype(str)),
        "text_index_matches_index_csv": corpus == expected_corpus,
        # Target leakage check. Retrieval returns findings only, never the
        # impression column; with zero study overlap a verbatim hit can only
        # be another study's text, so it is reported, not treated as leakage.
        "eval_impressions_verbatim_in_text_corpus": int(
            test_df["impression"].fillna("").astype(str).str.strip().isin(corpus_set).sum()
        ),
        # Informational: the eval findings are the query; identical findings
        # from *other* studies are common boilerplate normal reports.
        "eval_findings_verbatim_in_text_corpus": int(
            test_df["report_text"].fillna("").astype(str).str.strip().isin(corpus_set).sum()
        ),
        "overlap_policy": OVERLAP_POLICY,
    }
    report["violations"] = integrity_violations(report)
    return report


def integrity_violations(report: dict) -> list:
    v = []
    if report["image_overlap"]:
        v.append(f"{report['image_overlap']} eval image(s) are also in the retrieval index")
    if report["study_overlap"]:
        v.append(f"{report['study_overlap']} eval study/studies also in the retrieval index "
                 "(re-run scripts/prepare_indiana_data.py)")
    if report["ids_without_study"]:
        v.append(f"{report['ids_without_study']} image id(s) have no study uid; overlap unverifiable")
    if not report["image_index_matches_index_csv"]:
        v.append("image index is stale (differs from index_set.csv); "
                 "rebuild: python -m agent1_visual.build_index")
    if not report["text_index_matches_index_csv"]:
        v.append("text index is stale (differs from index_set.csv findings); "
                 "rebuild: python -m agent2_text.build_index")
    return v
