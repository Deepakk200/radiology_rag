"""Study-grouped split and index/test leakage checks."""
import os
import tempfile
import unittest

import numpy as np
import pandas as pd

import config
from shared.split_integrity import (
    assert_disjoint,
    check_index_test_integrity,
    grouped_split,
    ids_sha256,
)


def synthetic_studies(n_groups=200):
    """Studies with 1-3 images each (like IU's multi-frontal studies), ~1/3 normal."""
    rows = []
    for g in range(n_groups):
        for k in range(1 + g % 3):
            rows.append({"uid": g, "image_id": f"{g}_{k}", "is_normal": g % 3 == 0})
    return pd.DataFrame(rows)


class TestGroupedSplit(unittest.TestCase):
    def test_no_study_in_both_splits(self):
        index_df, test_df = grouped_split(synthetic_studies(), "uid", "is_normal", 0.2, seed=42)
        self.assertEqual(set(index_df.uid) & set(test_df.uid), set())
        self.assertEqual(set(index_df.image_id) & set(test_df.image_id), set())
        self.assertEqual(len(index_df) + len(test_df), len(synthetic_studies()))

    def test_test_fraction_and_strata_roughly_preserved(self):
        df = synthetic_studies()
        _, test_df = grouped_split(df, "uid", "is_normal", 0.2, seed=42)
        self.assertAlmostEqual(test_df.uid.nunique() / df.uid.nunique(), 0.2, delta=0.05)
        self.assertAlmostEqual(test_df.is_normal.mean(), df.is_normal.mean(), delta=0.1)

    def test_same_seed_same_split(self):
        a = grouped_split(synthetic_studies(), "uid", "is_normal", 0.2, seed=42)[1]
        b = grouped_split(synthetic_studies(), "uid", "is_normal", 0.2, seed=42)[1]
        self.assertEqual(list(a.image_id), list(b.image_id))

    def test_different_seed_different_split(self):
        a = grouped_split(synthetic_studies(), "uid", "is_normal", 0.2, seed=42)[1]
        b = grouped_split(synthetic_studies(), "uid", "is_normal", 0.2, seed=7)[1]
        self.assertNotEqual(set(a.uid), set(b.uid))

    def test_overlap_assertion_fires(self):
        with self.assertRaisesRegex(AssertionError, "LEAKAGE: 1 uid"):
            assert_disjoint([1, 2], [2, 3], "uid")

    def test_ids_digest_is_order_independent(self):
        self.assertEqual(ids_sha256(["b", "a"]), ids_sha256(["a", "b"]))
        self.assertNotEqual(ids_sha256(["a"]), ids_sha256(["a", "b"]))


class TestIndexTestIntegrity(unittest.TestCase):
    """Tiny on-disk fixture: study 1 has two frontal images (1_a indexed, 1_b in test)."""

    def make(self, test_ids, corpus=None, indexed=("1_a", "2_a"), test_impression="Normal."):
        d = tempfile.mkdtemp()
        p = lambda name: os.path.join(d, name)
        pd.DataFrame({"uid": [1, 1, 2, 3], "filename": ["1_a.png", "1_b.png", "2_a.png", "3_a.png"],
                      "projection": ["Frontal"] * 4}).to_csv(p("proj.csv"), index=False)
        pd.DataFrame({"image_id": ["1_a", "2_a"], "findings": ["Lungs clear.", "Cardiomegaly."],
                      "impression": ["Normal.", "Big heart."]}).to_csv(p("index.csv"), index=False)
        pd.DataFrame({"image_id": test_ids, "report_text": ["Lungs clear."] * len(test_ids),
                      "impression": [test_impression] * len(test_ids)}).to_csv(p("test.csv"), index=False)
        np.save(p("img.npy"), np.array([f"data\\images\\{i}.png" for i in indexed]))  # Windows-style paths
        np.save(p("txt.npy"), np.array(corpus or ["Lungs clear.", "Cardiomegaly."], dtype=object))
        return check_index_test_integrity(p("index.csv"), p("test.csv"), p("img.npy"),
                                          p("txt.npy"), p("proj.csv"))

    def test_clean_split_has_no_violations(self):
        r = self.make(["3_a"])
        self.assertEqual((r["image_overlap"], r["study_overlap"]), (0, 0))
        self.assertEqual(r["violations"], [])

    def test_sibling_image_counts_as_study_overlap(self):
        r = self.make(["1_b", "3_a"])
        self.assertEqual(r["image_overlap"], 0)       # the old image-level check saw nothing
        self.assertEqual(r["study_overlap"], 1)
        self.assertTrue(any("study" in v for v in r["violations"]))

    def test_stale_text_index_detected(self):
        r = self.make(["3_a"], corpus=["Lungs clear."])
        self.assertFalse(r["text_index_matches_index_csv"])
        self.assertTrue(any("text index is stale" in v for v in r["violations"]))

    def test_stale_image_index_detected(self):
        r = self.make(["3_a"], indexed=("1_a",))
        self.assertFalse(r["image_index_matches_index_csv"])
        self.assertTrue(any("image index is stale" in v for v in r["violations"]))

    def test_reference_impressions_in_corpus_are_counted(self):
        r = self.make(["3_a"], test_impression="Cardiomegaly.")
        self.assertEqual(r["eval_impressions_verbatim_in_text_corpus"], 1)
        self.assertEqual(r["eval_findings_verbatim_in_text_corpus"], 1)
        self.assertEqual(r["violations"], [])         # different study: reported, not leakage


def _real(*paths):
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        raise unittest.SkipTest(f"data not present: {missing}")
    return paths


class TestRealData(unittest.TestCase):
    """Integration on the local IU data (skipped when the data is absent)."""

    def test_current_split_and_indexes_have_no_leakage(self):
        r = check_index_test_integrity(*_real(config.INDEX_CSV, config.TEST_CSV, config.IMG_PATHS_NPY,
                                              config.TXT_REPORTS_NPY, config.INDIANA_PROJ_CSV))
        self.assertEqual(r["violations"], [], r)

    def test_previous_image_level_split_had_38_overlapping_studies(self):
        r = check_index_test_integrity(*_real(
            "data/index_set.v1_image_level.csv", "data/test_set.v1_image_level.csv",
            "agent1_visual/index/image_paths.v1_image_level.npy",
            "agent2_text/index/reports_list.v1_image_level.npy", config.INDIANA_PROJ_CSV))
        self.assertEqual(r["image_overlap"], 0)
        self.assertEqual(r["study_overlap"], 38)

    def test_saved_split_files_carry_study_ids(self):
        idx = pd.read_csv(_real(config.INDEX_CSV)[0])
        test = pd.read_csv(_real(config.TEST_CSV)[0])
        self.assertIn("uid", idx.columns)
        assert_disjoint(idx.uid, test.uid, "uid")


if __name__ == "__main__":
    unittest.main()
