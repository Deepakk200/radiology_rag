"""CheXpert label detector: per-mention scoring, negation scope, matching, No Finding rule."""
import unittest

from agent4_summarize import label_detector as ld


def status(text, label):
    return ld.detect_labels(text)[label]["status"]


def positives(text):
    return {k for k, v in ld.detect_labels(text).items() if v["status"] != "ABSENT"}


class TestDetection(unittest.TestCase):
    def test_single_clear_mention_is_confirmed(self):
        # Old bug: 1/len(keywords) per hit -> "Cardiomegaly noted." scored 0.25 -> ABSENT.
        self.assertEqual(status("Cardiomegaly noted.", "Cardiomegaly"), "CONFIRMED")
        self.assertEqual(status("Large pleural effusion.", "Pleural Effusion"), "CONFIRMED")

    def test_matching_is_case_insensitive(self):
        for text in ["CARDIOMEGALY.", "Cardiomegaly.", "cardiomegaly."]:
            with self.subTest(text=text):
                self.assertEqual(status(text, "Cardiomegaly"), "CONFIRMED")

    def test_negation_in_same_sentence(self):
        self.assertEqual(status("No pleural effusion.", "Pleural Effusion"), "ABSENT")
        self.assertEqual(status("There is no evidence of pneumothorax.", "Pneumothorax"), "ABSENT")

    def test_negation_does_not_cross_sentences(self):
        # Old bug: the 80-char window let "No pneumothorax." negate the next sentence.
        self.assertEqual(status("No pneumothorax. Cardiomegaly noted.", "Cardiomegaly"), "CONFIRMED")

    def test_post_negation(self):
        self.assertEqual(status("Pneumothorax is not seen.", "Pneumothorax"), "ABSENT")

    def test_hedged_mentions_are_borderline(self):
        self.assertEqual(status("Possible pneumonia.", "Pneumonia"), "BORDERLINE")
        self.assertEqual(status("Pneumonia cannot be excluded.", "Pneumonia"), "BORDERLINE")
        self.assertEqual(status("Pneumonia not ruled out.", "Pneumonia"), "BORDERLINE")

    def test_later_positive_mention_counts(self):
        # Old bug: only the first occurrence of each keyword was checked.
        text = "No effusion on the left. Small right pleural effusion."
        self.assertEqual(status(text, "Pleural Effusion"), "CONFIRMED")

    def test_keywords_match_whole_words_only(self):
        self.assertEqual(status("Trachea is midline.", "Support Devices"), "ABSENT")   # "line"
        self.assertEqual(status("Massive hiatal hernia.", "Lung Lesion"), "ABSENT")    # "mass"


class TestNoFinding(unittest.TestCase):
    def test_normal_report_is_only_no_finding(self):
        self.assertEqual(positives("No acute cardiopulmonary disease. Lungs are clear."), {"No Finding"})

    def test_no_finding_absent_when_pathology_present(self):
        p = positives("No acute disease. Mild cardiomegaly.")
        self.assertIn("Cardiomegaly", p)
        self.assertNotIn("No Finding", p)

    def test_no_finding_absent_when_pathology_only_possible(self):
        self.assertNotIn("No Finding", positives("Possible pneumonia."))

    def test_support_devices_do_not_cancel_no_finding(self):
        self.assertEqual(positives("Pacemaker in place. Lungs are clear."), {"Support Devices", "No Finding"})

    def test_prompt_lists_confirmed_finding(self):
        prompt = ld.format_labels_for_prompt(ld.detect_labels("Cardiomegaly noted."))
        self.assertIn("CONFIRMED: Cardiomegaly", prompt)


class TestRobustness(unittest.TestCase):
    def test_malformed_input_returns_all_absent(self):
        for bad in [None, "", 123, ["Cardiomegaly"]]:
            with self.subTest(text=bad):
                result = ld.detect_labels(bad)
                self.assertEqual(set(result), set(ld.CHEXPERT_LABELS))
                self.assertTrue(all(v["status"] == "ABSENT" for v in result.values()))

    def test_deterministic_without_cache(self):
        text = "Possible right lower lobe opacity. Mild cardiomegaly. No pneumothorax."
        ld._score_cache.clear()
        first = ld.detect_labels(text)
        ld._score_cache.clear()
        self.assertEqual(first, ld.detect_labels(text))
        self.assertTrue(ld.check_consistency(text, n_runs=3)["consistent"])


if __name__ == "__main__":
    unittest.main()
