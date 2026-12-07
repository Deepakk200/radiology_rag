"""Faithfulness checker: support logic, label normalisation, empty/malformed input."""
import unittest

from agent4_summarize.faithfulness import (
    FaithfulnessChecker,
    normalize_nli_labels,
    split_sentences,
)
from shared.data_format import FaithfulnessResult

ENTAIL = {"entailment": 0.92, "neutral": 0.05, "contradiction": 0.03}
NEUTRAL = {"entailment": 0.04, "neutral": 0.93, "contradiction": 0.03}   # confident, but NOT support
CONTRA = {"entailment": 0.01, "neutral": 0.04, "contradiction": 0.95}


def fake_checker(table):
    """Checker with a stub NLI: table[(premise, hypothesis)] -> probs (default NEUTRAL)."""
    c = FaithfulnessChecker.__new__(FaithfulnessChecker)
    c.calls = []

    def probs(pairs):
        c.calls.append(list(pairs))
        return [table.get(pair, NEUTRAL) for pair in pairs]

    c._nli_probs = probs
    c._similarity = lambda a, b: 0.5
    return c


EVIDENCE = ["The lungs are clear.", "No pleural effusion."]


class TestSupport(unittest.TestCase):
    def test_all_sentences_supported_is_faithful(self):
        c = fake_checker({
            (EVIDENCE[0], "Lungs are clear."): ENTAIL,
            (EVIDENCE[1], "No effusion."): ENTAIL,
        })
        r = c.check("Lungs are clear. No effusion.", EVIDENCE)
        self.assertTrue(r.is_faithful)
        self.assertEqual(r.support_rate, 1.0)
        self.assertEqual(r.flagged_sentences, [])

    def test_confident_neutral_is_not_support(self):
        # Old bug: top-label confidence of "neutral 0.93" counted as 0.93 support.
        r = fake_checker({}).check("Mild cardiomegaly.", EVIDENCE)
        self.assertFalse(r.is_faithful)
        self.assertEqual(r.support_rate, 0.0)
        self.assertEqual(r.sentence_results[0]["label"], "unsupported")
        self.assertEqual(r.flagged_sentences, ["Mild cardiomegaly."])

    def test_contradicted_sentence_is_flagged(self):
        # Old bug: "contradiction" != "CONTRADICTION", so nothing was ever flagged.
        r = fake_checker({(EVIDENCE[1], "Large pleural effusion."): CONTRA}).check(
            "Large pleural effusion.", EVIDENCE)
        self.assertFalse(r.is_faithful)
        self.assertEqual(r.contradiction_rate, 1.0)
        self.assertEqual(r.sentence_results[0]["label"], "contradicted")
        self.assertIn("Large pleural effusion.", r.flagged_sentences)

    def test_support_from_any_single_report_counts(self):
        r = fake_checker({(EVIDENCE[1], "No effusion."): ENTAIL}).check("No effusion.", EVIDENCE)
        self.assertTrue(r.is_faithful)

    def test_partial_support_is_not_faithful(self):
        r = fake_checker({(EVIDENCE[0], "Lungs are clear."): ENTAIL}).check(
            "Lungs are clear. Mild cardiomegaly.", EVIDENCE)
        self.assertEqual(r.support_rate, 0.5)
        self.assertFalse(r.is_faithful)
        self.assertEqual(r.flagged_sentences, ["Mild cardiomegaly."])

    def test_each_sentence_scored_against_each_report_as_pairs(self):
        c = fake_checker({})
        c.check("A b c. D e f.", EVIDENCE)
        self.assertEqual(c.calls[0], [
            (EVIDENCE[0], "A b c."), (EVIDENCE[1], "A b c."),
            (EVIDENCE[0], "D e f."), (EVIDENCE[1], "D e f."),
        ])


class TestEmptyAndMalformed(unittest.TestCase):
    def test_empty_predictions_score_zero(self):
        for pred in ["", "   ", None, "GENERATION_FAILED", ["not", "a", "string"], "...."]:
            with self.subTest(pred=pred):
                c = fake_checker({})
                r = c.check(pred, EVIDENCE)
                self.assertEqual(r.status, "EMPTY_PREDICTION")
                self.assertFalse(r.is_faithful)
                self.assertEqual(r.support_rate, 0.0)
                self.assertEqual(c.calls, [])  # never reaches the NLI model

    def test_empty_evidence_scores_zero(self):
        for ev in [[], ["", "   "], None, [None, 3]]:
            with self.subTest(evidence=ev):
                r = fake_checker({}).check("Lungs are clear.", ev)
                self.assertEqual(r.status, "EMPTY_EVIDENCE")
                self.assertFalse(r.is_faithful)
                self.assertEqual(r.support_rate, 0.0)
                self.assertEqual(r.flagged_sentences, ["Lungs are clear."])

    def test_string_evidence_is_one_passage_not_characters(self):
        c = fake_checker({})
        c.check("Lungs are clear.", "The lungs are clear.")
        self.assertEqual(c.calls[0], [("The lungs are clear.", "Lungs are clear.")])

    def test_default_result_is_not_faithful(self):
        self.assertFalse(FaithfulnessResult().is_faithful)


class TestLabelNormalisation(unittest.TestCase):
    def test_lowercase_labels_in_class_index_order(self):
        self.assertEqual(
            normalize_nli_labels({0: "contradiction", 1: "entailment", 2: "neutral"}),
            ["contradiction", "entailment", "neutral"])

    def test_uppercase_and_mixed_case_labels_match(self):
        self.assertEqual(
            normalize_nli_labels({"2": "Neutral", "0": "CONTRADICTION", "1": " Entailment "}),
            ["contradiction", "entailment", "neutral"])

    def test_malformed_labels_rejected(self):
        for bad in [
            {0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},
            {0: "entailment", 1: "neutral"},
            {0: "entailment", 1: "entailment", 2: "neutral"},
            {0: "entailment", 1: "neutral", 2: "contradiction", 3: "other"},
        ]:
            with self.subTest(labels=bad), self.assertRaises(ValueError):
                normalize_nli_labels(bad)


class TestSentenceSplit(unittest.TestCase):
    def test_split_keeps_decimals_and_newlines(self):
        self.assertEqual(
            split_sentences("Mild cardiomegaly. 2.5 cm nodule in the right lung.\nNo effusion"),
            ["Mild cardiomegaly.", "2.5 cm nodule in the right lung.", "No effusion"])

    def test_no_sentences_without_letters(self):
        self.assertEqual(split_sentences(" . 1. "), [])


class TestRealNLIModel(unittest.TestCase):
    """Integration: the actual cross-encoder, label mapping and pairing. Skips if unavailable."""

    @classmethod
    def setUpClass(cls):
        try:
            from sentence_transformers import CrossEncoder
            import config
            cls.checker = FaithfulnessChecker.__new__(FaithfulnessChecker)
            cls.checker.nli = CrossEncoder(config.NLI_MODEL)
            cls.checker.nli_labels = normalize_nli_labels(cls.checker.nli.config.id2label)
            cls.checker._similarity = lambda a, b: 0.0
        except Exception as e:  # model not cached / no network
            raise unittest.SkipTest(f"NLI model unavailable: {e}")

    def test_real_model_labels_are_the_expected_set(self):
        self.assertEqual(set(self.checker.nli_labels), {"entailment", "neutral", "contradiction"})

    def test_real_model_supports_and_contradicts(self):
        ev = ["The lungs are clear. No pleural effusion. Heart size normal."]
        good = self.checker.check("No pleural effusion.", ev)
        bad = self.checker.check("Large pleural effusion is present.", ev)
        self.assertTrue(good.is_faithful, good.sentence_results)
        self.assertFalse(bad.is_faithful)
        self.assertEqual(bad.sentence_results[0]["label"], "contradicted", bad.sentence_results)


if __name__ == "__main__":
    unittest.main()
