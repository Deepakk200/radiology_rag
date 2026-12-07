"""Failure classification/persistence, per-case evaluation, malformed model output."""
import json
import math
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
from rouge_score import rouge_scorer

from evaluation import failures as F
from evaluation.evaluate import ROUGE_TYPES, run_case
from shared.data_format import (
    FaithfulnessResult, KnowledgeOutput, PipelineResult, TextOutput, VisualOutput,
)
from shared.image_validator import NonChestImageError
from shared.medical_validator import NonMedicalInputError, NonMedicalOutputError

ROUGE = rouge_scorer.RougeScorer(ROUGE_TYPES, use_stemmer=True)
GOOD_FAITH = FaithfulnessResult(is_faithful=True, status="OK", support_rate=1.0)


class FakeEncoder:
    def encode(self, texts):
        return np.array([[1.0, 0.0]] * len(texts))


class BrokenEncoder:
    def encode(self, texts):
        raise RuntimeError("encoder exploded")


def result(summary="No acute cardiopulmonary disease.", reports=("Lungs are clear.",), faith=GOOD_FAITH):
    return PipelineResult(
        summary=summary, faithfulness=faith, run_id="run1",
        text=TextOutput(reranked_reports=list(reports)) if reports else None,
        knowledge=KnowledgeOutput(extracted_entities=["lung"]),
    )


class FakePipe:
    """Mimics Pipeline.run: records the stage reached, then returns or raises."""
    def __init__(self, out=None, exc=None, stage="done"):
        self.out, self.exc, self.stage = out, exc, stage

    def run(self, image_path=None, report_text=None):
        self.last_stage = self.stage
        if self.exc:
            raise self.exc
        return self.out


def row(report_text="Heart size normal. Lungs clear.", impression="No acute disease.", uid=7):
    # image file does not exist -> text_only case
    return pd.Series({"image_id": "no_such_image", "report_text": report_text,
                      "impression": impression, "uid": uid})


def case(pipe, r=None, encoder=None):
    return run_case(pipe, 3, row() if r is None else r, ROUGE, encoder or FakeEncoder())


class TestClassification(unittest.TestCase):
    def test_guard_refusals_are_abstentions(self):
        self.assertEqual(F.classify_exception(NonMedicalInputError("x"), "input_validation"), F.INPUT_REJECTED)
        self.assertEqual(F.classify_exception(NonChestImageError(0.41), "retrieval"), F.IMAGE_REJECTED)
        self.assertEqual(F.summarize_failures(
            [{"category": F.INPUT_REJECTED}, {"category": F.IMAGE_REJECTED}, {"category": F.RETRIEVAL_ERROR}]),
            {"by_category": {F.IMAGE_REJECTED: 1, F.INPUT_REJECTED: 1, F.RETRIEVAL_ERROR: 1},
             "abstained": 2, "errors": 1})

    def test_other_errors_classified_by_stage(self):
        cases = {
            "input_validation": F.PREPROCESSING_ERROR,
            "retrieval": F.RETRIEVAL_ERROR,
            "knowledge": F.KNOWLEDGE_ERROR,
            "generation": F.GENERATION_ERROR,
            "faithfulness": F.METRIC_CALCULATION_ERROR,
            "logging": F.LOGGING_ERROR,
            "somewhere_else": F.UNKNOWN_ERROR,
        }
        for stage, expected in cases.items():
            with self.subTest(stage=stage):
                self.assertEqual(F.classify_exception(RuntimeError("boom"), stage), expected)
        self.assertEqual(F.classify_exception(NonMedicalOutputError("x"), "output_validation"), F.INVALID_OUTPUT)

    def test_completed_but_unusable_runs(self):
        self.assertIsNone(F.classify_completed(result()))
        self.assertEqual(F.classify_completed(result(reports=())), (F.EMPTY_RETRIEVAL, "retrieval"))
        self.assertEqual(F.classify_completed(result(summary="GENERATION_FAILED")), (F.GENERATION_ERROR, "generation"))
        self.assertEqual(F.classify_completed(result(summary="  ")), (F.INVALID_OUTPUT, "output_validation"))
        self.assertEqual(F.classify_completed(result(faith=None)), (F.METRIC_CALCULATION_ERROR, "faithfulness"))

    def test_visual_reports_that_are_all_empty_count_as_empty_retrieval(self):
        out = result(reports=())
        out.visual = VisualOutput(retrieved_reports=["", "  "])
        self.assertEqual(F.classify_completed(out)[0], F.EMPTY_RETRIEVAL)

    def test_stage_flags(self):
        expect = {  # stage -> (retrieval_succeeded, generation_succeeded)
            "data_loading": (False, False),
            "retrieval": (False, False),
            "knowledge": (True, False),
            "generation": (True, False),
            "faithfulness": (True, True),
            "metrics": (True, True),
            "unknown": (False, False),
        }
        for stage, (ret, gen) in expect.items():
            with self.subTest(stage=stage):
                rec = F.failure_record({"case_index": 0}, "X", stage)
                self.assertEqual((rec["retrieval_succeeded"], rec["generation_succeeded"]), (ret, gen))
                self.assertFalse(rec["metric_succeeded"])

    def test_error_message_truncated(self):
        rec = F.failure_record({}, "X", "retrieval", RuntimeError("a" * 1000))
        self.assertEqual(len(rec["error_message"]), 300)
        self.assertEqual(rec["error_type"], "RuntimeError")


class TestRunCase(unittest.TestCase):
    def test_success_is_scored(self):
        status, rec = case(FakePipe(out=result()))
        self.assertEqual(status, "ok")
        self.assertEqual(rec["input_mode"], "text_only")
        self.assertEqual(rec["study_id"], 7)
        self.assertTrue(rec["faithful"])
        self.assertEqual(rec["faith_support_rate"], 1.0)
        self.assertGreater(rec["rouge1"], 0)

    def test_pipeline_exception_records_stage_and_category(self):
        status, rec = case(FakePipe(exc=RuntimeError("faiss down"), stage="retrieval"))
        self.assertEqual(status, "failed")
        self.assertEqual((rec["category"], rec["stage"]), (F.RETRIEVAL_ERROR, "retrieval"))
        self.assertEqual(rec["error_message"], "faiss down")
        self.assertFalse(rec["retrieval_succeeded"])

    def test_guard_refusal_is_recorded_as_abstention(self):
        _, rec = case(FakePipe(exc=NonMedicalInputError("not radiology"), stage="input_validation"))
        self.assertEqual(rec["category"], F.INPUT_REJECTED)

    def test_exception_tagged_by_faithfulness_check(self):
        e = RuntimeError("nli oom")
        e.pipeline_stage = "faithfulness"
        _, rec = case(FakePipe(exc=e, stage="generation"))
        self.assertEqual((rec["category"], rec["stage"]), (F.METRIC_CALCULATION_ERROR, "faithfulness"))
        self.assertTrue(rec["generation_succeeded"])

    def test_generation_failed_is_not_scored(self):
        # Old bug: GENERATION_FAILED outputs were scored as successes in ROUGE/ClinicalBERT.
        status, rec = case(FakePipe(out=result(summary="GENERATION_FAILED")))
        self.assertEqual(status, "failed")
        self.assertEqual(rec["category"], F.GENERATION_ERROR)
        self.assertTrue(rec["retrieval_succeeded"])
        self.assertFalse(rec["generation_succeeded"])
        self.assertEqual(rec["pipeline_run_id"], "run1")

    def test_generation_error_message_is_recorded(self):
        # Old gap: Agent 4 swallowed the API error, leaving the failure reason empty.
        out = result(summary="GENERATION_FAILED")
        out.structured_output = {"error_type": "NotFoundError", "error": "404 model_not_found"}
        _, rec = case(FakePipe(out=out))
        self.assertEqual((rec["error_type"], rec["error_message"]), ("NotFoundError", "404 model_not_found"))

    def test_empty_retrieval_is_not_scored(self):
        _, rec = case(FakePipe(out=result(reports=())))
        self.assertEqual(rec["category"], F.EMPTY_RETRIEVAL)

    def test_metric_failure_is_recorded(self):
        status, rec = case(FakePipe(out=result()), encoder=BrokenEncoder())
        self.assertEqual(status, "failed")
        self.assertEqual((rec["category"], rec["stage"]), (F.METRIC_CALCULATION_ERROR, "metrics"))

    def test_no_inputs_is_data_loading_error(self):
        _, rec = case(FakePipe(out=result()), r=row(report_text=math.nan))
        self.assertEqual((rec["category"], rec["stage"]), (F.DATA_LOADING_ERROR, "data_loading"))

    def test_missing_reference_is_not_scored_against_nan(self):
        # Old code: str(NaN) == "nan" became the reference text.
        _, rec = case(FakePipe(out=result()), r=row(impression=math.nan))
        self.assertEqual(rec["category"], F.DATA_LOADING_ERROR)
        self.assertIn("reference", rec["error_message"])

    def test_failure_record_contains_no_report_text(self):
        _, rec = case(FakePipe(exc=RuntimeError("x"), stage="retrieval"))
        self.assertNotIn("Heart size normal", json.dumps(rec))


class TestPersistence(unittest.TestCase):
    def test_successes_kept_and_failures_persisted_per_case(self):
        d = tempfile.mkdtemp()
        scores, fails = os.path.join(d, "scores.jsonl"), os.path.join(d, "failures.jsonl")
        pipes = [FakePipe(out=result()),
                 FakePipe(exc=TimeoutError("groq timeout"), stage="generation"),
                 FakePipe(out=result())]
        for i, pipe in enumerate(pipes):
            status, rec = run_case(pipe, i, row(), ROUGE, FakeEncoder())
            F.append_jsonl(scores if status == "ok" else fails, rec)

        with open(scores) as f:
            ok = [json.loads(line) for line in f]
        with open(fails) as f:
            bad = [json.loads(line) for line in f]
        self.assertEqual([r["case_index"] for r in ok], [0, 2])
        self.assertEqual(len(bad), 1)
        self.assertEqual(bad[0]["case_index"], 1)
        self.assertEqual(bad[0]["category"], F.GENERATION_ERROR)
        self.assertEqual(bad[0]["error_type"], "TimeoutError")


class TestKeywordGuard(unittest.TestCase):
    """Keyword fallback of the input/output guard (used when the LLM guard is unavailable)."""

    def test_radiology_words_containing_signals_are_not_rejected(self):
        from shared.medical_validator import _keyword_is_medical
        # Old bug: substring match -> "opacity" ⊃ "city", "history" ⊃ "story", "films" ⊃ "film".
        for text in ["There is a right lower lobe opacity. No pleural effusion.",
                     "History of pneumonia. Lungs are clear bilaterally.",
                     "Compared with prior films, the heart size is stable."]:
            with self.subTest(text=text):
                self.assertTrue(_keyword_is_medical(text)[0], _keyword_is_medical(text)[1])

    def test_real_non_medical_text_still_rejected(self):
        from shared.medical_validator import _keyword_is_medical
        for text in ["Which city is the capital of France?", "Write me a poem about the weather."]:
            with self.subTest(text=text):
                self.assertFalse(_keyword_is_medical(text)[0])

    def test_fallback_refusal_says_which_guard_refused(self):
        from shared import medical_validator as mv
        with mock.patch.object(mv, "_llm_is_medical", return_value=(None, "LLM model unavailable")):
            with self.assertRaises(NonMedicalInputError) as ctx:
                mv.validate_medical_input("Write me a poem about the weather in this city.")
        self.assertIn("keyword fallback", str(ctx.exception))


class FakeChain:
    def __init__(self, out):
        self.out, self.calls = out, 0

    def invoke(self, args):
        self.calls += 1
        if isinstance(self.out, Exception):
            raise self.out
        return self.out


class TestMalformedModelOutput(unittest.TestCase):
    """SummarizeAgent.run with stubbed LLM chains (no API calls)."""

    def agent(self, primary, fallback, check=None):
        from agent4_summarize.summarize_agent import SummarizeAgent
        a = SummarizeAgent.__new__(SummarizeAgent)
        a.chain_primary, a.chain_fallback = FakeChain(primary), FakeChain(fallback)
        a.parser = SimpleNamespace(get_format_instructions=lambda: "")
        a.checked = []

        def default_check(impression, reports):
            a.checked.append(reports)
            return GOOD_FAITH

        a.checker = SimpleNamespace(check=check or default_check)
        return a

    def run_agent(self, a):
        with mock.patch("agent4_summarize.summarize_agent.time.sleep"):
            return a.run(t=TextOutput(reranked_reports=["The lungs are clear."]))

    def test_valid_output_checked_against_retrieved_reports_only(self):
        a = self.agent({"impression": "Lungs are clear."}, None)
        res, faith = self.run_agent(a)
        self.assertEqual(res["impression"], "Lungs are clear.")
        self.assertEqual(a.checked, [["The lungs are clear."]])   # not the prompt block
        self.assertEqual(a.chain_fallback.calls, 0)

    def test_malformed_primary_falls_back(self):
        for bad in [{"impression": ["a", "list"]}, {"impression": None}, {"other": "x"}, "plain text", ["x"]]:
            with self.subTest(output=bad):
                a = self.agent(bad, {"impression": "No acute disease."})
                res, faith = self.run_agent(a)
                self.assertEqual(res["impression"], "No acute disease.")
                self.assertEqual(a.chain_fallback.calls, 1)

    def test_both_malformed_gives_generation_failed(self):
        a = self.agent({"other": 1}, {"impression": "   "})
        res, faith = self.run_agent(a)
        self.assertEqual(res["impression"], "GENERATION_FAILED")
        self.assertIsNone(faith)
        self.assertEqual(res["error_type"], "ValueError")
        self.assertIn("invalid impression", res["error"])

    def test_labels_ignore_negation_free_term_lists(self):
        # Old input scanned the RadLex/entity lists, so a denied finding became CONFIRMED.
        a = self.agent({"impression": "x"}, None)
        _, _, labels, _ = a._build_evidence(
            t=TextOutput(reranked_reports=["No pleural effusion. Lungs are clear."]),
            k=KnowledgeOutput(extracted_entities=["pleural effusion"], matched_concepts=["pleural effusion"]),
        )
        confirmed = labels.split("\n")[0]
        self.assertIn("No Finding", confirmed)
        self.assertNotIn("Pleural Effusion", confirmed)

    def test_checker_error_does_not_trigger_fallback(self):
        def broken(impression, reports):
            raise RuntimeError("nli crashed")
        a = self.agent({"impression": "Lungs are clear."}, {"impression": "x"}, check=broken)
        with self.assertRaises(RuntimeError) as ctx:
            self.run_agent(a)
        self.assertEqual(ctx.exception.pipeline_stage, "faithfulness")
        self.assertEqual(a.chain_fallback.calls, 0)


if __name__ == "__main__":
    unittest.main()
