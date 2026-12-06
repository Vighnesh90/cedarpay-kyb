"""CedarGuard uses balanced accuracy and separates unusable outcomes."""

import unittest

from kyb.agents import CedarGuard, StageResult
from kyb.eval_shared import rank_comparable
from kyb.phase2_eval import grade_result, summarize_configuration


def graded(name, manipulated, risk=None, outcome=None):
    output = None
    if risk is not None:
        signals = ([{"signal": "Different type weight", "page_number": 1, "affected_field": "total",
                     "supporting_evidence": "The last amount digit appears thicker than its neighbors."}]
                   if risk == "HIGH" else [])
        output = CedarGuard.model_validate({
            "visual_tampering": {"risk_level": risk, "signals": signals, "rationale": "Reviewed the supplied page."},
        })
    return grade_result(
        {"id": name, "source_type": "test", "manipulated": manipulated},
        StageResult(output=output, latency_ms=100, evaluation_outcome=outcome),
    )


class CedarGuardGradingTests(unittest.TestCase):
    def test_balanced_accuracy_and_reliability_use_their_respective_denominators(self):
        rows = [
            graded("detected", True, "HIGH"),
            graded("missed", True, "LOW"),
            graded("unable", True, "UNABLE_TO_ASSESS"),
            graded("outage", True, outcome="service_failure"),
            graded("invalid", True, outcome="invalid_response"),
            graded("clear", False, "LOW"),
            graded("false flag", False, "HIGH"),
        ]
        summary = {"rows": rows}
        summarize_configuration(summary, 7)
        self.assertEqual(summary["scores"]["accuracy"], 35)
        self.assertEqual(summary["measurements"]["gradable_answers"], 5)
        self.assertEqual(summary["measurements"]["answer_accuracy"], 40)
        self.assertAlmostEqual(summary["measurements"]["overall_task_success_rate"], 100 * 2 / 7)
        self.assertEqual(summary["measurements"]["unable_to_assess"], 1)
        self.assertEqual(summary["measurements"]["service_failures"], 1)
        self.assertEqual(summary["measurements"]["invalid_responses"], 1)
        self.assertEqual(summary["accuracy"]["missed_manipulation"], 1)
        self.assertEqual(summary["accuracy"]["false_tampering_flags"], 1)
        self.assertEqual(summary["critical_failures"], [{"case_id": "missed", "expected_risk": "HIGH", "actual_risk": "LOW"}])

    def test_failed_case_with_unpriced_receipt_retains_accuracy_and_latency(self):
        summary = {"rows": [graded("detected", True, "HIGH"), graded("unpriced", False, outcome="service_failure")]}
        summarize_configuration(summary, 2)
        self.assertEqual(rank_comparable([summary]), [])
        self.assertEqual(summary["scores"]["accuracy"], 50)
        self.assertEqual(summary["measurements"]["p50_seconds"], 0.1)
        self.assertIsNone(summary["measurements"]["average_cost_usd"])
        self.assertIsNone(summary["rank"])


if __name__ == "__main__":
    unittest.main()
