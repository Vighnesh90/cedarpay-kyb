import json
import unittest

from streamlit.testing.v1 import AppTest

from kyb.phase1_results import (COMPARISON_COLUMNS, metric_tooltip, recorded_outcome, reliability_cells,
                                sort_configurations, translation_language_rows)


class EvaluationResultsTests(unittest.TestCase):
    def test_metric_tooltips_show_measured_sources_and_exclude_holdout(self):
        report = {
            "dataset": {"provenance": {"extraction": [
                {"dataset_name": "Example registry", "source_url": "https://example.org/registry", "source_type": "genuine",
                 "documents": 3, "checks": 12, "split": "selection"},
                {"dataset_name": "CedarPay specimens", "source_type": "synthetic", "documents": 2, "checks": 8,
                 "split": "selection"},
                {"dataset_name": "Holdout registry", "source_type": "genuine", "documents": 1, "checks": 4,
                 "split": "holdout"},
            ]}},
            "configurations": [{"accuracy": {"extraction": {"checks": 20}}}],
        }
        help_text = metric_tooltip("extraction", report)
        self.assertIn("[Example registry](https://example.org/registry) (genuine) · 3 documents, 12 checks", help_text)
        self.assertIn("CedarPay specimens (synthetic) · 2 documents, 8 checks", help_text)
        self.assertIn("Whitespace-only", help_text)
        self.assertNotIn("Holdout registry", help_text)
        self.assertIn("no recorded checks", metric_tooltip("translation", report))

    def test_comparison_headers_and_measurement_help_render(self):
        script = '''
from kyb.phase1_results import comparison_table, phase1_measurements
row = {"model": "test-model", "reasoning": "low", "measurements": {"extraction_accuracy": 75.0}}
report = {
    "configurations": [{"accuracy": {"extraction": {"checks": 4}}}],
    "dataset": {"provenance": {"extraction": [{"dataset_name": "Test registry", "source_type": "genuine",
                 "source_url": "https://example.org", "documents": 1, "checks": 4, "split": "selection"}]}},
}
comparison_table([])
phase1_measurements(report, [row])
'''
        app = AppTest.from_string(script).run()
        self.assertFalse(app.exception)
        self.assertEqual(tuple(app.dataframe[0].value.columns), COMPARISON_COLUMNS)
        measurement = app.dataframe[1]
        self.assertEqual(measurement.value.loc[0, "Extraction accuracy"], 75.0)
        tooltip = json.loads(measurement.proto.columns)["Extraction accuracy"]["help"]
        self.assertIn("[Test registry](https://example.org) (genuine) · 1 documents, 4 checks", tooltip)

    def test_partial_run_tooltip_counts_attempted_cases_only(self):
        case = {"dataset_name": "Test registry", "source_url": "https://example.org", "source_type": "genuine"}
        measured = {"case_id": "case-1", "checks": {"extraction": [{"passed": False}]}}
        report = {
            "dataset": {"cases": [{**case, "id": "case-1"}, {**case, "id": "case-2"}]},
            "configurations": [
                {"accuracy": {"extraction": {"checks": 1}}, "rows": [measured]},
                {"accuracy": {"extraction": {"checks": 0}}, "rows": []},
            ],
        }
        help_text = metric_tooltip("extraction", report)
        self.assertIn("1 documents, 1 checks", help_text)
        self.assertNotIn("2 documents", help_text)
        self.assertIn("different coverage", help_text)

    def test_translation_provenance_and_language_follow_recorded_checks(self):
        def specimen(case_id, language, status, split="development"):
            return {"id": case_id, "dataset_name": f"Sample {language}", "source_type": "genuine", "split": split,
                    "source_url": f"https://example.org/{case_id}",
                    "classification": {"language": language}, "translations": [
                        {"field": "document_heading", "source": case_id, "reference_status": status}]}

        def scored(case_id, passed):
            return {"case_id": case_id, "checks": {"translation": [
                {"key": "document_heading", "source": case_id, "passed": passed}]}}

        config = {"model": "model", "reasoning": "low", "accuracy": {"translation": {"checks": 2}},
                  "rows": [scored("french", True), scored("spanish", False)]}
        report = {"dataset": {"cases": [specimen("french", "fr", "official_parallel"),
                                        specimen("spanish", "es", "provisional_ai"),
                                        specimen("reserved", "fr", "human_validated", "holdout")]},
                  "configurations": [config]}
        tooltip = metric_tooltip("translation", report)
        self.assertIn("French · Official publisher parallel · 1 check", tooltip)
        self.assertIn("Spanish · Provisional AI-generated reference · 1 check", tooltip)
        self.assertNotIn("human-validated", tooltip)
        breakdown = translation_language_rows(report, [config])
        self.assertEqual([(row["Source language"], row["Checks passed"]) for row in breakdown],
                         [("French", "1/1"), ("Spanish", "0/1")])

    def test_actual_case_trace_keeps_prompt_schema_input_and_output(self):
        script = """
from kyb.phase1_results import recorded_traces
trace = {"request": {"instructions": "Recorded prompt", "structured_output": {"type": "object"},
                     "input": [{"field": "Recorded input"}]},
         "response": {"output": ["Recorded output"]}}
recorded_traces([{"model": "test-model", "reasoning": "low",
                  "rows": [{"case_id": "doc-1", "exchanges": [trace]}]}], "test")
"""
        app = AppTest.from_string(script).run()
        self.assertFalse(app.exception)
        self.assertEqual([box.label for box in app.expander], ["Request and Response Traces"])
        request_and_response = json.loads(app.json[0].value)[0]
        self.assertEqual(request_and_response["request"]["instructions"], "Recorded prompt")
        self.assertEqual(request_and_response["request"]["structured_output"], {"type": "object"})
        self.assertEqual(request_and_response["request"]["input"], [{"field": "Recorded input"}])
        self.assertEqual(request_and_response["response"]["output"], ["Recorded output"])

    def test_reliability_cells_keep_numerator_denominator_and_unknown_values(self):
        row = reliability_cells({"answer_accuracy": 75, "correct_answers": 3, "gradable_answers": 4,
                                 "rate_counts": {"retry_recovery_rate": {"numerator": 0, "denominator": 0}}})
        self.assertEqual(row["Answer accuracy"], "3/4 (75.00%)")
        self.assertEqual(row["Retry recovery rate"], "0/0")
        self.assertIsNone(row["Service failure rate"])

    def test_case_outcomes_show_technical_and_answer_failures_separately(self):
        self.assertEqual(recorded_outcome({"evaluation_outcome": "service_failure", "correct": False}), "Service failure")
        self.assertEqual(recorded_outcome({"evaluation_outcome": "model_refusal"}), "Model refusal")
        self.assertEqual(recorded_outcome({"actual_risk": "UNABLE_TO_ASSESS", "correct": False}), "Unable to assess")
        self.assertEqual(recorded_outcome({"output": {}, "correct": True, "retry_recovered": True}),
                         "Correct · Recovered after retry")

    def test_unranked_configurations_follow_ranked_configurations(self):
        configurations = [{"model": "a", "reasoning": "high", "rank": None},
                          {"model": "c", "reasoning": "low", "rank": 2},
                          {"model": "b", "reasoning": "low", "rank": 1}]
        self.assertEqual([row["model"] for row in sort_configurations(configurations)], ["b", "c", "a"])


if __name__ == "__main__":
    unittest.main()
