"""Shared evaluation retry and measurement regressions."""

import unittest
from unittest.mock import Mock, call, patch, sentinel

from kyb.agents import StageResult
from kyb.eval_shared import (
    RETRY_DELAY_SECONDS, aggregate_usage, evaluate_stage, performance, reliability, stage_measurement,
)


def provider_failure(error_type, status=None):
    return StageResult(error="The request failed.",
                       exchanges=[{"provider_error": {"type": error_type, "status": status}}])


def response(output, cost, *, incomplete_reason=None):
    return StageResult(output=output, latency_ms=60, estimated_cost=cost, exchanges=[{
        "response": {"model": "tested-model", "incomplete_reason": incomplete_reason,
                     "tokens": {"input": 10, "cached": 0, "output": 5, "reasoning": 2},
                     "estimated_cost_usd": cost},
    }])


class EvaluationRetryTests(unittest.TestCase):
    def test_recovered_document_keeps_final_answer_and_both_attempts(self):
        failed = provider_failure("RateLimitError", 429)
        invoke = Mock(side_effect=[failed, response(sentinel.correct_answer, 0.002)])
        with (patch("kyb.eval_shared.time.perf_counter", side_effect=[10.0, 10.625]),
              patch("kyb.eval_shared.time.sleep") as sleep):
            result = evaluate_stage(invoke)

        self.assertEqual(invoke.call_args_list, [call(None), call("technical")])
        sleep.assert_called_once_with(RETRY_DELAY_SECONDS)
        self.assertEqual(result.latency_ms, 625)
        self.assertIs(result.output, sentinel.correct_answer)
        self.assertEqual(result.exchanges[0], failed.exchanges[0])
        self.assertEqual(result.exchanges[1]["retry_reason"], "technical")
        receipt = stage_measurement(result)
        self.assertEqual(receipt["evaluation_outcome"], "gradable")
        self.assertEqual(receipt["retries"], 1)
        self.assertTrue(receipt["retry_recovered"])
        self.assertEqual(receipt["retry_delay_ms"], 500)
        usage = aggregate_usage(result.exchanges, lambda model, tokens: 0.002 if model and tokens else None)
        self.assertEqual(usage["known_cost_usd"], 0.002)
        self.assertEqual(usage["known_tokens"]["input"], 10)
        self.assertIsNone(usage["estimated_cost_usd"])
        self.assertIsNone(usage["tokens"]["input"])
        self.assertEqual((usage["priced_attempts"], usage["request_count"]), (1, 2))

    def test_two_technical_errors_are_one_service_failure(self):
        invoke = Mock(side_effect=[provider_failure("APIConnectionError"), provider_failure("APITimeoutError")])
        with (patch("kyb.eval_shared.time.perf_counter", side_effect=[10.0, 11.0]),
              patch("kyb.eval_shared.time.sleep") as sleep):
            result = evaluate_stage(invoke)

        self.assertEqual(invoke.call_args_list, [call(None), call("technical")])
        sleep.assert_called_once_with(RETRY_DELAY_SECONDS)
        self.assertEqual(result.latency_ms, 1000)
        summary = reliability([{**stage_measurement(result), "correct": None}])
        self.assertEqual(summary["service_failures"], 1)
        self.assertEqual(summary["incorrect_answers"], 0)
        self.assertIsNone(summary["answer_accuracy"])
        self.assertEqual(summary["overall_task_success_rate"], 0)
        self.assertEqual(summary["retry_recovery_rate"], 0)

    def test_incorrect_returned_answer_is_graded_without_retry(self):
        invoke = Mock(return_value=response(sentinel.incorrect_answer, 0.002))
        with patch("kyb.eval_shared.time.sleep") as sleep:
            result = evaluate_stage(invoke)

        invoke.assert_called_once_with(None)
        sleep.assert_not_called()
        summary = reliability([{**stage_measurement(result), "correct": False}])
        self.assertEqual(summary["gradable_answers"], 1)
        self.assertEqual(summary["incorrect_answers"], 1)
        self.assertEqual(summary["service_failures"], 0)
        self.assertEqual(summary["retry_rate"], 0)

    def test_output_cap_retry_accumulates_known_costs_and_tokens(self):
        invoke = Mock(side_effect=[response(None, 0.001, incomplete_reason="max_output_tokens"),
                                   response(sentinel.answer, 0.002)])
        with (patch("kyb.eval_shared.time.perf_counter", side_effect=[0.0, 0.120]),
              patch("kyb.eval_shared.time.sleep") as sleep):
            result = evaluate_stage(invoke)

        self.assertEqual(invoke.call_args_list, [call(None), call("output_cap")])
        sleep.assert_not_called()
        self.assertEqual(result.latency_ms, 120)
        self.assertAlmostEqual(result.estimated_cost, 0.003)
        usage = aggregate_usage(result.exchanges, Mock(side_effect=[0.001, 0.002]))
        self.assertAlmostEqual(usage["estimated_cost_usd"], 0.003)
        self.assertEqual(usage["tokens"], {"input": 20, "cached": 0, "output": 10, "reasoning": 4})
        self.assertEqual((usage["priced_attempts"], usage["request_count"]), (2, 2))

    def test_invalid_output_is_reported_separately_without_retry(self):
        invoke = Mock(return_value=response(None, 0.002))
        result = evaluate_stage(invoke)

        invoke.assert_called_once_with(None)
        summary = reliability([{**stage_measurement(result), "correct": None}])
        self.assertEqual(summary["invalid_responses"], 1)
        self.assertEqual(summary["service_failures"], 0)
        self.assertEqual(summary["incorrect_answers"], 0)
        self.assertEqual(summary["overall_task_success_rate"], 0)

    def test_refusals_and_terminal_truncation_have_separate_outcomes(self):
        refusal = response(None, .001)
        refusal.exchanges[0]["response"]["output"] = [
            {"type": "message", "content": [{"type": "refusal", "refusal": "Cannot assess the document."}]}]
        invoke = Mock(return_value=refusal)
        refused = stage_measurement(evaluate_stage(invoke))
        invoke.assert_called_once_with(None)
        self.assertTrue(refused["model_refusal"])
        self.assertFalse(refused["invalid_response"])

        invoke = Mock(side_effect=[response(None, .001, incomplete_reason="max_output_tokens"),
                                   response(None, .002, incomplete_reason="max_output_tokens")])
        incomplete = stage_measurement(evaluate_stage(invoke))
        self.assertEqual(invoke.call_args_list, [call(None), call("output_cap")])
        self.assertTrue(incomplete["incomplete_response"])
        self.assertFalse(incomplete["retry_recovered"])
        self.assertEqual(incomplete["retry_delay_ms"], 0)
        summary = reliability([{**refused, "correct": None}, {**incomplete, "correct": None}])
        self.assertEqual(summary["model_refusals"], 1)
        self.assertEqual(summary["incomplete_responses"], 1)
        self.assertEqual(summary["rate_counts"]["answer_accuracy"], {"numerator": 0, "denominator": 0})
        self.assertEqual(summary["rate_counts"]["overall_task_success_rate"], {"numerator": 0, "denominator": 2})
        self.assertEqual(summary["rate_counts"]["retry_recovery_rate"], {"numerator": 0, "denominator": 1})

    def test_response_body_server_error_uses_the_same_retry_allowance(self):
        first = response(None, .001)
        first.exchanges[0]["response"].update(status="failed", error_code="server_error")
        invoke = Mock(side_effect=[first, response(None, .002, incomplete_reason="max_output_tokens")])
        with patch("kyb.eval_shared.time.sleep"):
            result = evaluate_stage(invoke)
        self.assertEqual(invoke.call_args_list, [call(None), call("technical")])
        self.assertEqual(stage_measurement(result)["evaluation_outcome"], "incomplete_response")
        self.assertAlmostEqual(result.estimated_cost, .003)

    def test_measurements_report_terminal_latency_and_unknown_costs_separately(self):
        rows = [{"latency_ms": 50, "service_failure": True, "estimated_cost_usd": None, "tokens": {}},
                {"latency_ms": 1500, "evaluation_outcome": "gradable", "estimated_cost_usd": None, "tokens": {}}]
        measured = performance(rows, 2)
        self.assertAlmostEqual(measured["p50_seconds"], .775)
        self.assertEqual(measured["success_p50_seconds"], 1.5)
        self.assertEqual(measured["failure_p50_seconds"], .05)
        self.assertEqual((measured["latency_success_count"], measured["latency_failure_count"]), (1, 1))
        self.assertIsNone(measured["average_cost_usd"])
        self.assertIsNone(measured["known_average_cost_usd"])


if __name__ == "__main__":
    unittest.main()
