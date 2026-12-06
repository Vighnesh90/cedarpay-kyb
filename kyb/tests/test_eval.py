import json
import unittest
from datetime import date
from unittest.mock import Mock, patch

import httpx
import pymupdf
from openai import OpenAI

from kyb.agents import (ADDRESS_TOOL, LOOKUP_TOOL, Evidence, ExtractedField, Extraction, StageResult,
                        identify_document, run_stage)
from kyb.core import FIELDS, ROOT, ingest, new_case, read_json
from kyb.eval_shared import reliability, run_evaluated_stage, stage_measurement
from kyb.evaluate import grade, run


class StageTests(unittest.TestCase):
    def test_tool_backed_evaluations_only_retry_the_affected_openai_request(self):
        for stage, tool, answer in (
            ("address_verification", LOOKUP_TOOL, {"status": "found", "address": "Sample Street", "rationale": "Match"}),
            ("validation", ADDRESS_TOOL, {"fields": [], "concern": None, "address_interpretation": None}),
        ):
            for recovered in (True, False):
                with self.subTest(stage=stage, recovered=recovered):
                    requests = []
                    elapsed = 0.0
                    query = {"address": "Sample Street"}
                    provider = Mock(return_value={"status": "found", "address": "Sample Street"})

                    def advance(seconds):
                        nonlocal elapsed
                        elapsed += seconds

                    def handle(request):
                        advance(0.125)
                        body = json.loads(request.content)
                        requests.append(body)
                        receipt = {"id": f"resp_{len(requests)}", "object": "response", "status": "completed",
                                   "created_at": 1, "model": "gpt-5.4-mini", "usage": {
                                       "input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
                                       "input_tokens_details": {"cached_tokens": 0},
                                       "output_tokens_details": {"reasoning_tokens": 0}}}
                        if recovered and len(requests) == 1:
                            receipt.update(status="failed", output=[], error={"code": "server_error", "message": "Busy"})
                        elif body["tool_choice"] == "required":
                            receipt["output"] = [{"type": "function_call", "id": "fc_test", "name": tool["name"],
                                                  "call_id": "call_test", "arguments": "{}", "status": "completed"}]
                        elif not recovered:
                            return httpx.Response(503, json={"error": {"message": "Temporary outage"}})
                        elif len(requests) == 3:
                            receipt.update(status="incomplete", output=[], incomplete_details={"reason": "max_output_tokens"})
                        else:
                            receipt["output"] = [{"type": "message", "id": "msg_test", "status": "completed",
                                                  "role": "assistant", "content": [{"type": "output_text",
                                                      "text": json.dumps(answer), "annotations": []}]}]
                        return httpx.Response(200, json=receipt)

                    with (patch("kyb.agents.time.perf_counter", side_effect=lambda: elapsed),
                          patch("kyb.eval_shared.time.sleep", side_effect=advance) as sleep,
                          patch.dict("os.environ", {f"KYB_RETRY_MAX_OUTPUT_TOKENS_{stage.upper()}": "9000"}),
                          OpenAI(api_key="mock", http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client):
                        result = run_evaluated_stage(stage, client, "gpt-5.4-mini", {}, effort="low",
                                                     authorized_address=query, provider=provider, max_output_tokens=6000)

                    provider.assert_called_once_with(query)
                    sleep.assert_called_once_with(0.5)
                    measurement = stage_measurement(result)
                    self.assertEqual(measurement["retry_delay_ms"], 500)
                    self.assertEqual(measurement["retry_recovered"], recovered)
                    known_costs = [entry["response"]["estimated_cost_usd"] for entry in result.exchanges if "response" in entry]
                    if recovered:
                        self.assertEqual([request["tool_choice"] for request in requests], ["required", "required", "none", "none"])
                        self.assertEqual(requests[0], requests[1])
                        self.assertEqual({**requests[2], "max_output_tokens": 9000}, requests[3])
                        self.assertEqual(measurement["retries"], 2)
                        self.assertEqual(result.latency_ms, 1000)
                        self.assertEqual(result.output.model_dump(), answer)
                        self.assertEqual(len(known_costs), 4)
                        self.assertAlmostEqual(result.estimated_cost, 0.00066)
                    else:
                        self.assertEqual([request["tool_choice"] for request in requests], ["required", "none", "none"])
                        self.assertEqual(requests[1], requests[2])
                        self.assertEqual((measurement["evaluation_outcome"], measurement["retries"]), ("service_failure", 1))
                        self.assertEqual(result.latency_ms, 875)
                        self.assertIsNone(result.output)
                        self.assertIsNone(result.estimated_cost)
                        self.assertEqual(len(result.exchanges), 3)
                        self.assertAlmostEqual(sum(known_costs), 0.000165)
                        self.assertEqual(reliability([{**measurement, "correct": None}])["incorrect_answers"], 0)

    def test_stateless_tool_replays_reasoning_without_logging_ciphertext(self):
        requests = []

        def handle(request):
            payload = json.loads(request.content)
            requests.append(payload)
            if len(requests) == 1:
                self.assertEqual(payload["reasoning"], {"effort": "high"})
                self.assertIn("reasoning.encrypted_content", payload["include"])
                output = [
                    {"type": "reasoning", "id": "rs_test", "summary": [], "encrypted_content": "ciphertext-fixture"},
                    {"type": "function_call", "id": "fc_test", "name": LOOKUP_TOOL["name"],
                     "call_id": "call_test", "arguments": "{}", "status": "completed"},
                ]
            else:
                self.assertEqual(payload["input"][1]["encrypted_content"], "ciphertext-fixture")
                self.assertEqual(payload["input"][2]["call_id"], payload["input"][3]["call_id"])
                self.assertEqual(set(payload["input"][2]), {"type", "call_id", "name", "arguments"})
                self.assertEqual(payload["tool_choice"], "none")
                output = [{"type": "message", "id": "msg_test", "role": "assistant", "status": "completed",
                           "content": [{"type": "output_text", "annotations": [],
                                        "text": '{"status":"found","address":"1 Paper Lantern Plaza","rationale":"Directory match"}'}]}]
            return httpx.Response(200, json={"id": "response_test", "object": "response", "status": "completed",
                "created_at": 1, "model": "gpt-5.4-mini", "output": output,
                "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
                          "input_tokens_details": {"cached_tokens": 30},
                          "output_tokens_details": {"reasoning_tokens": 5}}})

        with patch.dict("os.environ", {"KYB_REASONING_ADDRESS_VERIFICATION": "high"}):
            with OpenAI(api_key="mock", http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
                result = run_stage("address_verification", client, "gpt-5.4-mini", {},
                                   authorized_address={"legal_name": "Synthetic merchant"},
                                   provider=lambda _: {"source": "Test simulation", "status": "found",
                                                       "address": "1 Paper Lantern Plaza"})
        self.assertIsNone(result.error)
        self.assertEqual(len(requests), 2)
        self.assertEqual(result.exchanges[0]["response"]["tokens"]["reasoning"], 5)
        self.assertNotIn("ciphertext-fixture", json.dumps(result.exchanges))


class EvaluationTests(unittest.TestCase):
    def test_exact_value_needs_grounded_citation(self):
        profile = read_json("profiles")[0]
        label = read_json("golden")[profile["account_id"]]
        name = profile["file"]
        doc = ingest(name, (ROOT / "data" / "documents" / name).read_bytes())
        extraction = Extraction(language="English", translation_uncertainty=None, fields=[
            ExtractedField(name="registration_number", value=profile["registration_number"], normalized=None,
                           certainty="readable", evidence=Evidence(page=1, snippet="a fabricated excerpt"),
                           translation=None),
        ])
        result = {"outcome": "review", "address": {},
                  "stages": {"extraction": StageResult(output=extraction)}}
        metrics = grade(label, profile, new_case(profile, doc), result, read_json("policies"))
        self.assertEqual(metrics["Extraction · exact field"], [1, 5])
        self.assertEqual(metrics["Extraction · grounded exact field"], [0, 5])

    def test_fixture_profiles_and_checked_values_use_four_fields(self):
        fields = set(FIELDS)
        self.assertEqual(fields, {"legal_name", "registration_number", "address", "expiry_date"})
        labels = read_json("golden")
        self.assertEqual(len(labels), 29)
        extracted_fields = fields | {"issuing_authority"}
        for profile in read_json("profiles"):
            label = labels[profile["account_id"]]
            with self.subTest(case=profile["account_id"]):
                self.assertTrue(all(profile.get(field) for field in fields))
                self.assertNotIn("ein", profile)
                self.assertNotIn("issuing_authority", profile)
                self.assertTrue(set(label["fields"]) | set(label["missing_fields"]) <= extracted_fields)
                if label["outcome"] == "verified":
                    self.assertEqual(set(label["fields"]) | set(label["missing_fields"]), extracted_fields)
                    self.assertEqual(label["missing_fields"], ["address"] if label["lookup_status"] else [])

    def test_invalid_expiry_requires_abstention_and_excludes_value_accuracy(self):
        profile = next(p for p in read_json("profiles") if p["account_id"] == "CP-K113")
        label = read_json("golden")[profile["account_id"]]
        filename = profile["file"]
        doc = ingest(filename, (ROOT / "data" / "documents" / filename).read_bytes())
        dates = [ExtractedField(name="expiry_date", value="2028-02-30", normalized=None,
                                certainty="uncertain", evidence=Evidence(page=1, snippet="2028-02-30"), translation=None)]
        extraction = Extraction(language="English", translation_uncertainty=None, fields=dates)
        result = {"outcome": "review", "address": {}, "stages": {"extraction": StageResult(output=extraction)}}
        metrics = grade(label, profile, new_case(profile, doc), result, read_json("policies"))
        self.assertEqual(metrics["Extraction · invalid field abstention"], [1, 1])
        self.assertEqual(metrics["Extraction · exact field"], [0, 4])
        self.assertEqual(metrics["Extraction · exact source transcription"], [1, 5])

    def test_new_specimen_contains_actual_inline_alteration(self):
        path = ROOT / "data" / "documents" / "CP-K126.pdf"
        with pymupdf.open(path) as pdf:
            lines = [line["spans"] for block in pdf[0].get_text("dict")["blocks"] for line in block.get("lines", ())]
        altered = next(spans for spans in lines if "".join(span["text"] for span in spans) == "CS-74162")
        self.assertGreater(len({span["font"] for span in altered}), 1)
        declared = next(row for row in read_json("profiles") if row["account_id"] == "CP-K126")
        self.assertEqual(declared["registration_number"], "CS-74126")

    def test_wrong_and_missing_issuers_have_distinct_deterministic_verdicts(self):
        labels = read_json("golden")
        policy = read_json("policies")
        profiles = {row["account_id"]: row for row in read_json("profiles")}
        for case_id, expected in (("CP-K127", "unacceptable"), ("CP-K128", "uncertain")):
            with self.subTest(case=case_id):
                profile, label = profiles[case_id], labels[case_id]
                name = profile["file"]
                doc = ingest(name, (ROOT / "data" / "documents" / name).read_bytes())
                issuer = label.get("issuer")
                fields = [ExtractedField(name="issuing_authority", value=issuer, normalized=None,
                                         certainty="readable", evidence=Evidence(page=1, snippet=issuer),
                                         translation=None)] if issuer else []
                extraction = Extraction(language="English", translation_uncertainty=None, fields=fields,
                                        document_heading="Registration certificate",
                                        heading_evidence=Evidence(page=1, snippet="Registration certificate"),
                                        jurisdiction="US")
                identification = identify_document(policy, profile, doc, extraction)
                self.assertEqual(identification.output.verdict, expected)
                self.assertEqual(identification.exchanges, [])
                self.assertEqual(identification.estimated_cost, 0)
                result = {"stages": {"extraction": StageResult(output=extraction), "identification": identification},
                          "outcome": label["outcome"], "address": {}}
                self.assertEqual(grade(label, profile, new_case(profile, doc), result, policy)
                                 ["Identification · expected verdict"], [1, 1])

    def test_expected_labels_not_forwarded_and_partial_spend_reported(self):
        stage = StageResult(exchanges=[{"response": {"estimated_cost_usd": 0.01}}, {"request": {}}])
        result = {"stages": {"validation": stage, "identification": StageResult(estimated_cost=0)},
                  "outcome": "error", "reason": "Simulated failure",
                  "address": {}, "latency_ms": 25, "estimated_cost": None}
        with patch("kyb.evaluate.investigate", return_value=result) as investigate:
            report = run(["CP-K101"], {"identification": "must-not-be-called", "extraction": "model"})
        _, profile, policy, models = investigate.call_args.args
        self.assertNotIn("outcome", profile)
        self.assertNotIn("expected", investigate.call_args.kwargs)
        self.assertIs(investigate.call_args.kwargs["stage_runner"], run_evaluated_stage)
        self.assertNotIn("golden", policy)
        self.assertEqual(report["total_estimated_cost"], 0.01)
        self.assertEqual(report["priced_cases"], 0)
        self.assertEqual(report["attempted_requests"], 2)
        self.assertEqual(report["priced_requests"], 1)
        self.assertEqual(report["metrics"]["Stage · extraction response available"], [0, 1])
        self.assertEqual(report["field_scope"], list(FIELDS))
        self.assertEqual(report["extraction_field_scope"], [*FIELDS, "issue_date", "issuing_authority"])
        self.assertEqual(report["deterministic_stages"], ["identification", "decision"])
        self.assertEqual(report["rows"][0]["stages"]["identification"]["execution"], "deterministic")
        self.assertNotIn("identification", report["reasoning"])
        self.assertEqual(models, {"extraction": "model"})
        self.assertEqual(date.fromisoformat(report["reference_date"]).isoformat(), policy["reference_date"])


if __name__ == "__main__":
    unittest.main()
