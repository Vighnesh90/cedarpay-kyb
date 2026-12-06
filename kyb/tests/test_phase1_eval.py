"""Deterministic coverage for the Phase 1 evidence and scoring contract."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from pydantic import ValidationError

from kyb import agents
from kyb.core import ROOT, ingest
from kyb.phase1_eval import (CALIBRATION, DEFAULT_DATASET, MODELS, RANKING_PROTOCOL, EvaluationBudget, FrozenDataset,
                             TranslationVerdict, classify_ranking, configurations, dataset_provenance, evaluation_plan,
                             evaluate_document, judge_contract, judge_translation, load_dataset, reserve_extraction,
                             run_evaluation, sha256, smoke_candidates, usage_cost)
from kyb.phase1_grading import (accuracy_summary, composite_accuracy, grade_response, rank_configurations,
                                result_check)


CASE = {
    "id": "synthetic-1", "source_type": "synthetic", "split": "development",
    "dataset_name": "CedarPay test data", "source_url": "https://example.com/fixtures",
    "revision": "v1", "retrieved_on": "2026-12-06", "answer_provenance": "Human fixture labels",
    "evidence_mode": "saved snapshot",
    "extraction": {"legal_name": "Cedar Supply LLC", "registration_number": "001234",
                   "address": "12 Willow Street", "expiry_date": None},
    "classification": {"document_type": "registration_certificate", "language": "es", "jurisdiction": "US",
                       "issuing_authority": ["Cedar Registry", "Registro de Cedar"]},
    "translations": [{"field": "document_heading", "source": "Certificado de inscripción",
                      "reference": "Certificate of registration", "provenance": "Bilingual control"}],
}


def field(name, value, translation=None):
    return SimpleNamespace(name=name, value=value, translation=translation)


def output(*fields, **values):
    return SimpleNamespace(fields=fields, document_kind=values.get("document_kind", "registration_certificate"),
                           jurisdiction=values.get("jurisdiction", "US"), language=values.get("language", "es"),
                           document_heading_translation=values.get("document_heading_translation"))


def config(model, seconds, cost, results):
    rows = []
    for index, (latency, checks) in enumerate(zip(seconds, results)):
        rows.append({"case_id": f"sample-{index}", "source_type": "genuine", "latency_ms": latency * 1000,
                     "tokens": {"input": 100, "cached": 0, "output": 60, "reasoning": 5},
                     "exchanges": [{}], "estimated_cost_usd": cost, "output": {}, "checks": checks})
    return {"model": model, "reasoning": "low", "rows": rows}


def checks(extraction, classification=True, translation=True):
    return {"extraction": [result_check("address", "source", "source", extraction)],
            "classification": [result_check("language", "en", "en", classification)],
            "translation": [result_check("document_heading", "source", "source", translation, status="judged")]}


class ExactGradingTests(unittest.TestCase):
    def test_exact_only_allows_whitespace(self):
        assessed = grade_response(CASE, output(field("legal_name", "Cedar\nSupply LLC"),
                                               field("registration_number", "1234"),
                                               field("address", "12 Willow St."), field("expiry_date", None)))
        grades = {grade["key"]: grade for grade in assessed["extraction"]}
        self.assertTrue(grades["legal_name"]["passed"])
        self.assertFalse(grades["registration_number"]["passed"])
        self.assertEqual(grades["registration_number"]["critical"], "incorrect_identifier")
        self.assertFalse(grades["address"]["passed"])
        self.assertTrue(grades["expiry_date"]["passed"])

    def test_missing_response_does_not_earn_credit_for_expected_nulls(self):
        assessed = grade_response(CASE, None)
        self.assertFalse(any(check["passed"] for bucket in assessed.values() for check in bucket))
        self.assertEqual([len(assessed[metric]) for metric in ("extraction", "classification", "translation")], [4, 4, 1])
        self.assertEqual(assessed["translation"][0]["status"], "missing")
        forged = grade_response(CASE, output(field("expiry_date", "2025-12-30")))
        self.assertEqual(forged["extraction"][-1]["critical"], "fabricated_value")

    def test_classification_uses_canonical_type_and_independent_issuer_aliases(self):
        assessed = grade_response(CASE, output(field("issuing_authority", "registro de  CEDAR."),
                                               document_kind="other", language="en", jurisdiction="ES"))
        self.assertEqual({check["key"]: check["passed"] for check in assessed["classification"]},
                         {"document_type": False, "language": False, "jurisdiction": False, "issuing_authority": True})

    def test_duplicate_fields_do_not_earn_credit(self):
        assessed = grade_response(CASE, output(field("legal_name", "Unknown"), field("legal_name", "Cedar Supply LLC")))
        self.assertFalse(assessed["extraction"][0]["passed"])

    def test_heading_translation_retains_independent_reference(self):
        assessed = grade_response(CASE, output(document_heading_translation="Registration certificate"))
        translation = assessed["translation"][0]
        self.assertEqual((translation["source"], translation["expected"], translation["actual"], translation["status"]),
                         ("Certificado de inscripción", "Certificate of registration", "Registration certificate", "pending"))


class ScoreTests(unittest.TestCase):
    def test_equal_metric_weight_and_missing_denominators(self):
        records = [checks(True), checks(False)]
        records[0]["extraction"].extend([result_check("legal_name", "X", "X", True)] * 4)
        records[1]["translation"] = []
        measured = config("A", [1, 2], .004, records)
        accuracy = accuracy_summary(measured["rows"])
        self.assertAlmostEqual(composite_accuracy(accuracy), (100 * 5 / 6 + 100 + 100) / 3)
        records[0]["translation"] = []
        self.assertIsNone(composite_accuracy(accuracy_summary(measured["rows"])))

    def test_latency_p50_p90_weights_and_rank(self):
        ranked = rank_configurations([
            config("best", [4, 4, 4], .004, [checks(True)] * 3),
            config("middle", [1, 2, 10], .007, [checks(True)] * 3),
            config("poor", [8, 8, 8], .010, [checks(False, False, False)] * 3),
        ], 3)
        self.assertEqual([row["model"] for row in ranked], ["best", "middle", "poor"])
        middle = ranked[1]
        self.assertAlmostEqual(middle["measurements"]["p90_seconds"], 8.4)
        self.assertAlmostEqual(middle["scores"]["latency"], 75)
        self.assertAlmostEqual(middle["scores"]["cost"], 50)
        self.assertAlmostEqual(middle["scores"]["overall"], 92.5)

    def test_tied_latency_and_cost_get_full_credit(self):
        ranked = rank_configurations([config("A", [1], .005, [checks(True)]),
                                      config("B", [1], .005, [checks(False)])], 1)
        self.assertEqual([(row["scores"]["cost"], row["scores"]["latency"], row["rank"]) for row in ranked],
                         [(100, 100, 1), (100, 100, 2)])

    def test_partial_and_unpriced_configs_remain_unranked(self):
        incomplete = config("A", [1], .001, [checks(True)])
        unpriced = config("B", [1, 2], None, [checks(True), checks(True)])
        self.assertEqual(rank_configurations([incomplete, unpriced], 2), [])
        self.assertEqual(unpriced["accuracy"]["extraction"]["checks"], 2)
        self.assertIsNone(unpriced["scores"]["overall"])

    def test_billed_reasoning_tokens_are_not_double_counted(self):
        tokens = {"input": 1000, "cached": 500, "output": 500, "reasoning": 250}
        self.assertAlmostEqual(usage_cost("gpt-6.2-sol", tokens), (500 * 2 + 500 * .1 + 500 * 10) / 1_000_000)


class EvaluationContractTests(unittest.TestCase):
    def test_translation_evaluator_parses_fixed_binary_contract(self):
        with self.assertRaises(ValidationError):
            TranslationVerdict.model_validate_json('{"verdict":"PARTIAL","explanation":"ambiguous"}')
        client = Mock()
        judge = TranslationVerdict(verdict="PASS", explanation="Equivalent meaning.")
        client.responses.parse.return_value = SimpleNamespace(id="resp-test", model="gpt-5.4-2026-03-05",
                                                              usage=None, output=[], status="completed", output_parsed=judge)
        result = judge_translation(client, "fuente", "source", "source")
        request = client.responses.parse.call_args.kwargs
        self.assertEqual(request["model"], judge_contract()["model"])
        self.assertEqual(request["instructions"], judge_contract()["instructions"])
        self.assertEqual(json.loads(request["input"][0]["content"]),
                         {"source": "fuente", "reference": "source", "candidate": "source"})
        self.assertEqual((result["verdict"], result["explanation"]), ("PASS", "Equivalent meaning."))
        client.responses.parse.return_value.status = "incomplete"
        self.assertIsNone(judge_translation(client, "fuente", "source", "source")["verdict"])

    def test_unsupported_configuration_is_not_called_or_substituted(self):
        smoke = ROOT / "data" / "documents" / "CP-K102.pdf"
        doc = ingest(smoke.name, smoke.read_bytes())
        client = Mock()
        report = {"candidate_checks": configurations(), "contract": {"extraction": agents.extraction_contract()}}
        with patch("kyb.phase1_eval.agents.extract_document", return_value=agents.StageResult(output=Mock())) as call:
            smoke_candidates(report, client, EvaluationBudget(10), doc)
        self.assertEqual(call.call_count, 11)
        unsupported = next(item for item in report["candidate_checks"]
                           if item["model"] == "gpt-6.2-sol" and item["reasoning"] == "none")
        self.assertFalse(unsupported["available"])
        self.assertIsNone(unsupported["smoke"])
        self.assertTrue(all(call_args.kwargs["effort"] in {"none", "low", "medium", "high"}
                            for call_args in call.call_args_list))

    def test_budget_reserves_both_caps_and_rolls_up_unknown_usage(self):
        smoke = ROOT / "data" / "documents" / "CP-K102.pdf"
        doc = ingest(smoke.name, smoke.read_bytes())
        cost = reserve_extraction("gpt-6.2-sol", doc, agents.extraction_contract(max_output_tokens=6_000,
                                                                                retry_max_output_tokens=12_000))
        self.assertGreater(cost, .18)
        budget = EvaluationBudget(cost)
        self.assertTrue(budget.fits(cost))
        budget.record(None, cost)
        self.assertFalse(budget.fits(.001))
        self.assertEqual(budget.known_usd, 0)

    def test_actual_extraction_path_and_retries_telemetry(self):
        sample = ROOT / "data" / "documents" / "CP-K102.pdf"
        doc = ingest(sample.name, sample.read_bytes())
        response = {"model": "gpt-6-luna", "tokens": {"input": 500, "cached": 100, "output": 200, "reasoning": 80}}
        traces = [{"response": dict(response, status="incomplete")}, {"response": dict(response, status="completed")}]
        fake = agents.StageResult(output=None, error="mock provider error", exchanges=traces, latency_ms=2000)
        client = Mock()
        with patch("kyb.phase1_eval.agents.extract_document", return_value=fake) as extract:
            row = evaluate_document(CASE, doc, client, "gpt-6-luna", "none", agents.extraction_contract())
        self.assertEqual(extract.call_args.args, (doc, client, "gpt-6-luna"))
        self.assertEqual(extract.call_args.kwargs["effort"], "none")
        self.assertEqual(row["latency_ms"], 2000)
        self.assertEqual(row["tokens"]["reasoning"], 160)
        self.assertAlmostEqual(row["estimated_cost_usd"], 2 * usage_cost(response["model"], response["tokens"]))
        self.assertFalse(any(check["passed"] for bucket in row["checks"].values() for check in bucket))

    def test_frozen_dataset_checks_file_hash_and_preserves_provenance(self):
        specimen = ROOT / "data" / "documents" / "CP-K102.pdf"
        source = specimen.read_bytes()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = root / "manifest.json"
            document = root / "specimen.pdf"
            document.write_bytes(source)
            case = {**CASE, "path": "specimen.pdf", "sha256": sha256(source)}
            manifest.write_text(json.dumps({"dataset_version": "test-v1", "cases": [case]}))
            frozen = load_dataset(manifest)
            self.assertEqual(frozen.documents[case["id"]].name, "specimen.pdf")
            self.assertEqual(frozen.manifest_sha256, sha256(manifest.read_bytes()))
            provenance = dataset_provenance([case])
            self.assertEqual(provenance["extraction"][0]["checks"], 4)
            self.assertEqual(provenance["translation"][0]["documents"], 1)
            self.assertEqual(provenance["classification"][0]["source_type"], "synthetic")
            self.assertEqual(provenance["classification"][0]["source_url"], CASE["source_url"])
            document.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "hash differs"):
                load_dataset(manifest)

    @unittest.skipUnless((DEFAULT_DATASET.parent / "snapshots").is_dir(), "Local benchmark snapshots are required.")
    def test_offline_plan_accounts_for_full_cohort_and_evaluation_only_calls(self):
        plan = evaluation_plan(load_dataset(DEFAULT_DATASET))
        self.assertEqual(plan["candidate_configurations"], 11)
        self.assertEqual(plan["maximum_inference_tasks"], {
            "candidate_preflight": 11, "judge_calibration": 4, "development_extraction": 253,
            "development_translation_judging": 77, "holdout_extraction": 3, "holdout_translation_judging": 2,
        })
        self.assertEqual(plan["maximum_inference_attempts_including_retries"], 700)
        self.assertAlmostEqual(plan["largest_development_extraction_round_reservation_usd"], 1.144)
        self.assertAlmostEqual(plan["development_extraction_reservations_total_usd"], 26.312)

    def test_partial_or_pooled_cohorts_are_provisional(self):
        candidates = [{"model": model, "reasoning": effort} for model, (_, efforts) in MODELS.items()
                      for effort in efforts]
        report = {"operating_conditions": {"protocol": RANKING_PROTOCOL}}
        self.assertEqual(classify_ranking(report, candidates)[0], "comparable")
        self.assertEqual(classify_ranking(report, candidates[:-1])[0], "provisional")
        self.assertEqual(classify_ranking({**report, "retest": {"workers": 4}}, candidates)[0], "provisional")
        self.assertEqual(classify_ranking({}, candidates)[0], "provisional")
        serial = {"operating_conditions": {
            "workers": 1, "max_sdk_retries": 0,
            "schedule": "One case at a time with deterministic rotation of candidate order.",
            "methodology": "Run one attempt and retry once after a timeout.",
        }}
        self.assertEqual(classify_ranking(serial, candidates)[0], "comparable")
        self.assertEqual(classify_ranking(serial, candidates[:-1])[0], "provisional")

    def test_preflight_reuse_and_untouched_holdout_run(self):
        judged = {row[2]: row[3] for row in CALIBRATION}
        client = Mock()
        client.models.retrieve.side_effect = lambda model: SimpleNamespace(id=model)

        def translation(**request):
            candidate = json.loads(request["input"][0]["content"])["candidate"]
            parsed = TranslationVerdict(verdict=judged.get(candidate, "PASS"), explanation="Fixture judgement.")
            usage = SimpleNamespace(input_tokens=100, output_tokens=10, input_tokens_details=None,
                                    output_tokens_details=None)
            return SimpleNamespace(id="judge", model="gpt-5.4-2026-03-05", usage=usage, output=[],
                                   status="completed", output_parsed=parsed)

        client.responses.parse.side_effect = translation

        def extract(doc, client, model, **settings):
            parsed = output(*(field(name, value) for name, value in CASE["extraction"].items()),
                            field("issuing_authority", "Cedar Registry"),
                            document_heading_translation="Registration certificate")
            parsed.model_dump = lambda **kwargs: {"language": "es"}
            response = {"model": model, "tokens": {"input": 500, "cached": 0, "output": 200, "reasoning": 0}}
            return agents.StageResult(output=parsed, exchanges=[{"response": response}], latency_ms=100)

        cases, docs = [], {}
        cases_and_splits = (("CP-K101.pdf", "development"), ("CP-K102.pdf", "development"), ("CP-K103.pdf", "holdout"))
        for index, (filename, split) in enumerate(cases_and_splits):
            raw = (ROOT / "data" / "documents" / filename).read_bytes()
            case = {**CASE, "id": f"case-{index}", "split": split, "sha256": sha256(raw)}
            cases.append(case)
            docs[case["id"]] = ingest(filename, raw)
        dataset = FrozenDataset({"dataset_version": "test", "cases": cases}, "hash", docs)
        with patch("kyb.phase1_eval.agents.extract_document", side_effect=extract) as mock:
            preflight = run_evaluation(dataset, client, smoke_only=True)
            self.assertEqual(mock.call_count, 11)
            mock.reset_mock()
            preflight["candidate_checks"][0].update(available=False, reason="Smoke request timed out.")
            final = run_evaluation(dataset, client, preflight=json.loads(json.dumps(preflight)))
            self.assertEqual(mock.call_count, 23)
            calls = [(call.args[0].name, call.args[2], call.kwargs["effort"]) for call in mock.call_args_list]
            first = [(model, effort) for _, model, effort in calls[:11]]
            second = [(model, effort) for _, model, effort in calls[11:22]]
            self.assertEqual(second, first[1:] + first[:1])
            self.assertEqual([doc for doc, _, _ in calls], ["CP-K101.pdf"] * 11 + ["CP-K102.pdf"] * 11 + ["CP-K103.pdf"])
        self.assertEqual(final["operating_conditions"]["workers"], 1)
        self.assertEqual(final["ranking_status"], "comparable")
        self.assertEqual(len(final["configurations"]), 11)
        self.assertFalse(final["candidate_checks"][0]["available"])
        self.assertEqual(final["status"], "completed")
        self.assertEqual(final["holdout"]["status"], "completed")
        self.assertEqual(final["recommendation"]["model"], "gpt-6-luna")
        self.assertGreater(final["budget"]["known_estimated_spend_usd"], preflight["budget"]["known_estimated_spend_usd"])
        self.assertEqual(final["evaluation_only"]["smoke"]["requests"], 11)


if __name__ == "__main__":
    unittest.main()
