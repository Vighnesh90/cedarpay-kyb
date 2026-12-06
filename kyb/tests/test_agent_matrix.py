import os
import unittest
from unittest.mock import patch

from kyb.agent_matrix import run, score_configurations, source_lookup_probe
from kyb.agents import (BASELINE_MODEL, BASELINE_REASONING, AddressVerification, Evidence, ExtractedField,
                        Extraction, StageResult, identify_document)
from kyb.core import ROOT, ingest, read_json
from kyb.evaluate import address_checks, decision_checks, rank_matrix, simulated_provider


class MatrixTests(unittest.TestCase):
    def test_validation_input_is_frozen_without_expected_labels(self):
        calls = []
        extraction = Extraction(language="English", fields=[], translation_uncertainty=None)

        def recorded(stage, client, model, context, *args, **kwargs):
            calls.append((stage, model, context, kwargs["effort"]))
            return StageResult(output=extraction if stage == "extraction" else None)

        with patch.dict("os.environ", {"KYB_REASONING_VALIDATION": "medium"}), patch(
            "kyb.agent_matrix.run_evaluated_stage", side_effect=recorded
        ):
            report = run(["CP-K101"], ["model-a", "model-b"], ["low", "high"], None,
                         stages=["validation"], workers=1)
            self.assertEqual(os.environ["KYB_REASONING_VALIDATION"], "medium")
        validation = calls[1:]
        self.assertEqual([entry[0] for entry in calls], ["extraction", *(["validation"] * 4)])
        self.assertEqual((calls[0][1], calls[0][3]), (BASELINE_MODEL, BASELINE_REASONING))
        self.assertEqual([entry[3] for entry in validation], ["low", "high", "low", "high"])
        self.assertTrue(all(entry[2] == validation[0][2] for entry in validation))
        self.assertEqual(set(validation[0][2]), {"required_fields", "submitted", "extracted", "external_address"})
        self.assertEqual(validation[0][2]["extracted"], [])
        self.assertEqual(report["configurations"][0]["stages"]["validation"]["metrics"]
                         ["Validation · reconciliation"], [0, 4])
        self.assertEqual(report["deterministic_stages"], ["identification", "decision"])
        self.assertNotIn("identification", report["configurations"][0]["stages"])
        self.assertEqual(report["deterministic_identification"]["cases"]["CP-K101"]["exchanges"], [])

    def test_local_identification_cannot_enter_a_model_comparison(self):
        with self.assertRaisesRegex(ValueError, "identification runs deterministically"):
            run(["CP-K101"], ["model-a"], ["low"], None, stages=["identification"])

    def test_exact_weights_and_latency_distribution(self):
        base = {"eligible": 3, "available": 3, "priced_cases": 3, "accuracy": 0.75}
        faster_typical = {**base, "p50_ms": 1, "p90_ms": 10, "mean_case_cost_usd": 2}
        faster_tail = {**base, "p50_ms": 4, "p90_ms": 5, "mean_case_cost_usd": 1}
        incomplete = {**base, "p50_ms": 0.1, "p90_ms": 0.1, "mean_case_cost_usd": 0.1, "available": 2}
        score_configurations([{"stages": {"extraction": row}} for row in (faster_typical, faster_tail, incomplete)])
        self.assertEqual(faster_typical["latency_score"], 0.75)
        self.assertEqual(faster_tail["latency_score"], 0.25)
        self.assertEqual(faster_typical["cost_score"], 0)
        self.assertEqual(faster_tail["cost_score"], 1)
        self.assertEqual(faster_typical["composite_score"], 67.5)
        self.assertEqual(faster_tail["composite_score"], 72.5)
        self.assertIsNone(incomplete["composite_score"])

    def test_composite_winner_ties_break_by_accuracy_then_cost(self):
        base = {"composite_score": 82, "accuracy": .9, "mean_case_cost_usd": .1, "p50_ms": 900, "p90_ms": 1000}
        configurations = [
            {"model": "alpha", "reasoning_effort": "low", "stages": {"extraction": base}},
            {"model": "beta", "reasoning_effort": "high",
             "stages": {"extraction": {**base, "mean_case_cost_usd": .05}}},
            {"model": "gamma", "reasoning_effort": "medium",
             "stages": {"extraction": {**base, "accuracy": .8, "mean_case_cost_usd": .01}}},
        ]
        winner = rank_matrix(configurations)["extraction"]
        self.assertEqual((winner["model"], winner["reasoning_effort"]), ("beta", "high"))
        self.assertEqual(rank_matrix(reversed(configurations))["extraction"], winner)

    def test_decision_abstention_is_not_false_rejection_or_success(self):
        metrics = {}
        decision_checks(metrics, "Decision", "review", "verified")
        decision_checks(metrics, "Decision", "verified", "review")
        decision_checks(metrics, "Decision", None, "review")
        self.assertEqual(metrics["Decision · correct disposition"], [0, 3])
        self.assertEqual(metrics["Decision · false rejection"], [0, 1])
        self.assertEqual(metrics["Decision · false acceptance"], [1, 2])
        self.assertEqual(metrics["Decision · abstention"], [2, 3])

    def test_address_stage_requires_the_actual_result_and_normalized_address(self):
        query = {"legal_name": "Grove Bicycle LLC", "country": "US", "registration_number": "CS-74121"}
        receipt = simulated_provider(query)
        label = {"lookup_status": "found", "lookup_address": "1 Paper Lantern Plaza, Portland, OR 97205"}
        output = AddressVerification(status="found", address=label["lookup_address"].lower(),
                                     rationale="Matched registry")
        metrics = {}
        address_checks(metrics, label, receipt, output)
        address_checks(metrics, label, receipt, None)
        address_checks(metrics, label, {**receipt, "address": "2 Paper Lantern Plaza"}, output)
        denied = simulated_provider({**query, "registration_number": "CS-00001"})
        refused = AddressVerification(status="not_found", address=None, rationale="Conflicting identity")
        address_checks(metrics, {"lookup_status": "ambiguous"}, denied, refused)
        self.assertEqual(metrics["Address verification · lookup disposition"], [2, 4])

    def test_four_lookup_probes_require_source_grounding_and_explicit_missing_address(self):
        profiles = {row["account_id"]: row for row in read_json("profiles")}
        labels = read_json("golden")
        policy = read_json("policies")
        eligible = ["CP-K121", "CP-K122", "CP-K123", "CP-K124"]
        for rid in [*eligible, "CP-K118"]:
            profile, label = profiles[rid], labels[rid]
            doc = ingest(profile["file"], (ROOT / "data" / "documents" / profile["file"]).read_bytes())
            findings = [ExtractedField(name=name, value=value, normalized=None, certainty="readable",
                                       evidence=Evidence(page=1, snippet=value), translation=None)
                        for name, value in label["fields"].items() if name != "address"]
            extraction = Extraction(language="English", fields=[
                *findings, ExtractedField(name="address", value=None, normalized=None, certainty="missing",
                                          evidence=None, translation=None)],
                translation_uncertainty=None, document_heading="Business address statement",
                heading_evidence=Evidence(page=1, snippet="Business address statement"), jurisdiction="US",
            )
            identified = identify_document(policy, profile, doc, extraction)
            _, query = source_lookup_probe(policy, profile, doc, extraction, identified.output)
            self.assertEqual(query is not None, rid in eligible, rid)
            extraction.fields.pop()
            _, uninformed = source_lookup_probe(policy, profile, doc, extraction, identified.output)
            self.assertIsNone(uninformed)
