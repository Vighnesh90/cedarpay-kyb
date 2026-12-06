import base64
import json
import unittest
from unittest.mock import patch

import httpx
from openai import OpenAI
from streamlit.testing.v1 import AppTest

from kyb.agents import (LOOKUP_TOOL, AddressVerification, Classification, DecisionRecommendation,
                        Evidence, ExtractedField, Extraction, FraudQuality, Integrity, Match, Matching,
                        Quality, StageResult, identify_document, investigate, run_stage)
from kyb.core import (FIELDS, ROOT, address_lookup_eligible, apply_result, compare, decision, ingest, new_case,
                      read_json, review_case, reverse_corrections, valid_evidence)
from kyb.seed import render_pdf

POLICY = read_json("policies")
PROFILES = {p["account_id"]: p for p in read_json("profiles")}


def seed(rid):
    p = PROFILES[rid].copy()
    return p, ingest(p["file"], (ROOT / "data" / "documents" / p["file"]).read_bytes())


def address_stages(profile, heading="Business address statement", issuer="Cedar State Business Registry"):
    name, address = profile["legal_name"], "410 Lantern Avenue, Portland, OR 97205"
    evidence = lambda text: Evidence(page=1, snippet=text)
    values = {
        "legal_name": name,
        "registration_number": profile["registration_number"],
        "address": address,
        "expiry_date": profile["expiry_date"],
    }
    extraction = Extraction(
        language="English", translation_uncertainty=None, document_heading=heading,
        heading_evidence=evidence(heading), jurisdiction="US", fields=[
            ExtractedField(name=f, value=v, normalized=v if f == "expiry_date" else None,
                           certainty="readable" if v else "missing", evidence=evidence(v) if v else None,
                           translation=None)
            for f, v in {**values, "issuing_authority": issuer}.items()
        ],
    )
    matches = Matching(concern=None, address_interpretation=None, fields=[
        Match(name=f, state=compare(f, v, profile.get(f)), submitted=profile.get(f), observed=v,
              evidence=evidence(v), proposed=v if f == "address" else None) for f, v in values.items()
    ])
    stages = {name: StageResult(output=out) for name, out in {
        "identification": Classification(kind="address_evidence", subtype="statement",
            issuer="Cedar State Business Registry", language="English", jurisdiction="US",
            requirement="Business address", category="address", verdict="acceptable", policy_id="US-ADDR-01",
            evidence=evidence("Business address statement"), uncertainty=None),
        "fraud_quality": FraudQuality(
            quality=Quality(blur=5, readability="Clear", defects=[], flags=[], affected_areas=[],
                            evidence=None, resubmit=False),
            integrity=Integrity(concern="none", signals=[], rationale="No supported anomalies"),
            recommendation="accepted"),
        "extraction": extraction,
        "validation": matches,
        "decision": DecisionRecommendation(disposition="verified", rationale="Required evidence matches"),
    }.items()}
    stages["fraud_quality"].tool_result = {"third_party": {"source": "Test fixture", "status": "clear"}}
    return stages


class GateTests(unittest.TestCase):
    def test_allowed_correction_and_audit_overturn(self):
        profile, doc = seed("CP-K102")
        stages = address_stages(profile)
        outcome, reason = decision(POLICY, profile, doc, stages, {"status": "confirmed"})
        self.assertEqual(outcome, "verified")
        case = new_case(profile, doc)
        apply_result(case, {"outcome": outcome, "reason": reason, "stages": stages}, POLICY, audit_demo=True)
        self.assertEqual(case["profile"]["address"], "410 Lantern Avenue, Portland, OR 97205")
        self.assertEqual(case["audit"], "Selected for audit")
        self.assertEqual(case["corrections"][0]["old"], profile["address"])
        review_case(case, "review", "Escalated for independent audit.")
        self.assertEqual(case["profile"]["address"], profile["address"])
        self.assertTrue(case["corrections"][0]["reversed"])
        self.assertEqual(case["audit"], "Audit completed")
        self.assertEqual(case["outcome"], "review")

    def test_document_address_needs_no_lookup_and_mismatch_blocks(self):
        profile, doc = seed("CP-K102")
        stages = address_stages(profile)
        self.assertEqual(decision(POLICY, profile, doc, stages, {})[0], "verified")
        stages["address_verification"] = StageResult()
        self.assertEqual(decision(POLICY, profile, doc, stages, {})[0], "review")
        stages.pop("address_verification")
        different = {**profile, "address": profile["address"].replace("410", "411")}
        self.assertEqual(decision(POLICY, different, doc, stages, {})[0], "review")
        stages["extraction"].output.fields[0].evidence.snippet = "A fabricated name"
        self.assertEqual(decision(POLICY, profile, doc, stages, {})[0], "review")
        stages["identification"].output = None
        self.assertEqual(decision(POLICY, profile, doc, stages, {})[0], "error")

    def test_missing_address_lookup_must_bind_same_registered_business_and_onboarding_address(self):
        profile, printed = seed("CP-K102")
        profile["registration_number"] = "CS-74102"
        profile["locality"], profile["region"] = "Portland", "OR"
        data = render_pdf("Business address statement", "Cedar State Business Registry",
                          [("LEGAL NAME", profile["legal_name"]), ("REGISTRATION NUMBER", "CS-74102"),
                           ("EXPIRY DATE", profile["expiry_date"])], [], 1)
        doc = ingest("unaddressed.pdf", data)
        stages = address_stages(profile)
        extraction = stages["extraction"].output
        missing_address = next(field for field in extraction.fields if field.name == "address")
        missing_address.value, missing_address.certainty, missing_address.evidence = None, "missing", None
        next(field for field in stages["validation"].output.fields if field.name == "address").evidence = None
        inputs = (extraction, stages["identification"].output, stages["fraud_quality"].output)
        self.assertTrue(address_lookup_eligible(POLICY, profile, doc, *inputs))
        self.assertFalse(address_lookup_eligible(POLICY, profile, printed, *inputs))
        stages["fraud_quality"].output.quality.defects = ["cropped"]
        self.assertFalse(address_lookup_eligible(POLICY, profile, doc, *inputs))
        stages["fraud_quality"].output.quality.defects = []
        observed = "410 Lantern Avenue, Portland, OR 97205"
        lookup = AddressVerification(status="found", address=observed, rationale="Matched a registry entry")
        stages["address_verification"] = StageResult(output=lookup)
        receipt = {"source": "Simulated business registry", "status": "found", "trusted": True,
                   "legal_name": profile["legal_name"], "registration_number": "CS-74102",
                   "country": "US", "address": observed, "locality": "Portland", "region": "OR"}
        stages["address_verification"].tool_result = receipt
        self.assertEqual(decision(POLICY, profile, doc, stages, receipt)[0], "verified")
        address_match = next(field for field in stages["validation"].output.fields if field.name == "address")
        address_match.state = "Normalized match"
        self.assertEqual(decision(POLICY, profile, doc, stages, receipt)[0], "verified")
        for change in ({"trusted": False}, {"legal_name": "Another merchant"},
                       {"registration_number": "CS-99999"}, {"country": "CA"},
                       {"locality": "Salem"}, {"address": "999 Sample Road"}, {"source": None}):
            with self.subTest(change=change):
                wrong = {**receipt, **change}
                stages["address_verification"].tool_result = wrong
                self.assertEqual(decision(POLICY, profile, doc, stages, wrong)[0], "review")
        changed_onboarding = {**profile, "address": "100 Example Avenue"}
        stages["address_verification"].tool_result = receipt
        self.assertEqual(decision(POLICY, changed_onboarding, doc, stages, receipt)[0], "review")
        lookup.status, lookup.address = "not_found", None
        no_result = {"source": "Simulated business registry", "status": "not_found", "trusted": False}
        stages["address_verification"].tool_result = no_result
        self.assertEqual(decision(POLICY, profile, doc, stages, no_result)[0], "more_evidence")

    def test_overall_recommendation_cannot_override_evidence_or_third_party_signal(self):
        profile, doc = seed("CP-K102")
        stages = address_stages(profile)
        stages["decision"].output.disposition = "review"
        self.assertEqual(decision(POLICY, profile, doc, stages, {})[0], "review")
        stages["decision"].output.disposition = "verified"
        stages["fraud_quality"].tool_result = {"third_party": {"status": "hit", "source": "Test"}}
        self.assertEqual(decision(POLICY, profile, doc, stages, {})[0], "review")
        stages["fraud_quality"].tool_result = {}
        self.assertEqual(decision(POLICY, profile, doc, stages, {})[0], "review")

    def test_duplicate_registration_candidates_block_even_when_models_miss_conflict(self):
        profile, doc = seed("CP-K104")
        stages = address_stages(profile, heading="Registration certificate")
        stages["identification"] = identify_document(POLICY, profile, doc, stages["extraction"].output)
        outcome, reason = decision(POLICY, profile, doc, stages, {})
        self.assertEqual(outcome, "review")
        self.assertIn("conflicting registration number", reason)

    def test_document_eligibility_uses_the_sourced_issuer_and_heading(self):
        profile, good = seed("CP-K101")
        title = "Registration certificate"
        local_policy = lambda doc, extraction: identify_document(POLICY, profile, doc, extraction)
        extracted = address_stages(profile, heading=title)["extraction"].output
        extracted.document_kind = "other"
        valid = local_policy(good, extracted)
        self.assertEqual((valid.output.kind, valid.output.verdict), ("registration_certificate", "acceptable"))
        self.assertEqual(valid.tool_result["execution"], "deterministic")
        self.assertEqual(valid.exchanges, [])
        self.assertEqual(valid.estimated_cost, 0.0)

        heading = "Board meeting minutes"
        minutes = ingest("minutes.pdf", render_pdf(heading, "", [("LEGAL NAME", profile["legal_name"])], [], 1))
        extracted_minutes = address_stages(profile, heading=heading, issuer="")["extraction"].output
        self.assertEqual(local_policy(minutes, extracted_minutes).output.verdict, "unacceptable")

        for issuer, expected in (("Cloudline Corporate Filing Service", "unacceptable"), ("", "uncertain")):
            with self.subTest(issuer=issuer):
                # A source mention of the allowed registry in the document body cannot act as issuer.
                source = render_pdf(title, issuer, [("LEGAL NAME", profile["legal_name"])],
                                    ["Cedar State Business Registry"], 1)
                doc = ingest("issuer.pdf", source)
                actual = address_stages(profile, heading=title, issuer=issuer)["extraction"].output
                self.assertEqual(local_policy(doc, actual).output.verdict, expected)
                self.assertEqual(local_policy(doc, extracted).output.verdict, "uncertain")

    def test_source_pagination_blocks_missing_pages_independently_of_quality_stage(self):
        profile, doc = seed("CP-K109")
        stages = address_stages(profile)
        self.assertFalse(stages["fraud_quality"].output.quality.defects)
        outcome, reason = decision(POLICY, profile, doc, stages, {})
        self.assertEqual(outcome, "resubmit")
        self.assertIn("source pagination", reason)

    def test_partial_source_value_and_disagreeing_reconciliation_are_never_approved(self):
        profile, doc = seed("CP-K102")
        profile["legal_name"] = "Northstar Goods"
        stages = address_stages(profile)
        result = decision(POLICY, profile, doc, stages, {"status": "confirmed"})
        self.assertEqual(result[0], "review")
        self.assertIn("complete legal name", result[1])

        profile, doc = seed("CP-K102")
        stages = address_stages(profile)
        stages["validation"].output.fields[0].observed = "Another business LLC"
        result = decision(POLICY, profile, doc, stages, {"status": "confirmed"})
        self.assertEqual(result[0], "review")
        self.assertIn("check disagree", result[1])

    def test_expiry_uses_source_date_instead_of_model_normalization(self):
        profile, doc = seed("CP-K111")
        stages = address_stages(profile)
        expiry = ExtractedField(name="expiry_date", value="2025-11-30", normalized="2027-11-30",
                                certainty="readable", evidence=Evidence(page=1, snippet="2025-11-30"),
                                translation=None)
        extraction = stages["extraction"].output
        extraction.fields = [field for field in extraction.fields if field.name != "expiry_date"] + [expiry]
        self.assertNotEqual(decision(POLICY, profile, doc, stages, {"status": "confirmed"})[0], "verified")

    def test_expired_document_cannot_pass_when_model_omits_expiry(self):
        profile, doc = seed("CP-K111")
        stages = address_stages(profile)
        extraction = stages["extraction"].output
        extraction.fields = [field for field in extraction.fields if field.name != "expiry_date"]
        outcome, reason = decision(POLICY, profile, doc, stages, {})
        self.assertEqual(outcome, "resubmit")
        self.assertIn("has expired", reason)

    def test_conflicting_or_unsupported_labeled_expiry_dates_require_review(self):
        profile, _ = seed("CP-K102")
        stages = address_stages(profile)
        values = [("LEGAL NAME", profile["legal_name"]), ("BUSINESS ADDRESS", "410 Lantern Avenue, Portland, OR 97205")]
        for notes in (["Expires: 12/02/28"], ["Expires: 2025-01-01", "Valid until 2028-01-01"]):
            with self.subTest(notes=notes):
                pdf = render_pdf("Business address statement", "Cedar State Business Registry", values, notes, 1)
                self.assertEqual(decision(POLICY, profile, ingest("record.pdf", pdf), stages, {})[0], "review")

    def test_expiry_must_match_both_the_document_and_onboarding(self):
        profile, doc = seed("CP-K102")
        stages = address_stages(profile)
        different = {**profile, "expiry_date": "2029-05-05"}
        self.assertEqual(decision(POLICY, different, doc, stages, {})[0], "review")
        expiry = next(field for field in stages["extraction"].output.fields if field.name == "expiry_date")
        expiry.value = expiry.normalized = "2029-05-05"
        self.assertEqual(decision(POLICY, profile, doc, stages, {})[0], "review")

    def test_audit_reversal_preserves_a_later_record_edit(self):
        profile, doc = seed("CP-K102")
        stages = address_stages(profile)
        outcome, reason = decision(POLICY, profile, doc, stages, {"status": "confirmed"})
        case = new_case(profile, doc)
        apply_result(case, {"outcome": outcome, "reason": reason, "stages": stages}, POLICY)
        later_address = "100 Main Street"
        case["profile"]["address"] = later_address
        reverse_corrections(case)
        self.assertEqual(case["profile"]["address"], later_address)
        self.assertFalse(case["corrections"][0]["reversed"])

    def test_multiple_pages_partial_coverage_and_bad_upload(self):
        profile, long_doc = seed("CP-K116")
        self.assertEqual(long_doc.pages, 28)
        self.assertLess(len(long_doc.selected), long_doc.pages)
        self.assertIn(26, long_doc.selected)
        outcome, reason = decision(POLICY, profile, long_doc, address_stages(profile), {})
        self.assertEqual(outcome, "review")
        self.assertIn("Only selected pages", reason)
        self.assertFalse(valid_evidence(Evidence(page=27, snippet="Source"), long_doc, True))
        _, photo = seed("CP-K108")
        self.assertFalse(valid_evidence(Evidence(page=1, snippet="Registration certificate"), photo, True))
        with self.assertRaises(ValueError):
            ingest("bad.pdf", b"%PDF-1.6\ncorrupted")
        for rid in PROFILES:
            _, doc = seed(rid)
            self.assertGreater(len(doc.preview(1)), 100)


class ResponsesContract(unittest.TestCase):
    def test_investigation_runs_extraction_before_downstream_stages_and_skips_unneeded_lookup(self):
        profile, doc = seed("CP-K102")
        stages = address_stages(profile)
        calls = []
        models = {"extraction": "gpt-5.4", "fraud_quality": "gpt-6-luna",
                  "validation": "gpt-5.4-mini", "decision": "gpt-5.4"}
        efforts = {"extraction": "medium", "fraud_quality": "high", "validation": "low", "decision": "low"}

        def mock_stage(name, client, model, context, *args, **kwargs):
            calls.append(name)
            self.assertEqual((model, kwargs["effort"]), (models[name], efforts[name]))
            self.assertNotIn("golden", json.dumps(context))
            if name == "fraud_quality":
                self.assertEqual(context["extraction"], stages["extraction"].output.model_dump())
            if name == "extraction":
                self.assertNotIn("submitted", context)
                self.assertEqual(set(context["field_names"]), {*FIELDS, "issuing_authority"})
            if name == "validation":
                self.assertEqual(set(context["submitted"]), set(FIELDS))
                self.assertNotIn("issuing_authority", {row["name"] for row in context["extracted"]})
            if name == "decision":
                self.assertIn("validation", context["findings"])
            return stages[name]

        with patch("kyb.agents.run_stage", side_effect=mock_stage):
            result = investigate(doc, profile, POLICY, models=models, client=object(), efforts=efforts)
        self.assertEqual(calls, ["extraction", "fraud_quality", "validation", "decision"])
        self.assertEqual(result["stages"]["identification"].exchanges, [])
        self.assertEqual(result["stages"]["identification"].tool_result["verdict"], "acceptable")
        self.assertEqual(result["outcome"], "verified")

    def test_extraction_sends_rendered_pages_and_records_no_image_bytes(self):
        profile, doc = seed("CP-K102")
        expected = address_stages(profile)["extraction"].output

        def handle(req):
            body = json.loads(req.content)
            content = body["input"][0]["content"]
            self.assertNotIn("submitted", json.loads(content[0]["text"]))
            images = [part for part in content if part["type"] == "input_image"]
            self.assertEqual(len(images), doc.pages)
            prefix, data = images[0]["image_url"].split(",", 1)
            self.assertTrue(prefix.startswith("data:image/"))
            self.assertFalse(base64.b64decode(data).startswith(b"%PDF"))
            self.assertFalse(any(part["type"] == "input_file" for part in content))
            return httpx.Response(200, json={
                "id": "resp_image", "object": "response", "status": "completed", "created_at": 1,
                "model": "gpt-5.4-mini", "output": [{
                    "type": "message", "id": "msg_image", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": expected.model_dump_json(), "annotations": []}],
                }],
            })

        with OpenAI(api_key="fixture", http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
            result = run_stage("extraction", client, "gpt-5.4-mini",
                               {"field_names": [*FIELDS, "issuing_authority"]}, document=doc)
        self.assertEqual(result.output, expected)
        self.assertNotIn("data:image/", json.dumps(result.exchanges))
        self.assertEqual([part["source_page"] for part in result.exchanges[0]["request"]["input"]
                          if part.get("type") == "input_image"], list(doc.selected))

    def test_tool_roundtrip_uses_only_authorized_address_and_preserves_raw_output(self):
        calls, provider_calls = [], []
        query = {"legal_name": "Test fixture", "country": "US", "registration_number": "CS-00000"}

        def handle(req):
            body = json.loads(req.content)
            calls.append(body)
            self.assertEqual(req.url.path, "/v1/responses")
            self.assertFalse(body["store"])
            self.assertEqual(body["reasoning"], {"effort": "low"})
            self.assertNotIn("golden", json.dumps(body))
            if len(calls) == 1:
                self.assertEqual(body["tools"], [LOOKUP_TOOL])
                output = [{"type": "function_call", "id": "fc_test", "name": LOOKUP_TOOL["name"],
                           "call_id": "call_test", "arguments": "{}", "status": "completed"}]
            else:
                self.assertEqual(body["input"][-1]["type"], "function_call_output")
                self.assertEqual(body["tool_choice"], "none")
                content = {"status": "found", "address": "Sample Street", "rationale": "Receipt matches"}
                output = [{"type": "message", "id": "msg_test", "role": "assistant", "status": "completed",
                           "content": [{"type": "output_text", "text": json.dumps(content), "annotations": []}]}]
            return httpx.Response(200, json={"id": "resp_test", "object": "response", "status": "completed",
                    "created_at": 1, "model": "gpt-5.4-mini", "output": output,
                    "usage": {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110,
                              "input_tokens_details": {"cached_tokens": 0},
                              "output_tokens_details": {"reasoning_tokens": 0}}})

        def provider(value):
            provider_calls.append(value)
            return {"source": "Test fixture", "status": "found", "address": "Sample Street"}

        with OpenAI(api_key="fixture", http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
            result = run_stage("address_verification", client, "gpt-5.4-mini", {"lookup": query},
                               authorized_address=query, provider=provider, effort="low")
        self.assertIsNone(result.error)
        self.assertEqual(result.output.address, "Sample Street")
        self.assertEqual(provider_calls, [query])
        self.assertEqual(len(result.exchanges), 2)
        self.assertGreater(result.estimated_cost, 0)


class StreamlitFlow(unittest.TestCase):
    @staticmethod
    def click(app, label):
        return next(button for button in app.button if button.label == label).click().run()

    def test_baseline_live_approval_and_review_navigation(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Accept payments")
        self.assertIn("Legal business name", [caption.value for caption in app.caption])
        self.assertIn("Document expiry date", [caption.value for caption in app.caption])
        self.assertEqual(len(app.selectbox(key="demo-scenario").options), 5)
        self.assertIn("Verify your business", [heading.value for heading in app.subheader])
        completed = [item.proto.body for item in app.get("html") if "cedar-completed" in item.proto.body]
        self.assertTrue(any("Business details" in item for item in completed))
        self.click(app, "Review & activate")
        self.assertIn("Review and activate", [heading.value for heading in app.subheader])
        self.click(app, "Verify business")
        self.assertIn("Verify your business", [heading.value for heading in app.subheader])
        app.radio(key="workflow").set_value("Before AI").run()
        uploader, = app.get("file_uploader")
        self.assertTrue(uploader.proto.id.endswith("upload-CP-KM01-Before AI"))
        self.assertEqual(list(uploader.proto.type), [".pdf", ".png", ".jpg", ".jpeg"])
        self.assertTrue(next(button for button in app.button if button.label == "Submit uploaded document").disabled)
        app.button(key="sample-CP-KM01-Before AI").click().run()
        self.assertTrue(any("24 hours" in message.value for message in app.info))
        self.assertFalse(app.metric)
        self.click(app, "Go to home")
        self.assertEqual(app.title[0].value, "Home")
        self.assertTrue(any("Payments are disabled until" in message.value for message in app.warning))
        metrics = {metric.label: metric.value for metric in app.metric}
        self.assertEqual(metrics, {"Gross volume": "US$0.00", "Transactions": "0",
                                   "Refunds": "0", "Payments": "Disabled"})
        self.assertEqual([tab.label for tab in app.tabs], ["Transactions", "Account activity"])
        app.selectbox(key="cedar-activity-period").set_value("Last 30 days").run()
        self.assertTrue(app.dataframe[0].value.empty)
        self.click(app, "Return to verification")
        self.assertIn("Review and activate", [heading.value for heading in app.subheader])
        profile, _ = seed("CP-K102")
        result = {"stages": address_stages(profile), "outcome": "verified", "reason": "Test policy pass",
                  "latency_ms": 500, "estimated_cost": None}
        app.radio(key="workflow").set_value("After AI").run()
        with patch("kyb.agents.investigate", return_value=result):
            app.button(key="sample-CP-K102-After AI").click().run()
        self.assertEqual([message.value for message in app.success], ["Your business is verified."])
        self.assertIn("Review and activate", [heading.value for heading in app.subheader])
        self.assertNotIn("Submit another document", [button.label for button in app.button])
        self.click(app, "Verify business")
        self.assertIn("Verify your business", [heading.value for heading in app.subheader])
        self.assertNotIn("Submit included sample", [button.label for button in app.button])
        self.click(app, "View verification status")
        self.assertIn("Review and activate", [heading.value for heading in app.subheader])
        self.click(app, "Go to home")
        self.assertEqual(app.title[0].value, "Home")
        self.assertFalse(any("Payments are disabled until" in message.value for message in app.warning))
        self.assertIn("Enabled", next(metric.value for metric in app.metric if metric.label == "Payments"))
        for view in ("Risk Operations", "Evaluation lab", "Business impact"):
            app.radio(key="workspace").set_value(view).run()
            self.assertFalse(app.exception)
            self.assertNotIn("Inspect field or finding", [item.label for item in app.selectbox])

    def test_manual_approval_enables_payments_with_missed_evidence(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        self.assertEqual(app.radio(key="workflow").options, ["Before AI", "After AI"])
        app.radio(key="workflow").set_value("Before AI").run()
        app.button(key="sample-CP-KM01-Before AI").click().run()
        self.click(app, "Go to home")
        self.assertEqual(next(metric.value for metric in app.metric if metric.label == "Payments"), "Disabled")
        app.radio(key="workspace").set_value("Risk Operations").run()
        self.assertEqual(app.radio(key="risk-workflow").options, ["Before AI", "After AI"])
        self.assertEqual(app.selectbox(key="review-case-Before AI").options, ["Larkspur Supply LLC"])
        app.radio(key="risk-workflow").set_value("After AI").run()
        self.assertTrue(any("Submit a document in After AI" in item.value for item in app.info))
        app.radio(key="risk-workflow").set_value("Before AI").run()
        self.assertTrue(app.button(key="cedar-manual-approve").disabled)
        app.text_input(key="cedar-manual-registration-number").set_value("CS-74142").run()
        self.assertTrue(app.button(key="cedar-manual-approve").disabled)
        app.text_input(key="cedar-manual-address").set_value("12 Willow Junction, Portland, OR 97205").run()
        self.assertFalse(app.button(key="cedar-manual-approve").disabled)
        self.click(app, "Approve manually")
        self.assertFalse(app.exception)
        self.assertEqual(app.title[0].value, "Home")
        self.assertIn("Enabled", next(metric.value for metric in app.metric if metric.label == "Payments"))
        self.assertTrue(any("fraudulent sample account" in message.value for message in app.warning))
        case = app.session_state["cases"][("CP-KM01", "Before AI")]
        self.assertEqual(case["outcome"], "human_verified")
        self.assertTrue(case["manual_review"]["registration_match_assumed"])
        self.assertEqual(case["manual_review"]["recorded_registration_number"], "CS-74142")
        self.assertFalse(case["manual_review"]["registration_matches_registry"])
        self.assertEqual(len(case["manual_review"]["omitted_checks"]), 2)
        self.assertIn(case["profile"]["registration_number"], case["document"].source_text(1))

        app.radio(key="workspace").set_value("Risk Operations").run()
        for action in ("Reveal typography check", "Search business registry"):
            self.click(app, action)
        self.assertTrue(any("different typeface" in message.value for message in app.warning))
        self.assertTrue(any("21 Willow Junction" in message.value for message in app.text))
        self.assertNotIn("Approve manually", [button.label for button in app.button])
        self.assertEqual(len(case["manual_review"]["omitted_checks"]), 2)

    def test_manual_review_keeps_registry_mismatch_unverified(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        app.radio(key="workflow").set_value("Before AI").run()
        app.button(key="sample-CP-KM01-Before AI").click().run()
        self.click(app, "View in Risk Operations")
        self.click(app, "Search business registry")
        app.text_input(key="cedar-manual-registration-number").set_value("CS-74124")
        app.text_input(key="cedar-manual-address").set_value("21 Willow Junction, Portland, OR 97205").run()
        self.assertTrue(app.button(key="cedar-manual-approve").disabled)
        self.assertTrue(any("recorded values differ" in message.value for message in app.warning))
        self.click(app, "Keep in review")
        self.assertFalse(app.exception)
        case = app.session_state["cases"][("CP-KM01", "Before AI")]
        self.assertEqual(case["outcome"], "review")
        self.assertTrue(case["manual_review"]["registry_lookup_performed"])
        self.assertTrue(case["manual_review"]["registration_matches_registry"])
        self.assertTrue(case["manual_review"]["address_matches_registry"])

    def test_merchant_can_edit_only_the_four_submitted_fields(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        inputs = {entry.label: entry for entry in app.text_input}
        self.assertEqual(set(inputs), {"Legal business name", "Registration number",
                                       "Registered business address", "Document expiry date"})
        inputs["Document expiry date"].set_value("not a date")
        self.click(app, "Save business details")
        self.assertTrue(app.error)
        next(entry for entry in app.text_input if entry.label == "Document expiry date").set_value("2029-12-05")
        self.click(app, "Save business details")
        self.assertFalse(app.error)
        result = {"stages": {}, "outcome": "review", "reason": "Fixture mismatch", "latency_ms": 0,
                  "estimated_cost": None}
        with patch("kyb.agents.investigate", return_value=result) as investigate_mock:
            app.button(key="sample-CP-K102-After AI").click().run()
        self.assertEqual(investigate_mock.call_args.args[1]["expiry_date"], "2029-12-05")

    def test_eval_lab_previews_actual_specimens_and_preserves_local_eligibility(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        app.radio(key="workspace").set_value("Evaluation lab").run()
        self.assertEqual([tab.label for tab in app.tabs], ["Results", "Sample documents", "Run a test"])
        self.assertNotIn("Model stage to vary", [widget.label for widget in app.selectbox])
        specimen = app.selectbox(key="sample-document")
        self.assertEqual(len(specimen.options), len(PROFILES))
        specimen.set_value("CP-K129").run()
        self.assertFalse(app.exception)
        self.assertIn("Issuing authority obscured in image", [heading.value for heading in app.subheader])
        app.selectbox(key="evaluation-test-setup").set_value("Custom model comparison").run()
        self.assertFalse(app.exception)
        stages = next(widget.options for widget in app.selectbox if widget.label == "Model stage to vary")
        self.assertNotIn("Document eligibility", stages)


if __name__ == "__main__":
    unittest.main()
