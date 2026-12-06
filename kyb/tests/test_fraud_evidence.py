import base64
import json
import unittest

import httpx
import pymupdf
from openai import OpenAI

from kyb.agents import cedar_guard_contract, run_cedar_guard, run_stage
from kyb.core import ingest


def annotated_document():
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=200, height=100)
        page.insert_text((25, 35), "Registration number")
        block = page.add_rect_annot(pymupdf.Rect(20, 20, 90, 40))
        block.set_colors(fill=(0, 0, 0), stroke=(0, 0, 0))
        block.update()
        pdf.set_metadata({"creator": "private editor name", "producer": "private producer name"})
        return ingest("private-evaluation-filename.pdf", pdf.tobytes())


def assessment(risk, signals=()):
    return {"visual_tampering": {"risk_level": risk, "signals": list(signals), "rationale": "Visible assessment."}}


def response(content, status="completed", reason=None):
    return httpx.Response(200, json={
        "id": "resp_fixture", "object": "response", "created_at": 1, "status": status, "model": "gpt-6-luna",
        "incomplete_details": {"reason": reason} if reason else None,
        "output": [{"type": "message", "id": "msg_fixture", "status": status, "role": "assistant", "content": [
            {"type": "output_text", "text": json.dumps(content), "annotations": []},
        ]}],
        "usage": {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110,
                  "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 2}},
    })


class CedarGuardEvidenceTest(unittest.TestCase):
    def test_upload_and_evaluation_use_same_visual_only_request_and_preserve_annotations(self):
        document = annotated_document()
        requests = []

        def handle(request):
            body = json.loads(request.content)
            requests.append(body)
            context, label, image = body["input"][0]["content"]
            self.assertEqual(json.loads(context["text"].removeprefix("Document context: ")),
                             {"total_pages": 1, "pages_supplied": [1]})
            self.assertEqual(label["text"], "Uploaded page 1")
            self.assertEqual(image["detail"], "high")
            raster = pymupdf.Pixmap(base64.b64decode(image["image_url"].split(",", 1)[1]))
            self.assertLess(max(raster.pixel(120, 75)), 12)
            self.assertEqual(body["reasoning"], {"effort": "low"})
            self.assertFalse(body["store"])
            self.assertEqual(body["text"], cedar_guard_contract("gpt-6-luna", "low")["request"]["text"])
            for secret in (document.name, "private editor name", "private producer name", "benchmark ground truth"):
                self.assertNotIn(secret, json.dumps(body))
            return response(assessment("LOW"))

        with OpenAI(api_key="fixture", http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
            evaluation = run_cedar_guard(document, client, "gpt-6-luna", effort="low")
            upload = run_stage("cedar_guard", client, "gpt-6-luna", {
                "golden": "benchmark ground truth", "controlled_test_fixture": True,
                "metadata": {"creator": "private editor name"}, "submitted_registration_number": "private declaration",
            }, document, effort="low")
        self.assertEqual(requests[0], requests[1])
        self.assertEqual(evaluation.output, upload.output)
        self.assertEqual(evaluation.output.visual_tampering.risk_level, "LOW")
        self.assertNotIn("data:image", json.dumps(evaluation.exchanges))

    def test_supporting_evidence_must_be_concrete_and_on_a_supplied_page(self):
        document = annotated_document()
        finding = {"signal": "Text overlay", "page_number": 1, "affected_field": "registration_number",
                   "supporting_evidence": "A patch edge is visible behind the registration number."}
        scenarios = [
            (assessment("HIGH", [finding]), "HIGH"),
            (assessment("UNABLE_TO_ASSESS"), "UNABLE_TO_ASSESS"),
            (assessment("LOW", [finding]), None),
            (assessment("HIGH"), None),
            (assessment("HIGH", [{**finding, "page_number": 2}]), None),
            (assessment("HIGH", [{**finding, "supporting_evidence": " "}]), None),
            (assessment("high", [finding]), None),
        ]
        for payload, expected in scenarios:
            with self.subTest(payload=payload):
                transport = httpx.MockTransport(lambda _: response(payload))
                with OpenAI(api_key="fixture", http_client=httpx.Client(transport=transport)) as client:
                    result = run_cedar_guard(document, client, "gpt-6-luna", effort="low")
                actual = result.output.visual_tampering.risk_level if result.output else None
                self.assertEqual(actual, expected)
                self.assertEqual(len(result.exchanges), 1)

    def test_truncated_output_retries_once_and_keeps_both_costs(self):
        document = annotated_document()
        caps = []

        def handle(request):
            caps.append(json.loads(request.content)["max_output_tokens"])
            if len(caps) == 1:
                return response({}, "incomplete", "max_output_tokens")
            return response(assessment("LOW"))

        with OpenAI(api_key="fixture", http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
            result = run_cedar_guard(document, client, "gpt-6-luna", effort="low")
        self.assertEqual(caps, [6_000, 12_000])
        self.assertEqual(result.output.visual_tampering.risk_level, "LOW")
        self.assertEqual(result.exchanges[1]["retry_reason"], "max_output_tokens")
        self.assertAlmostEqual(result.estimated_cost, .00003)

    def test_evaluation_can_disable_internal_retry_and_sdk_timeouts_do_not_repeat(self):
        document = annotated_document()
        calls = []

        def handle(request):
            calls.append(request)
            if len(calls) == 1:
                return response({}, "incomplete", "max_output_tokens")
            raise httpx.ReadTimeout("transport timed out")

        with OpenAI(api_key="fixture", max_retries=2, http_client=httpx.Client(transport=httpx.MockTransport(handle))) as client:
            truncated = run_cedar_guard(document, client, "gpt-6-luna", effort="low", cap_retry=False)
            failure = run_cedar_guard(document, client, "gpt-6-luna", effort="low")
        self.assertEqual(len(calls), 2)
        self.assertIsNone(truncated.output)
        self.assertIsNone(failure.output)
        self.assertEqual(truncated.exchanges[0]["response"]["incomplete_reason"], "max_output_tokens")
        self.assertEqual(failure.exchanges[0]["provider_error"]["type"], "APITimeoutError")


if __name__ == "__main__":
    unittest.main()
