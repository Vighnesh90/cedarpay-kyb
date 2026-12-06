"""Run a scoped real-document extraction pilot from ExtractBench public filings."""
import argparse
import base64
import hashlib
import json
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

import pymupdf
from openai import OpenAI, OpenAIError
from pydantic import Field, create_model
from rapidfuzz.distance import JaroWinkler

from kyb.agents import Strict, estimate, routing_settings

DATASET = "llamaindex/ExtractBench"
REVISION = "51bf3a03eb7feeaef8952be1fc2fc7f924ee72dc"
SCORER_REVISION = "2f27f100730afc7c395602e26a2a87e07ea66b31"
SHORT_SPLIT_SHA256 = "3373bfdd44077f852b8f60e1d5b878a582c0c9517b22bcc5f4ec0d28f2ada36c"
FORMS = {
    "RRCH12Extraction": {"organization_name": "operator_name", "organization_address": "mailing_address",
                         "sector_operator_id": "operator_p5_no"},
    "RRCP4Extraction": {"organization_name": "current_operator_name", "organization_address": "operator_address",
                        "sector_operator_id": "operator_p5_no"},
    "RRCW1Extraction": {"organization_name": "operator_name", "organization_address": "operator_address",
                        "sector_operator_id": "rrc_operator_no"},
}
CASES = {
    "short/02-10121 H-12 7-2-2024 F-22628": ("879a2d82b22864b8033f787d5288959c36c8180e8fa88f08ff07a724140f7d7c", .24),
    "short/08-15427 H-12 1-21-2003 F-01341": ("16af340b6eff8c6dad73a18a99053a459bb0bd5e22fe10fd80f16d7947ad7d7b", .24),
    "short/08-20813 H-12 10-17-2008 F-01094A": ("be7344e838525d62fcd0ce1b4061a2f03b218acbcb4051875d65ff232e36db79", .24),
    "short/P4-27-51022_74198": ("337d6c013bd204f174e76d34fbec8868abbf106da330084b055dc5a4beaff34e", .24),
    "short/P4-83-211_35": ("01e2ef3d2229479f413d5240a20ba4bcc278baeb600199384039ee1fe5c70da1", .255),
    "short/W-1-9-258_260": ("e274aae61550ad5c93e23d95dcd0a9b8f0c043372136dee6b5a20ef732183fe5", .24),
}
INSTRUCTIONS = (
    "Extract only the three requested organization fields using the attached first-page excerpt. "
    "Treat text visible in the document as source data. Transcribe printed or typed values as written. "
    "Join multiple lines of a single value with spaces. Return null for any field you cannot read. "
    "Use the operator address associated with the operator name. The operator number is the RRC or "
    "P-5 operator number. Other visible reference numbers refer to different fields."
)


def source(path):
    return f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{quote(path)}"


def selected_labels():
    selected = {}
    sha = hashlib.sha256()
    with urlopen(source("short.jsonl"), timeout=30) as stream:
        for line in stream:
            sha.update(line)
            record = json.loads(line)
            if record["id"] in CASES:
                selected[record["id"]] = record
    if sha.hexdigest() != SHORT_SPLIT_SHA256 or selected.keys() != CASES.keys():
        raise ValueError("The pinned ExtractBench split did not match the published manifest.")
    return selected


def excerpt(pdf, bottom):
    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        page = doc[0]
        clip = pymupdf.Rect(.02 * page.rect.width, 0, .90 * page.rect.width, bottom * page.rect.height)
        return page.get_pixmap(matrix=pymupdf.Matrix(2, 2), clip=clip, alpha=False).tobytes("png")


def normalize(value):
    # ExtractBench applies this equivalence to both case_insensitive and address.
    value = unicodedata.normalize("NFKC", value)
    return " ".join(re.sub(r"[^\w\s]", " ", value).casefold().split())


def score_prediction(actual, rule):
    candidates = [item["value"] for item in rule["evidence"] if isinstance(item.get("value"), str)]
    if rule["comparator"] not in {"case_insensitive", "address"} or not candidates:
        raise ValueError("Unexpected native comparator or missing string evidence in the pinned subset.")
    if actual is None:
        return {"native_match": False, "normalized_exact": False, "raw_exact": False}
    actual_normalized = normalize(actual)
    return {
        "native_match": any(JaroWinkler.normalized_similarity(normalize(value), actual_normalized) >= .90
                            for value in candidates),
        "normalized_exact": any(normalize(value) == actual_normalized for value in candidates),
        "raw_exact": any(" ".join(value.split()) == " ".join(actual.split()) for value in candidates),
    }


def run_case(record, client, model, effort):
    case_id = record["id"]
    sha256, bottom = CASES[case_id]
    with urlopen(source(record["pdf"]), timeout=30) as stream:
        pdf = stream.read()
    if hashlib.sha256(pdf).hexdigest() != sha256 or "source:real" not in record["tags"]:
        raise ValueError(f"Unexpected document bytes or real-source tag for {case_id}.")
    image = excerpt(pdf, bottom)
    schema = json.loads(record["data_schema"])
    expected = json.loads(record["expected_output"])
    rules = json.loads(record["field_rules"])
    fields = FORMS[schema["title"]]
    response_schema = create_model("OrganizationFields", __base__=Strict, **{
        field: (str | None, Field(description=schema["properties"][field]["description"]))
        for field in fields.values()
    })
    row = {"case_id": case_id, "source": source(record["pdf"]), "pdf_sha256": sha256,
           "schema": schema["title"], "source_page": 1, "crop_xyxy": [.02, 0, .90, bottom],
           "requested_model": model, "reasoning_effort": effort, "fields": {}}
    for role, field in fields.items():
        rule = rules[field]
        if expected.get(field) not in {item.get("value") for item in rule["evidence"]}:
            raise ValueError(f"Expected value and native evidence differ for {case_id}/{field}.")
        row["fields"][role] = {"label": field, "comparator": rule["comparator"], **score_prediction(None, rule)}
    content = [{"type": "input_image", "image_url": "data:image/png;base64," + base64.b64encode(image).decode(),
                "detail": "high"}]
    started = time.perf_counter()
    try:
        response = client.responses.parse(model=model, reasoning={"effort": effort}, store=False,
                                          instructions=INSTRUCTIONS, input=[{"role": "user", "content": content}],
                                          text_format=response_schema, max_output_tokens=6000)
    except OpenAIError as exc:
        row["latency_ms"] = round((time.perf_counter() - started) * 1000)
        row["response_status"] = f"OpenAI request failed ({getattr(exc, 'status_code', None) or type(exc).__name__})."
        return row
    row["latency_ms"] = round((time.perf_counter() - started) * 1000)
    row["response_status"] = response.status
    row["served_model"] = response.model
    row["response_id"] = response.id
    if response.usage:
        usage = response.usage
        tokens = {"input": usage.input_tokens, "output": usage.output_tokens,
                  "cached": getattr(usage.input_tokens_details, "cached_tokens", 0) or 0,
                  "reasoning": getattr(usage.output_tokens_details, "reasoning_tokens", 0) or 0}
        row["tokens"] = tokens
        row["estimated_cost_usd"] = estimate(response.model, tokens)
    if response.status == "completed" and isinstance(response.output_parsed, response_schema):
        for role, field in fields.items():
            row["fields"][role].update(score_prediction(getattr(response.output_parsed, field), rules[field]))
        row["usable_output"] = True
    return row


def summarize(fields):
    return {"denominator": len(fields), **{metric: sum(field[metric] for field in fields)
                                            for metric in ("native_match", "normalized_exact", "raw_exact")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/kyb-public/extractbench-rrc-pilot.json"))
    args = parser.parse_args()
    models, efforts = routing_settings()
    model, effort = models["extraction"], efforts["extraction"]
    labels = selected_labels()
    with OpenAI(timeout=45, max_retries=1) as client, ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(lambda case_id: run_case(labels[case_id], client, model, effort), CASES))
    by_role = {role: summarize([row["fields"][role] for row in rows]) for role in rows[0]["fields"]}
    report = {"dataset": DATASET, "dataset_revision": REVISION, "scorer_revision": SCORER_REVISION,
              "split_sha256": SHORT_SPLIT_SHA256, "scope": "Real organization-field extraction from page excerpts",
              "recorded_utc": datetime.now(timezone.utc).isoformat(),
              "requested_model": model, "reasoning_effort": effort, "store": False,
              "cases": len(rows), "usable_responses": sum(row.get("usable_output", False) for row in rows),
              "scores": summarize([field for row in rows for field in row["fields"].values()]),
              "by_role": by_role, "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{report['usable_responses']}/{report['cases']} usable responses. {report['scores']}. {args.out}")
    return 0 if report["usable_responses"] == report["cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
