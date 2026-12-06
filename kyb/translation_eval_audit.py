"""Validate a versioned CedarLens translation panel and audit saved response coverage offline."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import unicodedata
from urllib.parse import urlsplit

from kyb.phase1_eval import DEFAULT_DATASET, RUNS, judge_request, load_dataset


DEFAULT_PANEL = DEFAULT_DATASET.with_name("translation_targets_v2.json")
DEFAULT_REPORT = RUNS / "2026-12-06-cedarlens-controlled-serial-v1.json"
REFERENCE_STATUSES = {"official_parallel", "official_terminology", "human_validated", "provisional_ai"}
LEGACY_FIELDS = {"document_heading", "address", "issuing_authority", "issue_date", "expiry_date"}


def normalized_quote(text):
    text = unicodedata.normalize("NFKC", text or "").translate(str.maketrans("’‘“”«»", "''\"\"\"\""))
    text = re.sub(r"(?<=[^\W\d_])-\s+(?=[^\W\d_])", "", text)
    return " ".join(text.casefold().split()).strip(" .:;")


def is_source_url(url):
    if not isinstance(url, str):
        return False
    parts = urlsplit(url)
    return parts.scheme in {"http", "https"} and bool(parts.netloc)


def validate_panel(panel, dataset):
    if not panel.get("dataset_version") or panel["dataset_version"] == dataset.manifest["dataset_version"]:
        raise ValueError("The translation panel requires its own version.")
    if panel["base_manifest_sha256"] != dataset.manifest_sha256:
        raise ValueError("The panel references a different frozen dataset manifest.")
    cases = {case["id"]: case for case in dataset.manifest["cases"]}
    targets = panel["targets"]
    if not targets:
        raise ValueError("The translation panel has no targets.")

    validated, seen = [], set()
    page_texts = {}
    required = ("id", "case_id", "language", "category", "source", "reference", "reference_status", "provenance")
    for target in targets:
        if any(not isinstance(target.get(field), str) or not target[field].strip() for field in required):
            raise ValueError(f"Incomplete translation target {target.get('id', '(no ID)')}.")
        target_id, case_id = target["id"], target["case_id"]
        if target_id in seen:
            raise ValueError(f"Duplicate translation target ID {target_id}.")
        seen.add(target_id)
        if case_id not in cases:
            raise ValueError(f"Unknown golden case {case_id} for target {target_id}.")
        case = cases[case_id]
        if target.get("split", case["split"]) != case["split"]:
            raise ValueError(f"{target_id} cannot change its frozen document split.")
        if target["language"] not in {"es", "fr"} or target["language"] != case["classification"]["language"]:
            raise ValueError(f"{target_id} has an unsupported or incorrect source language.")
        if target.get("source_url") != case["source_url"]:
            raise ValueError(f"{target_id} must cite the frozen document's source URL.")
        status = target["reference_status"]
        reference_url = target.get("reference_url")
        if status not in REFERENCE_STATUSES or ((status != "provisional_ai" or reference_url is not None)
                                                and not is_source_url(reference_url)):
            raise ValueError(f"{target_id} lacks usable reference provenance.")
        if status == "human_validated" and not target.get("validation_record"):
            raise ValueError(f"{target_id} requires a recorded independent bilingual human review.")
        if target.get("output_field") is not None and target["output_field"] not in LEGACY_FIELDS:
            raise ValueError(f"{target_id} names an unsupported captured translation field.")

        page = target["page"]
        document = dataset.documents[case_id]
        if type(page) is not int or page not in document.selected:
            raise ValueError(f"{target_id} is outside the document pages supplied to CedarLens.")
        page_key = case_id, page
        if page_key not in page_texts:
            page_texts[page_key] = normalized_quote(document.source_text(page))
        page_text = page_texts[page_key]
        source = normalized_quote(target["source"])
        if not source or (page_text and not re.search(rf"(?<!\w){re.escape(source)}(?!\w)", page_text)):
            raise ValueError(f"{target_id} has no matching source quote on its frozen page.")
        verified_by = "snapshot_text" if page_text else "snapshot_hash_only"
        validated.append({**target, "split": case["split"], "dataset_name": case["dataset_name"],
                          "snapshot_validation": verified_by})
    return validated


def coverage_dimensions(targets):
    keys = ("category", "language", "reference_status", "dataset_name", "source_url", "snapshot_validation")
    return {key: dict(sorted(Counter(target[key] for target in targets).items())) for key in keys}


def panel_coverage(targets):
    duplicate_quotes = defaultdict(list)
    splits = defaultdict(list)
    for target in targets:
        duplicate_quotes[normalized_quote(target["source"])].append(target["id"])
        splits[target["split"]].append(target)
    return {
        "splits": {split: {"documents": len({target["case_id"] for target in subset}),
                           "targets": len(subset), **coverage_dimensions(subset)}
                   for split, subset in sorted(splits.items())},
        "duplicate_source_quote_groups": [ids for ids in duplicate_quotes.values() if len(ids) > 1],
    }


def calibration_coverage(panel):
    controls = panel["judge_calibration"]
    if not controls:
        raise ValueError("The judge calibration panel is empty.")
    ids, expectations, variants = set(), defaultdict(set), Counter()
    for control in controls:
        fields = ("id", "language", "phenomenon", "source", "reference", "candidate", "expected")
        if any(not isinstance(control.get(field), str) or not control[field].strip() for field in fields):
            raise ValueError("Every calibration control requires a complete labelled translation.")
        key, language, phenomenon, source, reference, candidate, expected = (control[field] for field in fields)
        if key in ids or language not in {"es", "fr"} or expected not in {"PASS", "FAIL"}:
            raise ValueError(f"Invalid or repeated calibration control {key}.")
        ids.add(key)
        expectations[language, phenomenon, source, reference].add(expected)
        context = {"source": source, "reference": reference, "candidate": candidate}
        request = judge_request(**context)
        if json.loads(request["input"][0]["content"]) != context:
            raise ValueError("The judge input must contain only source, reference and candidate text.")
        exact = normalized_quote(reference) == normalized_quote(candidate)
        if expected == "FAIL" and exact:
            raise ValueError(f"Failed calibration control {key} must differ from the reference.")
        variant = "material_error" if expected == "FAIL" else "exact" if exact else "equivalent"
        variants[variant] += 1
    if any(expected != {"PASS", "FAIL"} for expected in expectations.values()):
        raise ValueError("Each calibration source must have a faithful translation and a material error control.")
    return {"controls": len(controls), "pairs": len(expectations), "variants": dict(sorted(variants.items())),
            "model": request["model"], "reasoning_effort": request["reasoning"]["effort"], "live_verdicts": 0}


def replay_status(target, output):
    field = target.get("output_field")
    if field is None:
        return "no_captured_slot"
    if not output:
        return "missing_response"
    if field == "document_heading":
        source = output.get("document_heading")
        translation = output.get("document_heading_translation")
        evidence = output.get("heading_evidence") or {}
    else:
        fields = [item for item in output.get("fields", []) if item["name"] == field]
        if len(fields) != 1:
            return "missing_captured_slot"
        source, translation, evidence = (fields[0].get(name) for name in ("value", "translation", "evidence"))
        evidence = evidence or {}
    if evidence.get("page") != target["page"] or normalized_quote(source) != normalized_quote(target["source"]):
        return "different_or_missing_source"
    if not isinstance(translation, str) or not translation.strip():
        return "missing_translation"
    return "reusable"


def replay_coverage(targets, report, base_manifest_sha256):
    if report.get("dataset", {}).get("manifest_sha256") != base_manifest_sha256:
        raise ValueError("The capture was measured against a different frozen document corpus.")
    configurations = report["configurations"]
    if not configurations or not any(configuration["rows"] for configuration in configurations):
        raise ValueError("The capture contains no recorded comparison rows.")
    holdout = (report.get("holdout") or {}).get("configuration")
    cohorts = {"development": configurations, "holdout": [holdout] if holdout else []}
    data = {}
    for split, cohort in cohorts.items():
        capture = [(f'{configuration["model"]}/{configuration["reasoning"]}',
                    {row["case_id"]: row.get("output") for row in configuration["rows"]})
                   for configuration in cohort]
        subset = [target for target in targets if target["split"] == split]
        results = []
        by_configuration = defaultdict(Counter)
        by_category = defaultdict(Counter)
        by_language = defaultdict(Counter)
        by_reference = defaultdict(Counter)
        for target in subset:
            statuses = Counter()
            for name, rows in capture:
                status = (replay_status(target, rows[target["case_id"]]) if target["case_id"] in rows
                          else "missing_case_capture")
                statuses[status] += 1
                by_configuration[name][status] += 1
                by_category[target["category"]][status] += 1
                by_language[target["language"]][status] += 1
                by_reference[target["reference_status"]][status] += 1
            results.append({"target": target["id"], "case": target["case_id"],
                            "output_field": target.get("output_field"), "statuses": dict(statuses)})
        reused = [row for row in results if row["statuses"].get("reusable", 0)]
        data[split] = {
            "configurations": len(capture),
            "targets": len(subset),
            "possible_target_configuration_pairs": len(subset) * len(capture),
            "reusable_target_configuration_pairs": sum(row["statuses"]["reusable"] for row in reused),
            "targets_reusable_for_every_configuration": sum(row["statuses"]["reusable"] == len(capture) for row in reused),
            "reusable_heading_pairs": sum(row["statuses"]["reusable"] for row in reused
                                          if row["output_field"] == "document_heading"),
            "by_configuration": {name: dict(counts) for name, counts in by_configuration.items()},
            "by_category": {category: dict(counts) for category, counts in by_category.items()},
            "by_language": {language: dict(counts) for language, counts in by_language.items()},
            "by_reference_status": {status: dict(counts) for status, counts in by_reference.items()},
            "targets_detail": results,
        }
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    options = parser.parse_args()
    try:
        panel = json.loads(options.panel.read_text())
        dataset = load_dataset(options.dataset)
        targets = validate_panel(panel, dataset)
        calibration = calibration_coverage(panel)
        report = json.loads(options.report.read_text())
        replay = replay_coverage(targets, report, dataset.manifest_sha256)
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    audit = {
        "translation_dataset_version": panel["dataset_version"],
        "base_manifest_sha256": dataset.manifest_sha256,
        "panel": panel_coverage(targets),
        "judge_calibration": calibration,
        "capture_reuse": replay,
        "method": "Reusable means the captured English translation slot is nonempty and its source quote and cited page "
                  "match the panel target. No semantic judgment or paid request was made. A snapshot_hash_only check "
                  "validates the frozen image and page; checking the quote requires visual review.",
    }
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
