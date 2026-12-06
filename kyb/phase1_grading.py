"""Frozen Agent 1 grading and model-selection rules."""

import re
from collections import Counter
from statistics import mean

from kyb.eval_shared import performance, rank_comparable, receipt_outcome, reliability

METRICS = {
    "extraction": "Compare original values exactly after whitespace normalization. Absent values require explicit nulls.",
    "classification": "Match the four canonical document attributes. Issuing authorities use text normalization and explicit aliases.",
    "translation": "A fixed OpenAI evaluator compares each required field translation with its independent reference and source text.",
}
EXTRACTION_FIELDS = {"legal_name", "registration_number", "address", "issue_date", "expiry_date", "issuing_authority"}
CLASSIFICATION_FIELDS = {"document_type", "issuing_authority", "language", "jurisdiction"}


def whitespace(value):
    return " ".join(value.split()) if isinstance(value, str) else value


def authority(value):
    return whitespace(re.sub(r"[^\w\s]", " ", value.casefold())) if isinstance(value, str) else value


def result_check(key, expected, actual, passed, critical=None, **details):
    return {"key": key, "expected": expected, "actual": actual, "passed": passed, "critical": critical, **details}


def grade_response(case, output):
    fields = {} if output is None else {field.name: field for field in output.fields}
    duplicates = set() if output is None else {name for name, count in Counter(f.name for f in output.fields).items()
                                              if count > 1}
    checks = {metric: [] for metric in METRICS}
    for key, expected in case["extraction"].items():
        field = fields.get(key)
        actual = field.value if field is not None else None
        passed = field is not None and key not in duplicates and whitespace(expected) == whitespace(actual)
        critical = None
        if not passed and actual is not None:
            if expected is None:
                critical = "fabricated_value"
            elif key == "registration_number":
                critical = "incorrect_identifier"
        checks["extraction"].append(result_check(key, expected, actual, passed, critical))

    for key, expected in case["classification"].items():
        if key == "issuing_authority":
            field = fields.get(key)
            actual = field.value if field is not None else None
            acceptable = expected if isinstance(expected, list) else [expected]
            passed = field is not None and key not in duplicates and authority(actual) in list(map(authority, acceptable))
        else:
            attribute = "document_kind" if key == "document_type" else key
            actual = getattr(output, attribute, None)
            passed = output is not None and whitespace(actual) == whitespace(expected)
        checks["classification"].append(result_check(key, expected, actual, passed))

    for target in case["translations"]:
        key = target["field"]
        field = fields.get(key)
        if key == "document_heading":
            actual = getattr(output, "document_heading_translation", None)
        else:
            actual = field.translation if field is not None and key not in duplicates else None
        status = "pending" if isinstance(actual, str) and actual.strip() else "missing"
        checks["translation"].append(result_check(
            key, target["reference"], actual, False, status=status, source=target["source"],
            provenance=target["provenance"], explanation=None if status == "pending" else "No usable candidate translation."))
    return checks


def accuracy_counts(rows, metric, *, attribute=None):
    checks = [[check for check in row["checks"][metric] if attribute is None or check["key"] == attribute]
              for row in rows]
    total = sum(map(len, checks))
    correct = sum(check["passed"] for observations in checks for check in observations)
    return {"correct": correct, "checks": total, "documents": sum(bool(items) for items in checks),
            "score": 100 * correct / total if total else None}


def accuracy_summary(rows):
    return {
        metric: {
            **accuracy_counts(rows, metric),
            "by_source_type": {
                source: accuracy_counts([row for row in rows if row["source_type"] == source], metric)
                for source in ("genuine", "synthetic")
            },
            "attributes": {
                key: accuracy_counts(rows, metric, attribute=key)
                for key in sorted({check["key"] for row in rows for check in row["checks"][metric]})
            },
        }
        for metric in METRICS
    }


def composite_accuracy(accuracy):
    scores = [accuracy[metric]["score"] for metric in METRICS]
    return mean(scores) if all(score is not None for score in scores) else None


def lens_outcomes(rows):
    """Classify development and holdout rows from current and historical receipts."""
    outcomes = []
    for row in rows:
        checks = [check for items in row["checks"].values() for check in items]
        has_output = row["output"] is not None
        gradable = (has_output and bool(checks)
                    and all(check.get("status") not in {"pending", "judge_error"} for check in checks))
        failed = bool(row.get("service_failure") or (row.get("error") or "").startswith("OpenAI request failed"))
        exchanges = row.get("exchanges", [])
        outcome = row.get("evaluation_outcome") or receipt_outcome(
            exchanges, has_output=has_output, service_failure=failed,
        )
        retries = row.get("retries", max(0, len(exchanges) - 1))
        outcomes.append({
            **row, "evaluation_outcome": outcome, "correct": all(check["passed"] for check in checks) if gradable else None,
            "service_failure": outcome == "service_failure",
            "invalid_response": outcome in {"invalid_response", "incomplete_response"},
            "incomplete_response": outcome == "incomplete_response",
            "model_refusal": outcome == "model_refusal",
            "retries": retries,
            "retry_recovered": row.get("retry_recovered", bool(retries and has_output)),
        })
    return outcomes


def lens_reliability(rows):
    return reliability(lens_outcomes(rows))


def summarize_configuration(configuration, total_cases):
    rows = configuration["rows"]
    accuracy = accuracy_summary(rows)
    configuration["accuracy"] = accuracy
    outcomes = lens_outcomes(rows)
    configuration["measurements"] = {
        **performance(outcomes, total_cases), **reliability(outcomes),
        **{f"{metric}_accuracy": summary["score"] for metric, summary in accuracy.items()},
        "usable_responses": sum(row["output"] is not None for row in rows),
    }
    configuration["critical_failures"] = [
        {"case_id": row["case_id"], **check}
        for row in rows for checks in row["checks"].values() for check in checks if check["critical"]
    ]
    composite = composite_accuracy(accuracy)
    configuration["scores"] = {"accuracy": composite, "latency": None, "cost": None, "overall": None}
    configuration["rank"] = None


def rank_configurations(configurations, total_cases):
    """Normalize and rank configurations measured on the full common case set."""
    for config in configurations:
        summarize_configuration(config, total_cases)
        config["grading_incomplete"] = any(check["status"] in {"pending", "judge_error"}
                                           for row in config["rows"] for check in row["checks"]["translation"])
    return rank_comparable(configurations)
