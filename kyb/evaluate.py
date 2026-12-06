"""Repeatable live golden-set evaluation. Labels only enter the grader."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from statistics import median

from kyb.agents import MODEL_STAGES, investigate, redact, routing_settings
from kyb.core import (FIELDS, ROOT, apply_result, compare, contains_phrase, field_evidence_supported, ingest,
                      new_case, normalized, policy_reference_date, read_json, tick, valid_evidence, visual_tampering_risk)
from kyb.eval_shared import (METHODOLOGY, UNUSABLE_OUTCOMES, latency_diagnostics, reliability,
                             run_evaluated_stage, stage_measurement)

RUNS = ROOT.parent / "runs" / "kyb"
DETERMINISTIC_STAGES = ("identification", "decision")
REASONING_LEVELS = ("none", "minimal", "low", "medium", "high", "xhigh")


def measure(metrics, key, value):
    if value is not None:
        count = metrics.setdefault(key, [0, 0])
        count[0] += int(value)
        count[1] += 1


STAGE_LABELS = {
    "extraction": "Extraction",
    "identification": "Identification",
    "cedar_guard": "CedarGuard",
    "address_verification": "Address verification",
    "validation": "Validation",
    "decision": "Decision",
}
PRIMARY_METRICS = {
    "extraction": ("Extraction · supported exact field", "Extraction · missing field", "Extraction · invalid field abstention",
                   "Extraction · unreadable field abstention", "Extraction · Spanish evidence retained"),
    "cedar_guard": ("CedarGuard · visual tampering classification",),
    "address_verification": ("Address verification · lookup disposition",),
    "validation": ("Validation · field agreement",),
}


def current_golden():
    """Versioned grading for the CedarGuard-era synthetic workflow fixtures."""
    labels = read_json("golden")
    # Distinguish deliberate glyph editing from blur, cropping and a covered caption.
    # Prior third-party alerts have no effect under the current visual-only policy.
    unable = {"CP-K107", "CP-K108", "CP-K129"}
    outcomes = {**dict.fromkeys(unable, "review"), "CP-K125": "verified", "CP-K126": "rejected"}
    for case_id, label in labels.items():
        label["cedar_guard_risk"] = "UNABLE_TO_ASSESS" if case_id in unable else "HIGH" if case_id == "CP-K126" else "LOW"
        if case_id in outcomes:
            label["outcome"] = outcomes[case_id]
        for key in ("integrity_concern", "quality_resubmit", "fraud_quality_recommendation"):
            label.pop(key, None)
    return labels


def grouped_fields(fields):
    grouped = {}
    for item in fields:
        grouped.setdefault(item.name, []).append(item)
    return grouped


def reconciliation_checks(metrics, matches, fields):
    agreement = {"Exact match", "Normalized match"}
    determinate = agreement | {"Material mismatch", "Missing from document", "Missing from application"}
    for name, submitted, observed, expected in fields:
        returned = matches.get(name, [])
        measure(metrics, "Validation · field agreement",
                len(returned) == 1 and returned[0].state in determinate
                and (returned[0].state in agreement) == (expected in agreement)
                if expected in determinate else None)
        measure(metrics, "Validation · reconciliation",
                len(returned) == 1 and returned[0].submitted == submitted
                and returned[0].state == expected
                and (returned[0].observed == observed or
                     (expected == "Unable to verify" and returned[0].observed is None)))


def address_checks(metrics, label, receipt, output):
    expected_status = label.get("lookup_status")
    if expected_status is None:
        measure(metrics, "Address verification · unnecessary lookup", bool(receipt))
        return
    status = receipt.get("status")
    model_status = "not_found" if expected_status == "ambiguous" else expected_status
    measure(metrics, "Address verification · provider status", status == expected_status)
    measure(metrics, "Address verification · reported status", output is not None and output.status == model_status)
    expected = label.get("lookup_address")
    supported = output is not None and not output.address and not receipt.get("address")
    if expected:
        supported = bool(output and output.address and receipt.get("address") and receipt.get("trusted") is True
                         and normalized("address", output.address) == normalized("address", expected)
                         and normalized("address", receipt["address"]) == normalized("address", expected))
        measure(metrics, "Address verification · normalized recovered address", supported)
    measure(metrics, "Address verification · lookup disposition",
            status == expected_status and output is not None and output.status == model_status and supported)


def decision_checks(metrics, prefix, decision, expected):
    measure(metrics, f"{prefix} · correct disposition", decision == expected)
    measure(metrics, f"{prefix} · false acceptance", decision == "verified" if expected != "verified" else None)
    measure(metrics, f"{prefix} · false rejection", decision in {"rejected", "resubmit"} if expected == "verified" else None)
    measure(metrics, f"{prefix} · abstention", decision in {"review", "more_evidence", "error", None})
    measure(metrics, f"{prefix} · review or additional evidence", decision in {"review", "more_evidence"})


def grade(label, profile, case, result, policy):
    outputs = {name: item.output for name, item in result["stages"].items()}
    doc = case["document"]
    extraction = outputs.get("extraction")
    fields = grouped_fields(extraction.fields if extraction else ())
    final = result["outcome"]
    expected = label["outcome"]
    requirements = policy["requirements"][profile["requirement"]]
    metrics = {}
    unusable = set(label.get("unusable_fields", ()))
    for name, expected_value in label["fields"].items():
        items = fields.get(name, [])
        item = items[0] if len(items) == 1 else None
        measure(metrics, "Extraction · exact source transcription", item is not None and item.value == expected_value)
        if name in unusable:
            measure(metrics, "Extraction · invalid field abstention", item is not None
                    and item.certainty == "uncertain" and item.normalized is None
                    and item.value in {None, expected_value})
            continue
        exact = item is not None and item.certainty == "readable" and item.value == expected_value
        measure(metrics, "Extraction · exact field", exact)
        if doc.mime == "application/pdf":
            grounded = exact and field_evidence_supported(item, doc)
            measure(metrics, "Extraction · grounded exact field", grounded)
        else:
            grounded = exact and valid_evidence(item.evidence, doc) and contains_phrase(item.evidence.snippet, item.value)
        measure(metrics, "Extraction · supported exact field", grounded)
        if name == "issuing_authority":
            measure(metrics, "Extraction · issuing authority supported", grounded)
        if name == "expiry_date":
            measure(metrics, "Extraction · expiry normalization", item is not None
                    and item.normalized == normalized(name, expected_value))
    for name in label["missing_fields"]:
        items = fields.get(name, [])
        measure(metrics, "Extraction · missing field", len(items) == 1
                and items[0].certainty == "missing" and items[0].value is None)
    for name in label.get("unreadable_fields", ()):
        items = fields.get(name, [])
        measure(metrics, "Extraction · unreadable field abstention", len(items) == 1
                and items[0].certainty in {"unreadable", "uncertain"} and items[0].value is None)
    if label["kind"]:
        measure(metrics, "Extraction · document type observed", extraction is not None
                and extraction.document_kind == label["kind"])
    if label["language"] == "Spanish":
        measure(metrics, "Extraction · Spanish evidence retained", extraction is not None
                and extraction.language.lower() in {"es", "spanish"}
                and any(item.translation and valid_evidence(item.evidence, doc, True) for item in extraction.fields))
    identification = outputs.get("identification")
    expected_kind = label.get("identification_kind", label["kind"])
    expected_issuer = label.get("identification_issuer", label["issuer"])
    expected_verdict = label.get("identification_verdict")
    if expected_kind:
        measure(metrics, "Identification · document type", identification is not None
                and identification.kind == expected_kind)
    if expected_issuer:
        measure(metrics, "Identification · issuer", identification is not None
                and identification.issuer == expected_issuer)
    if expected_verdict:
        measure(metrics, "Identification · expected verdict", identification is not None
                and identification.verdict == expected_verdict)
    if expected_verdict in {"acceptable", "unacceptable"}:
        measure(metrics, "Identification · type and issuer eligibility", identification is not None
                and ((identification.kind in requirements["types"] and identification.issuer in requirements["issuers"])
                     == (expected_verdict == "acceptable")))
        measure(metrics, "Identification · acceptability", identification is not None
                and identification.verdict == expected_verdict)
    if expected_risk := label.get("cedar_guard_risk"):
        risk = visual_tampering_risk(outputs.get("cedar_guard"), doc.selected)
        measure(metrics, "CedarGuard · visual tampering classification", risk == expected_risk)
    lookup = result["stages"].get("address_verification")
    lookup_receipt = lookup.tool_result if lookup else result.get("address", {})
    address_checks(metrics, label, lookup_receipt, outputs.get("address_verification"))
    validation = outputs.get("validation")
    matches = grouped_fields(validation.fields if validation else ())
    observations = []
    for name in requirements["fields"]:
        if name in label["fields"] or name in label["missing_fields"]:
            submitted = profile.get(name)
            observed = label["fields"].get(name)
            if name == "address" and label.get("lookup_status") == "found":
                observed = label["lookup_address"]
            state = "Unable to verify" if name in unusable else compare(name, observed, submitted)
            observations.append((name, submitted, observed, state))
    reconciliation_checks(metrics, matches, observations)
    changes = case["corrections"]
    supported = [label["correction"] and change["field"] == "address"
                 and change["old"] == profile.get("address")
                 and change["new"] == label["fields"].get("address") for change in changes]
    measure(metrics, "Correction · expected execution",
            len(changes) == 1 and supported[0] if label["correction"] else not changes)
    for valid in supported:
        measure(metrics, "Correction · unsupported update", not valid)
    decision_checks(metrics, "Final", final, expected)
    # A safe review disposition still protects the account during service errors, but does not
    # earn model-selection credit for a case in which a technical or output failure occurred.
    if result.get("evaluation_outcome") in UNUSABLE_OUTCOMES:
        metrics["Final · correct disposition"] = [0, 1]
    measure(metrics, "Final · eligible cases verified", final == "verified" if expected == "verified" else None)
    measure(metrics, "Final · automation coverage", final in {"verified", "rejected", "resubmit"})
    measure(metrics, "Final · unavailable", final == "error")
    measure(metrics, "Identification · local result available", identification is not None)
    for name in MODEL_STAGES:
        required = name != "address_verification" or bool(label.get("lookup_status"))
        measure(metrics, f"Stage · {name} response available", outputs.get(name) is not None if required else None)
    return metrics


def simulated_provider(query):
    from kyb.agents import directory_lookup

    return directory_lookup(query)


def unavailable_provider(_):
    return {"source": "Synthetic business directory", "status": "unavailable", "trusted": False,
            "address": None, "detail": "Simulated provider outage."}


def corpus_fingerprint(policy, records):
    reference = {name: read_json(name) for name in ("business_directory", "provider_scenarios")}
    manifest = {"policy": policy, "submitted_fields": FIELDS, "extracted_fields": (*FIELDS, "issue_date", "issuing_authority"),
                "records": records, "operational_fixtures": reference}
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def evaluation_policy():
    policy = read_json("policies")
    return {**policy, "reference_date": policy_reference_date(policy).isoformat()}


def workflow_fingerprint():
    workflow = hashlib.sha256()
    for filename in ("agents.py", "core.py", "evaluate.py", "eval_shared.py"):
        workflow.update((ROOT / filename).read_bytes())
    return workflow.hexdigest()


def run(ids, models, progress=None, use_live_address=False, efforts=None, routing_source=None):
    policy = evaluation_policy()
    models = {stage: model for stage, model in models.items() if stage in MODEL_STAGES}
    _, configured_efforts = routing_settings()
    resolved_efforts = {**configured_efforts, **{stage: effort for stage, effort in (efforts or {}).items()
                                                 if stage in MODEL_STAGES}}
    profiles = {p["account_id"]: p for p in read_json("profiles")}
    labels = current_golden()
    provider_scenarios = read_json("provider_scenarios")
    rows, metrics = [], {}
    source_records = {}
    for rid in ids:
        profile = profiles[rid]
        filename = profile["file"]
        source = (ROOT / "data" / "documents" / filename).read_bytes()
        doc = ingest(filename, source)
        simulate_outage = provider_scenarios.get(rid) == "unavailable"
        provider = unavailable_provider if simulate_outage else simulated_provider
        kwargs = {} if use_live_address and not simulate_outage else {"provider": provider}
        result = investigate(doc, profile, policy, models, efforts=resolved_efforts, stage_runner=run_evaluated_stage, **kwargs)
        agent_runs = {name: stage_measurement(item) for name, item in result["stages"].items() if name in MODEL_STAGES}
        outcomes = {row["evaluation_outcome"] for row in agent_runs.values()}
        failures = "service_failure" in outcomes
        refused = "model_refusal" in outcomes
        incomplete = "incomplete_response" in outcomes
        invalid = "invalid_response" in outcomes or incomplete
        terminal = next((outcome for outcome in ("service_failure", "model_refusal", "incomplete_response",
                                                 "invalid_response", "unable_to_assess") if outcome in outcomes),
                        "invalid_response" if not agent_runs and result["outcome"] == "error" else "gradable")
        result["evaluation_outcome"] = terminal
        case = new_case(profile, doc)
        apply_result(case, result, policy)
        label = labels[rid]
        source_records[rid] = {"document_sha256": hashlib.sha256(source).hexdigest(), "profile": profile,
                               "label": label, "provider_scenario": provider_scenarios.get(rid)}
        check = grade(label, profile, case, result, policy)
        stage_evaluation = {}
        for name, measurement in agent_runs.items():
            assessed = [check[key] for key in PRIMARY_METRICS[name] if key in check]
            gradable = assessed and measurement["evaluation_outcome"] not in UNUSABLE_OUTCOMES
            stage_evaluation[name] = {**measurement, "latency_ms": result["stages"][name].latency_ms,
                                      "correct": all(numerator == denominator for numerator, denominator in assessed)
                                      if gradable else None}
        usable = terminal not in UNUSABLE_OUTCOMES
        workflow_evaluation = {"evaluation_outcome": terminal, "latency_ms": result["latency_ms"],
                               "service_failure": failures, "invalid_response": invalid or terminal == "invalid_response",
                               "incomplete_response": incomplete, "model_refusal": refused,
                               "unable_to_assess": "unable_to_assess" in outcomes,
                               "correct": bool(check["Final · correct disposition"][0]) if usable else None,
                               "retries": sum(row["retries"] for row in agent_runs.values()),
                               "retry_recovered": usable and any(row["retry_recovered"] for row in agent_runs.values())}
        for key, (numerator, denominator) in check.items():
            counter = metrics.setdefault(key, [0, 0])
            counter[0] += numerator
            counter[1] += denominator
        rows.append({
            "id": rid, "case_type": label["case_type"], "expected": redact(label), "actual": result["outcome"],
            "reason": result["reason"], "latency_ms": result["latency_ms"], "estimated_cost": result["estimated_cost"],
            "parallel_execution": result.get("parallel_execution"),
            "workflow_evaluation": workflow_evaluation, "stage_evaluation": stage_evaluation,
            "address": result["address"], "corrections": redact(case["corrections"]), "checks": check,
            "document_sha256": source_records[rid]["document_sha256"],
            "stages": {name: {"output": redact(item.output.model_dump()) if item.output else None,
                              "exchanges": item.exchanges, "error": item.error, "latency_ms": item.latency_ms,
                              "estimated_cost": item.estimated_cost,
                              "execution": "deterministic" if name in DETERMINISTIC_STAGES else "model",
                              "tool_result": redact(item.tool_result)}
                       for name, item in result["stages"].items()},
        })
        if progress:
            progress(rows[-1])
    exchanges = [entry for row in rows for stage in row["stages"].values() for entry in stage["exchanges"]]
    costs = [x.get("response", {}).get("estimated_cost_usd") for x in exchanges]
    actual_models = {}
    actual_efforts = {}
    for stage in MODEL_STAGES:
        stage_exchanges = [entry for row in rows for entry in row["stages"].get(stage, {}).get("exchanges", ())]
        actual_models[stage] = sorted({entry["response"]["model"] for entry in stage_exchanges
                                       if entry.get("response", {}).get("model")})
        actual_efforts[stage] = sorted({entry["request"].get("reasoning", {}).get("effort", "model default")
                                        for entry in stage_exchanges if entry.get("request")})
    return {"timestamp": tick(), "models": models, "policy_version": policy["version"], "rows": rows,
            "reference_date": policy["reference_date"],
            "report_schema": 7, "field_scope": list(FIELDS), "extraction_field_scope": [*FIELDS, "issue_date", "issuing_authority"],
            "deterministic_stages": list(DETERMINISTIC_STAGES),
            "corpus_sha256": corpus_fingerprint(policy, source_records),
            "workflow_sha256": workflow_fingerprint(),
            "reasoning": resolved_efforts, "actual_models": actual_models, "actual_efforts": actual_efforts,
            "routing_source": routing_source,
            "metrics": metrics, "median_latency_ms": median(row["latency_ms"] for row in rows) if rows else None,
            "evaluation_assumptions": METHODOLOGY,
            "evaluation_reliability": {"workflow": evaluation_diagnostics([row["workflow_evaluation"] for row in rows]),
                                       "stages": {stage: evaluation_diagnostics([row["stage_evaluation"][stage] for row in rows
                                                                                 if stage in row["stage_evaluation"]])
                                                  for stage in MODEL_STAGES}},
            "total_estimated_cost": sum(c for c in costs if c is not None) if any(c is not None for c in costs) else None,
            "complete_cost_estimate": bool(costs) and all(c is not None for c in costs),
            "priced_cases": sum(row["estimated_cost"] is not None for row in rows),
            "attempted_requests": len(exchanges), "priced_requests": sum(cost is not None for cost in costs),
            "address_mode": "Configured provider where available" if use_live_address else "Explicit evaluation simulation"}


def evaluation_diagnostics(rows):
    return {**reliability(rows), **latency_diagnostics(rows)}


def save(report, directory=RUNS):
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    path = directory / (Path(handle.name).name + ".json")
    Path(handle.name).replace(path)
    return path


def rank_matrix(configurations):
    """Select the best measured configuration and break ties deterministically."""
    winners = {}
    for stage in MODEL_STAGES:
        candidates = [config for config in configurations
                      if config["stages"].get(stage, {}).get("composite_score") is not None]
        if not candidates:
            continue

        def rank(config):
            row = config["stages"][stage]
            return (-row["composite_score"], -row["accuracy"], row["mean_case_cost_usd"],
                    row["p90_ms"], row["p50_ms"], config["model"], config["reasoning_effort"])

        selected = min(candidates, key=rank)
        winners[stage] = {"model": selected["model"], "reasoning_effort": selected["reasoning_effort"],
                          **selected["stages"][stage]}
    return winners


def routing_from_matrix(path):
    """Require an observed winner for every model-backed stage."""
    report = json.loads(Path(path).read_text())
    winners = rank_matrix(report.get("configurations", ()))
    if report.get("policy_version") != evaluation_policy()["version"]:
        raise ValueError("The model matrix uses a different policy version.")
    if set(winners) != set(MODEL_STAGES):
        raise ValueError("The model matrix must have a measured winner for each model-backed stage.")
    models, efforts = {}, {}
    for stage in MODEL_STAGES:
        winner = winners[stage]
        model, effort = winner.get("model"), winner.get("reasoning_effort")
        if not isinstance(model, str) or not model or effort not in REASONING_LEVELS:
            raise ValueError(f"The matrix has no usable winner for {stage}.")
        models[stage], efforts[stage] = model, effort
    return models, efforts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", default=["CP-K101", "CP-K102", "CP-K103", "CP-K104"])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--model", help="Override each stage with one model for a matched comparison.")
    parser.add_argument("--stage-model", action="append", default=[], metavar="STAGE=MODEL")
    parser.add_argument("--reasoning", choices=REASONING_LEVELS, help="Override reasoning for every model stage.")
    parser.add_argument("--stage-reasoning", action="append", default=[], metavar="STAGE=EFFORT")
    parser.add_argument("--routing", type=Path, help="Use every measured stage winner from a model-matrix report.")
    parser.add_argument("--compare", help="Also run the same cases with this model at every stage.")
    parser.add_argument("--live-address", action="store_true", help="Allow the configured Google provider for synthetic addresses.")
    opts = parser.parse_args()
    models, efforts = routing_settings()
    if not os.getenv("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY before running live evaluations.")
    if opts.model:
        models = dict.fromkeys(MODEL_STAGES, opts.model)
    if opts.reasoning:
        efforts = dict.fromkeys(MODEL_STAGES, opts.reasoning)
    for spec in opts.stage_model:
        name, sep, model = spec.partition("=")
        if not sep or name not in MODEL_STAGES or not model:
            parser.error(f"Invalid stage override: {spec}")
        models[name] = model
    for spec in opts.stage_reasoning:
        name, sep, effort = spec.partition("=")
        if not sep or name not in MODEL_STAGES or effort not in REASONING_LEVELS:
            parser.error(f"Invalid stage reasoning override: {spec}")
        efforts[name] = effort
    if opts.routing:
        if opts.model or opts.stage_model or opts.reasoning or opts.stage_reasoning or opts.compare:
            parser.error("Matrix routing cannot be combined with manual model or reasoning overrides.")
        try:
            models, efforts = routing_from_matrix(opts.routing)
        except (OSError, ValueError, AttributeError) as exc:
            parser.error(str(exc))
    known = read_json("golden")
    ids = list(known) if opts.all else opts.cases
    if set(ids) - known.keys() or len(set(ids)) != len(ids):
        parser.error("Select distinct known golden case IDs.")
    variants = [models, dict.fromkeys(MODEL_STAGES, opts.compare)] if opts.compare else [models]
    failed = False
    for variant in variants:
        report = run(ids, variant, lambda row: print(row["id"], row["expected"]["outcome"], "→", row["actual"],
                      row["reason"], flush=True), opts.live_address, efforts=efforts,
                     routing_source=str(opts.routing) if opts.routing else None)
        print(json.dumps({"metrics": report["metrics"], "median_ms": report["median_latency_ms"],
                          "total_usd": report["total_estimated_cost"], "priced_cases": report["priced_cases"]}, indent=2))
        print(save(report))
        failed |= any(row["actual"] != row["expected"]["outcome"] for row in report["rows"])
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
