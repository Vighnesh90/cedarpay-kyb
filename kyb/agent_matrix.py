"""Evaluate each Responses stage independently across model tiers and reasoning settings."""
import argparse
import hashlib
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from openai import OpenAI

from kyb.agents import (BASELINE_MODEL, BASELINE_REASONING, MODEL_STAGES, StageResult, address_lookup_input,
                        extraction_context, identify_document, redact, settings, validation_input)
from kyb.core import (FIELDS, ROOT, compare, expiry_check, field_evidence_supported, incomplete_pagination,
                      ingest, normalized, policy_reference_date, read_json, tick)
from kyb.evaluate import (DETERMINISTIC_STAGES, PRIMARY_METRICS, RUNS, STAGE_LABELS, corpus_fingerprint,
                          current_golden, evaluation_policy, grade, rank_matrix, reconciliation_checks, save, simulated_provider,
                          unavailable_provider, workflow_fingerprint)
from kyb.eval_shared import (METHODOLOGY, latency_diagnostics, lower_is_better, percentile, reliability,
                             run_evaluated_stage, stage_measurement)

DEFAULT_CASES = ("CP-K103", "CP-K107", "CP-K111", "CP-K112", "CP-K117", "CP-K121", "CP-K122",
                 "CP-K123", "CP-K124", "CP-K125", "CP-K126", "CP-K129")
OUTPUT_DIRECTORY = RUNS.parent / "kyb-agent-matrix"


def source_lookup_probe(policy, profile, doc, extraction, identification):
    """Isolate address tooling on corroborated evidence and the simulated directory."""
    config = policy["requirements"][profile["requirement"]]
    if (not config.get("allow_address_lookup") or identification is None or identification.verdict != "acceptable"
            or doc.mime != "application/pdf" or len(doc.selected) != doc.pages):
        return {}, None
    layer = "\n".join(doc.source_text(page) for page in doc.selected)
    if incomplete_pagination(layer, doc.pages) or re.search(
        r"^[^\S\n]*(?:address|business address|street address|domicilio comercial|domicilio social|"
        r"dirección registrada|registered address|registered business address|registered office address|"
        r"principal address|mailing address)(?=[^\S\n]*:|[^\S\n]*$)", layer, flags=re.I | re.M,
    ):
        return {}, None
    fields = {item.name: item for item in extraction.fields}
    missing = fields.get("address")
    if (len(fields) != len(extraction.fields) or missing is None or missing.certainty != "missing"
            or missing.value is not None or not profile.get("address")
            or expiry_check(fields.get("expiry_date"), doc, layer, policy_reference_date(policy))):
        return {}, None
    for name in ("legal_name", "registration_number", "expiry_date"):
        item = fields.get(name)
        if (item is None or not field_evidence_supported(item, doc)
                or compare(name, item.value, profile.get(name)) not in {"Exact match", "Normalized match"}):
            return {}, None
    pattern = config.get("identifier_patterns", {}).get("registration_number")
    if pattern and {normalized("registration_number", value) for value in re.findall(pattern, layer, re.I)} != {
        normalized("registration_number", profile["registration_number"])
    }:
        return {}, None
    return address_lookup_input(policy, profile, extraction, doc)


def validation_checks(context, result):
    """Evaluate reconciliation against the identical frozen inputs."""
    metrics = {}
    observed = {}
    for field in context["extracted"]:
        observed.setdefault(field["name"], []).append(field)
    matches = {}
    for field in result.output.fields if result.output else ():
        matches.setdefault(field.name, []).append(field)
    checks = []
    for name in context["required_fields"]:
        candidates = observed.get(name, [])
        submitted = context["submitted"].get(name)
        value = candidates[0]["value"] if len(candidates) == 1 else None
        if len(candidates) > 1 or candidates and candidates[0]["certainty"] in {"uncertain", "unreadable"}:
            checks.append((name, submitted, value, "Unable to verify"))
            continue
        if not value and name == "address" and context.get("external_address"):
            value = context["external_address"]["address"]
        checks.append((name, submitted, value, compare(name, value, submitted)))
    reconciliation_checks(metrics, matches, checks)
    return metrics


def receipt(result):
    return {"output": redact(result.output.model_dump()) if result.output else None,
            "error": result.error, "latency_ms": result.latency_ms, "estimated_cost": result.estimated_cost,
            "tool_result": redact(result.tool_result), "exchanges": result.exchanges, **stage_measurement(result)}


def configuration_summary(rows):
    summary = {}
    for stage in dict.fromkeys(row["stage"] for row in rows):
        stage_rows = [row for row in rows if row["stage"] == stage]
        eligible = [row for row in stage_rows if row["eligibility"] != "not_applicable"]
        ran = [row for row in eligible if not row["skipped"]]
        metrics = {}
        for row in eligible:
            for key, (numerator, denominator) in row["checks"].items():
                counts = metrics.setdefault(key, [0, 0])
                counts[0] += numerator
                counts[1] += denominator
        exchanges = [entry for row in ran for entry in row["exchanges"]]
        responses = [entry["response"] for entry in exchanges if entry.get("response")]
        costs = [response["estimated_cost_usd"] for response in responses
                 if response.get("estimated_cost_usd") is not None]
        tokens = [response["tokens"] for response in responses if response.get("tokens")]
        observed_costs = [row["estimated_cost"] for row in ran if row["estimated_cost"] is not None]
        latencies = [row["latency_ms"] for row in ran]
        measures = [metrics.get(key, (0, 0)) for key in PRIMARY_METRICS[stage]]
        correct, total = (sum(count[idx] for count in measures) for idx in (0, 1))
        outcomes = []
        for row in eligible:
            applicable = [row["checks"][key] for key in PRIMARY_METRICS[stage] if key in row["checks"]]
            valid = applicable and not (row["skipped"] or row.get("invalid_response")
                                        or row.get("service_failure") or row.get("model_refusal"))
            outcomes.append({**row, "correct": all(n == d for n, d in applicable) if valid else None})
        summary[stage] = {
            **reliability(outcomes), **latency_diagnostics(ran),
            "cases": len(stage_rows), "eligible": len(eligible), "attempted": len(ran),
            "blocked": len(eligible) - len(ran),
            "available": sum(row["output"] is not None for row in ran), "metrics": metrics,
            "accuracy": correct / total if total else None, "accuracy_count": [correct, total],
            "disposition_accuracy": metrics.get({"cedar_guard": "CedarGuard · visual tampering classification",
                                                  "address_verification": "Address verification · lookup disposition"}.get(stage)),
            "median_ms": percentile(latencies, .5), "p50_ms": percentile(latencies, .5),
            "p90_ms": percentile(latencies, .9),
            "input_tokens": sum(item["input"] for item in tokens),
            "cached_tokens": sum(item["cached"] for item in tokens) if tokens and all("cached" in item for item in tokens) else None,
            "output_tokens": sum(item["output"] for item in tokens),
            "reasoning_tokens": sum(item.get("reasoning", 0) for item in tokens),
            "actual_models": sorted({response["model"] for response in responses if response.get("model")}),
            "actual_efforts": sorted({entry["request"].get("reasoning", {}).get("effort", "model default")
                                      for entry in exchanges if entry.get("request")}),
            "requests_attempted": len(exchanges), "priced_requests": len(costs),
            "max_output_tokens": sorted({entry["request"]["max_output_tokens"] for entry in exchanges}),
            "known_spend_usd": sum(costs) if costs else None,
            "known_average_cost_usd": sum(costs) / len(ran) if costs else None,
            "mean_case_cost_usd": sum(observed_costs) / len(ran) if ran and len(observed_costs) == len(ran) else None,
            "priced_cases": len(observed_costs),
        }
    return summary


def score_configurations(configurations):
    """Normalize within each stage across fully measured configurations."""
    for stage in dict.fromkeys(stage for config in configurations for stage in config["stages"]):
        rows = [config["stages"][stage] for config in configurations if stage in config["stages"]]
        comparable = []
        for row in rows:
            row.update(latency_score=None, cost_score=None, composite_score=None)
            attempted = row.get("attempted", row["eligible"])
            coverage = row["eligible"] if "attempted" in row else row["available"]
            if (attempted and attempted == coverage == row["priced_cases"]
                    and row["accuracy"] is not None and row["p50_ms"] is not None
                    and row["p90_ms"] is not None and row["mean_case_cost_usd"] is not None):
                comparable.append(row)
        for row in comparable:
            row["latency_score"] = .75 * lower_is_better(row["p50_ms"], [r["p50_ms"] for r in comparable]) + .25 * lower_is_better(
                row["p90_ms"], [r["p90_ms"] for r in comparable])
            row["cost_score"] = lower_is_better(row["mean_case_cost_usd"], [r["mean_case_cost_usd"] for r in comparable])
            row["composite_score"] = 80 * row["accuracy"] + 10 * row["cost_score"] + 10 * row["latency_score"]


def run(ids, models, efforts, client, stages=None, workers=4, progress=None):
    stages = tuple(stages or MODEL_STAGES)
    if set(stages) - set(MODEL_STAGES):
        raise ValueError("The matrix compares model stages only. Document identification runs deterministically, as does CedarResolve.")
    policy = evaluation_policy()
    profiles = {row["account_id"]: row for row in read_json("profiles")}
    labels = current_golden()
    provider_scenarios = read_json("provider_scenarios")
    records = {}
    for rid in ids:
        profile = profiles[rid]
        source = (ROOT / "data" / "documents" / profile["file"]).read_bytes()
        doc = ingest(profile["file"], source)
        records[rid] = (profile, doc, extraction_context(doc), hashlib.sha256(source).hexdigest())

    def provider_for(rid):
        return unavailable_provider if provider_scenarios.get(rid) == "unavailable" else simulated_provider

    def freeze(rid):
        profile, doc, context, _ = records[rid]
        provider = provider_for(rid)
        extraction = run_evaluated_stage("extraction", client, BASELINE_MODEL, context, doc, effort=BASELINE_REASONING)
        extracted = extraction.output
        results = {"extraction": extraction, "identification": identify_document(policy, profile, doc, extracted)}
        contexts = {}
        if extracted:
            lookup_context, query = source_lookup_probe(policy, profile, doc, extracted, results["identification"].output)
            contexts["address_verification"] = (lookup_context, query)
            if "validation" in stages:
                if query:
                    results["address_verification"] = run_evaluated_stage(
                        "address_verification", client, BASELINE_MODEL, lookup_context,
                        authorized_address=query, provider=provider, effort=BASELINE_REASONING,
                    )
                contexts["validation"] = (validation_input(
                    policy, profile, extracted, doc, results.get("address_verification")), None)
        identified = results["identification"]
        graded = grade(labels[rid], profile, {"document": doc, "corrections": []},
                       {"stages": {"identification": identified}, "outcome": "error", "address": {}}, policy)
        checks = {key: score for key, score in graded.items() if key.startswith("Identification ·")}
        return rid, (contexts, {stage: receipt(item) for stage, item in results.items()}, checks)

    def evaluate(job):
        rid, stage, model, effort = job
        profile, doc, context, _ = records[rid]
        label = labels[rid]
        result = StageResult()
        eligibility = "eligible"
        if stage in {"extraction", "cedar_guard"}:
            result = run_evaluated_stage(stage, client, model, context, doc, effort=effort)
        else:
            contexts, _, _ = frozen[rid]
            stage_input = contexts.get(stage)
            if stage_input is None:
                eligibility = ("not_applicable" if stage == "address_verification" and not label.get("lookup_status")
                               else "blocked")
                if eligibility == "blocked":
                    result.error = "Upstream sample input could not be frozen."
            else:
                stage_context, query = stage_input
                if stage == "address_verification" and query is None:
                    eligibility = "blocked" if label.get("lookup_status") else "not_applicable"
                    if eligibility == "blocked":
                        result.error = "Baseline extraction did not authorize the expected lookup."
                elif stage == "address_verification":
                    result = run_evaluated_stage(stage, client, model, stage_context, authorized_address=query,
                                                 provider=provider_for(rid), effort=effort)
                else:
                    result = run_evaluated_stage(stage, client, model, stage_context, effort=effort)
        if stage == "validation" and eligibility == "eligible":
            checks = validation_checks(stage_context, result)
        else:
            graded = grade(label, profile, {"document": doc, "corrections": []},
                           {"stages": {stage: result}, "outcome": "error", "address": {}}, policy)
            checks = {key: score for key, score in graded.items() if key.startswith(STAGE_LABELS[stage] + " ·")}
        details = receipt(result)
        if eligibility != "eligible":
            details.update(evaluation_outcome=eligibility, invalid_response=False)
        return {"id": rid, "stage": stage, "eligibility": eligibility, "skipped": eligibility != "eligible",
                "checks": checks, **details}

    frozen = {}
    configurations = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        if set(stages) & {"validation", "address_verification"}:
            frozen = dict(pool.map(freeze, ids))
        for model, effort in product(models, efforts):
            jobs = ((rid, stage, model, effort) for rid, stage in product(ids, stages))
            rows = list(pool.map(evaluate, jobs))
            summary = configuration_summary(rows)
            configurations.append({"model": model, "reasoning_effort": effort, "stages": summary, "rows": rows})
            if progress:
                progress(model, effort, summary)
    score_configurations(configurations)
    manifest = {rid: {"document_sha256": digest, "profile": profile, "label": labels[rid],
                      "provider_scenario": provider_scenarios.get(rid)}
                for rid, (profile, _, _, digest) in records.items()}
    local_cases = {rid: {"checks": checks, **results["identification"]}
                   for rid, (_, results, checks) in frozen.items()}
    local_metrics = {}
    for case in local_cases.values():
        for key, (numerator, denominator) in case["checks"].items():
            counter = local_metrics.setdefault(key, [0, 0])
            counter[0] += numerator
            counter[1] += denominator
    return {"timestamp": tick(), "report_schema": 6, "policy_version": policy["version"], "case_ids": list(ids),
            "reference_date": policy["reference_date"],
            "field_scope": list(FIELDS), "extraction_field_scope": [*FIELDS, "issue_date", "issuing_authority"],
            "corpus_sha256": corpus_fingerprint(policy, manifest),
            "workflow_sha256": workflow_fingerprint(),
            "deterministic_stages": list(DETERMINISTIC_STAGES),
            "deterministic_identification": {"metrics": local_metrics, "cases": local_cases},
            "document_sha256": {rid: entry[3] for rid, entry in records.items()},
            "address_mode": "Explicit evaluation simulation",
            "address_probe_scope": "Independently corroborated document and registry inputs.",
            "evaluation_assumptions": METHODOLOGY,
            "operating_conditions": {"workers": workers, "max_sdk_retries": 0,
                                     "schedule": "Fixed worker pool shared by all isolated model configurations."},
            "scoring": {"accuracy": 80, "cost": 10, "latency": 10,
                        "latency_p50": 75, "latency_p90": 25, "normalization": "inverted min-max; ties score 1",
                        "accuracy_checks": PRIMARY_METRICS, "latency_population": "isolated agent calls"},
            "baseline": {"model": BASELINE_MODEL, "reasoning_effort": BASELINE_REASONING,
                         "cases": {rid: {"inputs": redact({stage: values[0] for stage, values in contexts.items()}),
                                         "stage_receipts": results}
                                   for rid, (contexts, results, _) in frozen.items()}},
            "configurations": configurations, "winners": rank_matrix(configurations)}


def print_configuration(model, effort, summary):
    print(f"{model} / {effort}", flush=True)
    for stage, row in summary.items():
        scores = "; ".join(f"{name.split(' · ', 1)[1]} {n}/{d}" for name, (n, d) in row["metrics"].items())
        print(f"  {stage}: {row['available']}/{row['cases']} structured outputs; "
              f"P50/P90 {row['p50_ms']}/{row['p90_ms']} ms; {scores}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True, help="OpenAI model identifiers to compare.")
    parser.add_argument("--efforts", nargs="+", default=["low", "medium", "high"],
                        choices=["none", "minimal", "low", "medium", "high", "xhigh"])
    parser.add_argument("--cases", nargs="+", default=DEFAULT_CASES)
    parser.add_argument("--all", action="store_true", help="Run the entire golden set instead of the targeted matrix cases.")
    parser.add_argument("--stages", nargs="+", choices=MODEL_STAGES, default=MODEL_STAGES)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    settings()
    if not os.getenv("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY before running live evaluations.")
    if not 1 <= args.workers <= 12:
        parser.error("Choose a worker count from 1 to 12.")
    known = read_json("golden")
    cases = list(known) if args.all else args.cases
    if set(cases) - known.keys() or len(set(cases)) != len(cases):
        parser.error("Choose distinct existing synthetic case IDs.")
    with OpenAI(timeout=45, max_retries=0) as client:
        report = run(cases, args.models, args.efforts, client, args.stages, args.workers, print_configuration)
    print(save(report, OUTPUT_DIRECTORY), flush=True)
    return int(any(row["eligibility"] != "not_applicable" and row["output"] is None
                   for config in report["configurations"] for row in config["rows"]))


if __name__ == "__main__":
    raise SystemExit(main())
