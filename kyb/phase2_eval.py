"""Run CedarGuard against a frozen, independently labelled document image benchmark."""

import argparse
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from openai import OpenAI, OpenAIError

from kyb import agents
from kyb.core import ROOT, ingest, tick
from kyb.eval_shared import (METHODOLOGY, aggregate_usage, evaluate_stage, performance, rank_comparable,
                             rate, reliability, stage_measurement)
from kyb.phase1_eval import (EFFORTS, MODELS, MODEL_GUIDE, PRICE_VERIFIED_ON, EvaluationBudget, FrozenDataset,
                             request_error, reserve_extraction, save_report, usage_cost)


RUNS = ROOT.parent / "runs" / "kyb-phase2"
DEFAULT_DATASET = ROOT / "data" / "phase2" / "manifest.json"
DEFAULT_SMOKE = ROOT / "data" / "documents" / "CP-K102.pdf"
REPORT_VERSION = 1


def load_dataset(path):
    path = Path(path).resolve()
    content = path.read_bytes()
    manifest = json.loads(content)
    if not manifest.get("dataset_version") or not manifest.get("cases"):
        raise ValueError("The benchmark requires a version and labelled cases.")
    documents, hashes, groups = {}, set(), {}
    for case in manifest["cases"]:
        case_id, split, group = case["id"], case["split"], case["group"]
        if not isinstance(case_id, str) or not case_id or case_id in documents:
            raise ValueError("Each case requires a distinct ID.")
        if split not in {"development", "holdout"} or type(case["manipulated"]) is not bool:
            raise ValueError(f"Missing binary reference label or valid dataset split for {case_id}.")
        if not group or groups.setdefault(group, split) != split:
            raise ValueError("Keep each original group together in one split.")
        required = ("source_type", "dataset_name", "source_url", "revision", "retrieved_on", "answer_provenance", "evidence_mode")
        if any(not case.get(key) for key in required) or urlsplit(case["source_url"]).scheme not in {"https", "http"}:
            raise ValueError(f"Incomplete independent provenance for {case_id}.")
        local = (path.parent / case["path"]).resolve()
        if not local.is_relative_to(path.parent):
            raise ValueError(f"Document path escapes the frozen corpus for {case_id}.")
        content_bytes = local.read_bytes()
        digest = hashlib.sha256(content_bytes).hexdigest()
        if digest != case["sha256"] or digest in hashes:
            raise ValueError(f"Unmatched or duplicated document digest for {case_id}.")
        hashes.add(digest)
        documents[case_id] = ingest(local.name, content_bytes)
    if {item["manipulated"] for item in manifest["cases"] if item["split"] == "development"} != {True, False}:
        raise ValueError("The development split requires both independently labelled classes.")
    return FrozenDataset(manifest, hashlib.sha256(content).hexdigest(), documents)


def coverage(cases):
    return {split: {"manipulated": sum(case["manipulated"] for case in cases if case["split"] == split),
                    "unmanipulated": sum(not case["manipulated"] for case in cases if case["split"] == split)}
            for split in ("development", "holdout")}


def invoke_guard(document, client, model, effort, contract):
    first_cap = contract["request"]["max_output_tokens"]
    retry_cap = contract["retry_max_output_tokens"]
    return evaluate_stage(lambda reason: agents.run_cedar_guard(
        document, client, model, effort, max_output_tokens=retry_cap if reason == "output_cap" else first_cap,
        cap_retry=False))


def grade_result(case, result):
    expected = "HIGH" if case["manipulated"] else "LOW"
    actual = result.output.visual_tampering.risk_level if result.output is not None else None
    return {"case_id": case["id"], "source_type": case["source_type"], "expected_risk": expected,
            "actual_risk": actual, "correct": (actual == expected) if actual is not None else None,
            **stage_measurement(result), **aggregate_usage(result.exchanges, usage_cost),
            "latency_ms": result.latency_ms, "error": result.error, "exchanges": result.exchanges,
            "output": result.output.model_dump(mode="json") if result.output is not None else None}


def summarize_configuration(config, total_cases):
    rows = config["rows"]
    manipulated = [row for row in rows if row["expected_risk"] == "HIGH"]
    unmanipulated = [row for row in rows if row["expected_risk"] == "LOW"]
    correct_high = sum(row["actual_risk"] == "HIGH" for row in manipulated)
    correct_low = sum(row["actual_risk"] == "LOW" for row in unmanipulated)
    missed = [row for row in manipulated if row["actual_risk"] == "LOW"]
    false_flags = sum(row["actual_risk"] == "HIGH" for row in unmanipulated)
    high = rate(correct_high, len(manipulated))
    low = rate(correct_low, len(unmanipulated))
    config["accuracy"] = {"manipulated": {"correct": correct_high, "documents": len(manipulated)},
                          "unmanipulated": {"correct": correct_low, "documents": len(unmanipulated)},
                          "missed_manipulation": len(missed), "false_tampering_flags": false_flags}
    config["measurements"] = {**performance(rows, total_cases), **reliability(rows),
                              "manipulated_detection_rate": high, "unmanipulated_detection_rate": low,
                              "missed_manipulation_rate": rate(len(missed), len(manipulated)),
                              "false_tampering_flag_rate": rate(false_flags, len(unmanipulated)),
                              "failed_responses": sum(row["actual_risk"] is None for row in rows),
                              "usable_responses": sum(row["actual_risk"] is not None for row in rows)}
    config["critical_failures"] = [{key: row[key] for key in ("case_id", "expected_risk", "actual_risk")} for row in missed]
    config["scores"] = {"accuracy": (high + low) / 2 if high is not None and low is not None else None,
                        "latency": None, "cost": None, "overall": None}
    config["rank"] = None


def budget_record(budget, row, reservation):
    known = row.get("known_cost_usd")
    if row.get("estimated_cost_usd") is not None:
        budget.record(row["estimated_cost_usd"], reservation)
    else:
        budget.known_usd += known or 0
        budget.reserved_unknown_usd += max(0, reservation - (known or 0))


def smoke_candidates(pool, client, budget, report, smoke_document):
    access = {}
    for model in MODELS:
        try:
            result = client.models.retrieve(model)
            access[model] = {"available": True, "id": result.id, "request_id": getattr(result, "_request_id", None)}
        except OpenAIError as exc:
            access[model] = {"available": False, "error": request_error(exc)}
    report["model_access"] = access
    jobs = []
    contract = report["contract"]["cedar_guard"]
    reserved = 0
    for row in report["candidate_checks"]:
        model, effort = row["model"], row["reasoning"]
        reserve = reserve_extraction(model, smoke_document, contract)
        reason = None
        if effort not in MODELS[model][1]:
            reason = "The model documentation excludes this reasoning effort."
        elif not access[model]["available"]:
            reason = "The configured project did not have model access."
        elif not budget.fits(reserved + reserve):
            reason = "Remaining budget did not cover the reserved smoke attempt and retry."
        if reason:
            row.update(available=False, reason=reason)
        else:
            jobs.append((row, reserve))
            reserved += reserve

    def invoke(job):
        row, reserve = job
        result = invoke_guard(smoke_document, client, row["model"], row["reasoning"], contract)
        return row, reserve, result

    for row, reserve, result in pool.map(invoke, jobs):
        receipt = {**aggregate_usage(result.exchanges, usage_cost), **stage_measurement(result), "exchanges": result.exchanges,
                   "latency_ms": result.latency_ms, "error": result.error}
        budget_record(budget, receipt, reserve)
        row.update(available=result.output is not None, smoke=receipt,
                   reason=None if result.output is not None else result.error or "No valid vision response.")


def run_split(pool, client, budget, report, dataset, cases, configurations, checkpoint):
    contract = report["contract"]["cedar_guard"]
    workers = report["operating_conditions"]["workers"]
    window = max(1, workers // len(configurations))
    index = 0
    while index < len(cases):
        jobs, reserved, stop = [], 0, index
        for offset in range(index, min(index + window, len(cases))):
            case = cases[offset]
            document = dataset.documents[case["id"]]
            rotation = offset % len(configurations)
            scheduled = configurations[rotation:] + configurations[:rotation]
            reservations = [reserve_extraction(config["model"], document, contract) for config in scheduled]
            round_reserve = sum(reservations)
            if not budget.fits(reserved + round_reserve):
                break
            jobs.extend((config, case, document, charge) for config, charge in zip(scheduled, reservations))
            stop = offset + 1
            reserved += round_reserve
        if not jobs:
            return False

        def invoke(job):
            config, case, document, charge = job
            result = invoke_guard(document, client, config["model"], config["reasoning"], contract)
            return config, charge, grade_result(case, result)

        for config, charge, row in pool.map(invoke, jobs):
            budget_record(budget, row, charge)
            config["rows"].append(row)
        for config in configurations:
            summarize_configuration(config, len(cases))
        checkpoint()
        index = stop
    return True


def report_shell(dataset, workers, budget_usd):
    contract = agents.cedar_guard_contract()
    contract_json = json.dumps(contract, sort_keys=True, ensure_ascii=False).encode()
    source_hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                     for name in ("agents.py", "core.py", "eval_shared.py", "phase2_eval.py")}
    return {"report_version": REPORT_VERSION, "created_utc": tick(), "status": "starting", "detail": None,
            "dataset": {**dataset.manifest, "manifest_sha256": dataset.manifest_sha256,
                        "prevalence": coverage(dataset.manifest["cases"])},
            "contract": {"cedar_guard": contract, "sha256": hashlib.sha256(contract_json).hexdigest(), "source_sha256": source_hashes},
            "operating_conditions": {"workers": workers, "max_sdk_retries": 0, "service_tier": "Standard",
                                     "methodology": METHODOLOGY, "schedule": "Rotating candidates with a bounded cross-document window."},
            "pricing": {"verified_on": PRICE_VERIFIED_ON, "source": "https://developers.openai.com/api/docs/pricing",
                        "unit": "USD per million input, cached input and output tokens", "models": {model: spec[0] for model, spec in MODELS.items()}},
            "scoring": {"accuracy": .8, "latency": .1, "cost": .1, "p50": .75, "p90": .25,
                        "accuracy_method": "Equal weight for correct detection in each independently labelled class."},
            "candidate_checks": [{"model": model, "reasoning": effort, "available": None, "reason": None, "smoke": None,
                                  "documentation": f"{MODEL_GUIDE}/{model}"} for model in MODELS for effort in EFFORTS],
            "configurations": [], "holdout": {"status": "not_run"}, "recommendation": None,
            "budget": {"limit_usd": budget_usd, "method": "Reserve input and both output caps before every case window."}}


def run_evaluation(dataset, client, *, workers=24, budget_usd=10.0, checkpoint=None, smoke_only=False, preflight=None,
                   smoke_path=DEFAULT_SMOKE):
    report = report_shell(dataset, workers, budget_usd)
    budget = EvaluationBudget(budget_usd)
    cases = dataset.manifest["cases"]
    development = [case for case in cases if case["split"] == "development"]
    holdout = [case for case in cases if case["split"] == "holdout"]
    smoke_bytes = smoke_path.read_bytes()
    document = ingest(smoke_path.name, smoke_bytes)
    report["smoke_document"] = {"sha256": hashlib.sha256(smoke_bytes).hexdigest(), "graded": False}
    if any((case["sha256"] == report["smoke_document"]["sha256"]) for case in cases):
        raise ValueError("The smoke document must be outside the frozen benchmark.")

    def publish():
        report["updated_utc"] = tick()
        report["budget"].update(known_estimated_spend_usd=budget.known_usd,
                                reserved_for_unknown_usd=budget.reserved_unknown_usd)
        if checkpoint:
            checkpoint(report)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        if preflight is None:
            report["status"] = "smoke_running"
            publish()
            smoke_candidates(pool, client, budget, report, document)
        else:
            if (preflight.get("status") != "smoke_completed" or preflight.get("contract") != report["contract"]
                    or preflight.get("smoke_document") != report["smoke_document"]):
                raise ValueError("The preflight must match the current source, request and smoke document.")
            report.update(candidate_checks=preflight["candidate_checks"], model_access=preflight["model_access"])
            budget.known_usd = preflight["budget"]["known_estimated_spend_usd"]
            budget.reserved_unknown_usd = preflight["budget"]["reserved_for_unknown_usd"]
        candidates = [{"model": item["model"], "reasoning": item["reasoning"], "rows": []}
                      for item in report["candidate_checks"] if item["available"]]
        report["status"] = "smoke_completed"
        publish()
        if smoke_only:
            return report
        if not candidates:
            report.update(status="blocked", detail="No model and reasoning configuration completed vision preflight.")
            publish()
            return report
        report.update(status="development_running", configurations=candidates)
        publish()
        complete = run_split(pool, client, budget, report, dataset, development, candidates, publish)
        ranked = rank_comparable(candidates) if complete else []
        if not ranked:
            detail = "The budget could not cover another complete case round." if not complete else "No candidate had a comparable cost estimate."
            report.update(status="partial", detail=detail)
            publish()
            return report
        winner = ranked[0]
        missed = len(winner["critical_failures"])
        report["recommendation"] = {"model": winner["model"], "reasoning": winner["reasoning"],
                                    "overall_score": winner["scores"]["overall"], "critical_failures": missed,
                                    "state": "review_required" if missed else "recommended",
                                    "rationale": "Highest measured composite. Review missed manipulation and false flags before routing."}
        if holdout:
            confirmation = {"model": winner["model"], "reasoning": winner["reasoning"], "rows": []}
            report.update(status="holdout_running", holdout={"status": "running", "configuration": confirmation})
            publish()
            holdout_complete = run_split(pool, client, budget, report, dataset, holdout, [confirmation], publish)
            report["holdout"]["status"] = "completed" if holdout_complete else "partial"
        else:
            report["holdout"] = {"status": "unavailable", "detail": "The frozen benchmark has no holdout split."}
    report["status"] = "completed" if len(ranked) == len(candidates) and report["holdout"]["status"] == "completed" else "partial"
    if report["status"] == "partial":
        report["detail"] = "Some candidates lacked full price coverage or the independent holdout was incomplete."
    publish()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--out", type=Path,
                        default=RUNS / f"cedarguard-v{REPORT_VERSION}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.json")
    parser.add_argument("--budget-usd", type=float, default=10.0)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--smoke-document", type=Path, default=DEFAULT_SMOKE)
    parser.add_argument("--validate-dataset", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 44 or not 0 < args.budget_usd < float("inf"):
        parser.error("Use 1–44 workers and a positive finite dollar budget.")
    if args.out.exists() and not args.validate_dataset:
        parser.error("Choose a new --out path to preserve existing results.")
    try:
        dataset = (FrozenDataset({"dataset_version": "smoke-only", "cases": []}, "", {})
                   if args.preflight_only and not args.validate_dataset else load_dataset(args.dataset))
        preflight = json.loads(args.preflight_report.read_text()) if args.preflight_report else None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Frozen benchmark validation failed. {exc}")
    if args.validate_dataset:
        print(json.dumps(coverage(dataset.manifest["cases"]), indent=2))
        return 0
    agents.routing_settings()
    if not os.getenv("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY before running the live evaluation.")

    def checkpoint(report):
        save_report(args.out, report)
        configurations = report["configurations"]
        cases = min((len(row["rows"]) for row in configurations), default=0)
        print(f'{report["status"]} · {cases} cases per candidate · ${report["budget"]["known_estimated_spend_usd"]:.3f} estimated', flush=True)

    with OpenAI(timeout=75, max_retries=0) as client:
        report = run_evaluation(dataset, client, workers=args.workers, budget_usd=args.budget_usd,
                                checkpoint=checkpoint, smoke_only=args.preflight_only, preflight=preflight,
                                smoke_path=args.smoke_document)
    return int(report["status"] not in {"smoke_completed", "completed"})


if __name__ == "__main__":
    raise SystemExit(main())
