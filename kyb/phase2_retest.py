"""Recover cost coverage for unranked CedarGuard configurations on the frozen panel."""

import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

from openai import OpenAI

from kyb import agents
from kyb.core import tick
from kyb.phase1_eval import EvaluationBudget, save_report
from kyb.phase2_eval import (DEFAULT_DATASET, load_dataset, rank_comparable, report_shell, run_split,
                             summarize_configuration)


MAXIMUM_CUMULATIVE_BUDGET_USD = 10.0


def configuration_key(configuration):
    return configuration["model"], configuration["reasoning"]


def benchmark_contract(report):
    contract = deepcopy(report["contract"]["cedar_guard"])
    encoded = json.dumps(contract, sort_keys=True, ensure_ascii=False).encode()
    if hashlib.sha256(encoded).hexdigest() != report["contract"]["sha256"]:
        raise ValueError("The CedarGuard contract does not match its recorded digest.")
    # The representative request shows the default route. Benchmark requests
    # always substitute the candidate's model and reasoning effort explicitly.
    contract["request"].pop("model")
    contract["request"].pop("reasoning")
    return contract


def retest_candidates(source, current, development):
    if source["status"] not in {"completed", "partial"}:
        raise ValueError("The source report must have finished its live sweep.")
    if source["dataset"]["manifest_sha256"] != current["dataset"]["manifest_sha256"]:
        raise ValueError("The source report and retest must use the same frozen dataset.")
    if benchmark_contract(source) != benchmark_contract(current):
        raise ValueError("The source report and retest must use the same CedarGuard request and response contract.")
    for name in ("eval_shared.py", "phase2_eval.py"):
        if source["contract"]["source_sha256"][name] != current["contract"]["source_sha256"][name]:
            raise ValueError(f"The source report and retest must use the same {name} benchmark implementation.")
    for field in ("operating_conditions", "pricing", "scoring"):
        if json.dumps(source[field], sort_keys=True) != json.dumps(current[field], sort_keys=True):
            raise ValueError(f"The source report and retest must share the same {field.replace('_', ' ')}.")

    expected_ids = [case["id"] for case in development]
    targets = []
    seen = set()
    for configuration in source["configurations"]:
        key = configuration_key(configuration)
        if key in seen or [row["case_id"] for row in configuration["rows"]] != expected_ids:
            raise ValueError("Each source configuration must have one result per case on the frozen development panel.")
        seen.add(key)
        if configuration["rank"] is None and configuration["measurements"]["priced_documents"] < len(expected_ids):
            model, reasoning = key
            targets.append({"model": model, "reasoning": reasoning, "rows": []})
        elif configuration["rank"] is None:
            raise ValueError("An unranked source configuration has full usage coverage and requires separate investigation.")
    if not targets:
        raise ValueError("The source report has no unranked configurations with missing usage receipts.")
    return targets


def continue_budget(source):
    previous = source["budget"]
    limit = min(previous["limit_usd"], MAXIMUM_CUMULATIVE_BUDGET_USD)
    known = previous["known_estimated_spend_usd"]
    reserved = previous["reserved_for_unknown_usd"]
    if not 0 < limit <= MAXIMUM_CUMULATIVE_BUDGET_USD or not 0 <= known + reserved <= limit or min(known, reserved) < 0:
        raise ValueError("The source must have valid cumulative spend and unresolved reservations within the retest budget.")
    return EvaluationBudget(limit, known, reserved)


def run_retest(source, dataset, client, *, provenance, run_new_holdout=False, checkpoint=None):
    development = [case for case in dataset.manifest["cases"] if case["split"] == "development"]
    holdout = [case for case in dataset.manifest["cases"] if case["split"] == "holdout"]
    budget = continue_budget(source)
    prior_known, prior_reserved = budget.known_usd, budget.reserved_unknown_usd
    workers = source["operating_conditions"]["workers"]
    if type(workers) is not int or not 1 <= workers <= 44:
        raise ValueError("The live evaluation requires a worker count from 1 through 44.")
    attempts = report_shell(dataset, workers, budget.limit_usd)
    targets = retest_candidates(source, attempts, development)
    retest = {
        **provenance,
        "original_contract_source_sha256": source["contract"]["source_sha256"],
        "retest_contract_source_sha256": attempts["contract"]["source_sha256"],
        "original_recommendation": source.get("recommendation"),
        "original_documents_per_window": max(1, workers // len(source["configurations"])),
        "retest_documents_per_window": max(1, workers // len(targets)),
        "latency_context": "The retest used the same worker ceiling with fewer configurations in each window. "
                           "The request cohort and timing may differ from the original comparison.",
        "configurations": [{"model": item["model"], "reasoning": item["reasoning"], "merged": False} for item in targets],
        "reused_original_holdout": False,
    }
    attempts.update(status="retest_development_running", configurations=targets, retest=retest)

    def publish():
        attempts["updated_utc"] = tick()
        attempts["budget"].update(known_estimated_spend_usd=budget.known_usd,
                                  reserved_for_unknown_usd=budget.reserved_unknown_usd,
                                  retest_known_estimated_spend_usd=budget.known_usd - prior_known,
                                  retest_reserved_for_unknown_usd=budget.reserved_unknown_usd - prior_reserved)
        if checkpoint:
            checkpoint(attempts)

    merged = deepcopy(source)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        publish()
        run_split(pool, client, budget, attempts, dataset, development, targets, publish)
        recovered = {}
        for candidate, record in zip(targets, retest["configurations"]):
            measurements = candidate.get("measurements", {})
            record.update(attempted_documents=len(candidate["rows"]), priced_documents=measurements.get("priced_documents", 0))
            if (len(candidate["rows"]) == len(development) == record["priced_documents"]
                    and measurements.get("average_cost_usd") is not None):
                recovered[configuration_key(candidate)] = deepcopy(candidate)
                record["merged"] = True

        configs = [recovered.get(configuration_key(item), item) for item in merged["configurations"]]
        merged["configurations"] = configs
        for config in configs:
            summarize_configuration(config, len(development))
        ranked = rank_comparable(configs)
        winner = ranked[0] if ranked else None
        complete = len(ranked) == len(configs)
        recommendation = None
        if winner:
            missed = len(winner["critical_failures"])
            recommendation = {
                "model": winner["model"], "reasoning": winner["reasoning"], "overall_score": winner["scores"]["overall"],
                "critical_failures": missed, "state": "review_required" if missed else "recommended",
                "rationale": "Highest measured composite after the cost-coverage retest. "
                             "Review missed manipulation and false flags before routing.",
            }

        previous_holdout = source.get("holdout", {})
        previous_confirmation = previous_holdout.get("configuration")
        previous_recommendation = source.get("recommendation")
        if (winner and previous_holdout.get("status") == "completed" and previous_confirmation
                and previous_recommendation
                and configuration_key(previous_confirmation) == configuration_key(previous_recommendation) == configuration_key(winner)
                and [row["case_id"] for row in previous_confirmation["rows"]] == [case["id"] for case in holdout]):
            retest["reused_original_holdout"] = True
            attempts["holdout"] = {"status": "reused", "model": winner["model"], "reasoning": winner["reasoning"]}
        elif not holdout:
            merged["holdout"] = {"status": "unavailable", "detail": "The frozen benchmark has no holdout split."}
        elif complete and run_new_holdout:
            confirmation = {"model": winner["model"], "reasoning": winner["reasoning"], "rows": []}
            attempts.update(status="retest_holdout_running", holdout={"status": "running", "configuration": confirmation})
            publish()
            holdout_complete = run_split(pool, client, budget, attempts, dataset, holdout, [confirmation], publish)
            attempts["holdout"]["status"] = "completed" if holdout_complete else "partial"
            merged["holdout"] = attempts["holdout"]
        else:
            detail = "The reranked winner requires a fresh run on the reserved panel." if complete else "Pending complete development measurements."
            merged["holdout"] = {"status": "pending", "detail": detail}

    status = "completed" if complete and merged["holdout"]["status"] == "completed" else "partial"
    detail = None
    if not complete:
        detail = "Some configurations still lack complete usage receipts after remeasurement."
    elif status == "partial":
        detail = "The reserved holdout has no completed result for the reranked winner."
    attempts.update(status=status, detail=detail)
    publish()
    merged.update(created_utc=attempts["created_utc"], updated_utc=attempts["updated_utc"], status=status, detail=detail,
                  recommendation=recommendation, budget=attempts["budget"], retest=retest)
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--run-new-holdout", action="store_true", help="Run the reserved holdout if a new winner is selected.")
    args = parser.parse_args()
    checkpoint_path = args.out.parent / "retest-attempts" / args.out.name
    if args.source.resolve() == args.out.resolve() or args.out.exists() or checkpoint_path.exists():
        parser.error("Choose a fresh output path to preserve the original report and previous checkpoints.")
    try:
        data = args.source.read_bytes()
        source = json.loads(data)
        dataset = load_dataset(args.dataset)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Source report or frozen dataset validation failed. {exc}")
    agents.routing_settings()
    if not os.getenv("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY before running the live retest.")
    provenance = {"original_report": str(args.source), "original_report_sha256": hashlib.sha256(data).hexdigest(),
                  "attempts_report": str(checkpoint_path)}

    def checkpoint(report):
        save_report(checkpoint_path, report)
        cases = min((len(item["rows"]) for item in report["configurations"]), default=0)
        print(f'{report["status"]} · {cases} development cases per retested configuration · '
              f'${report["budget"]["known_estimated_spend_usd"]:.3f} cumulative estimated', flush=True)

    with OpenAI(timeout=75, max_retries=0) as client:
        report = run_retest(source, dataset, client, provenance=provenance, run_new_holdout=args.run_new_holdout,
                            checkpoint=checkpoint)
    save_report(args.out, report)
    return int(report["status"] != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
