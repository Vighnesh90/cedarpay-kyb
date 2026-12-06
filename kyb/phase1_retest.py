"""Build a provisional recovery report on the historical Phase 1 protocol."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import OpenAI

from kyb.agents import routing_settings
from kyb.core import tick
from kyb.phase1_eval import (DEFAULT_DATASET, RUNS, EvaluationBudget, evaluate_document,
                             grade_costs, judge_translation, load_dataset, report_shell,
                             reserve_extraction, reserve_judge, save_report,
                             summarize_evaluation_only)
from kyb.phase1_grading import rank_configurations, summarize_configuration


def grade_retest_translations(pool, client, budget, configs, workers, checkpoint):
    checks = [check for config in configs for row in config["rows"]
              for check in row["checks"]["translation"] if check["status"] == "pending"]
    for offset in range(0, len(checks), workers):
        batch = checks[offset:offset + workers]
        reserved = [reserve_judge(check["source"], check["expected"], check["actual"]) for check in batch]
        if not budget.fits(sum(reserved)):
            raise RuntimeError("Remaining budget cannot cover the next translation judging batch.")
        receipts = pool.map(lambda check: judge_translation(client, check["source"], check["expected"], check["actual"]), batch)
        for check, reserve, receipt in zip(batch, reserved, receipts):
            handle_budget(budget, receipt, reserve)
            verdict = receipt["verdict"]
            check.update(passed=verdict == "PASS", status="judged" if verdict else "judge_error", judge=receipt,
                         explanation=receipt.get("explanation") or "The fixed evaluator returned no usable verdict.")
        checkpoint()


def checked_contract(source, dataset):
    contract = report_shell(dataset, 4, source["budget"]["limit_usd"])["contract"]
    if contract != source["contract"] or dataset.manifest_sha256 != source["dataset"]["manifest_sha256"]:
        raise ValueError("The request contract, evaluator, and frozen data must match the original run.")
    return contract


def retest_configurations(source, dataset, client, checkpoint):
    cases = [case for case in dataset.manifest["cases"] if case["split"] == "development"]
    ids = tuple(case["id"] for case in cases)
    contract = checked_contract(source, dataset)
    if any(tuple(row["case_id"] for row in config["rows"]) != ids for config in source["configurations"]):
        raise ValueError("The original candidates must share the same ordered comparison documents.")
    repeats = [{"model": config["model"], "reasoning": config["reasoning"], "rows": []}
               for config in source["configurations"] if config["rank"] is None]
    if not repeats:
        raise ValueError("Every configuration in the original run already has a rank.")
    budget = EvaluationBudget(source["budget"]["limit_usd"], source["budget"]["known_estimated_spend_usd"],
                              source["budget"]["reserved_for_unknown_usd"])
    workers = len(repeats)
    append = {"started_utc": tick(), "workers": workers, "configurations": repeats, "status": "extracting"}

    def record():
        append.update(updated_utc=tick(), known_estimated_spend_usd=budget.known_usd,
                      reserved_for_unknown_usd=budget.reserved_unknown_usd)
        checkpoint(append)

    record()
    extraction = contract["extraction"]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, case in enumerate(cases):
            document = dataset.documents[case["id"]]
            offset = index % workers
            scheduled = repeats[offset:] + repeats[:offset]
            reserved = [reserve_extraction(config["model"], document, extraction) for config in scheduled]
            if not budget.fits(sum(reserved)):
                raise RuntimeError("Remaining budget cannot cover the next complete retest round.")
            rows = pool.map(lambda config: evaluate_document(case, document, client, config["model"],
                                                             config["reasoning"], extraction), scheduled)
            for config, reserve, row in zip(scheduled, reserved, rows):
                handle_budget(budget, row, reserve)
                config["rows"].append(row)
            record()

        append["status"] = "judging"
        grade_retest_translations(pool, client, budget, repeats, workers, record)

    append["status"] = "finished"
    record()
    return repeats, append


def handle_budget(budget, attempt, reserved):
    budget.record(attempt["estimated_cost_usd"], reserved, attempt.get("known_cost_usd"))


def merge_report(original, repeats, ledger):
    replacements = {(config["model"], config["reasoning"]): config for config in repeats}
    configs = [replacements.get((config["model"], config["reasoning"]), config) for config in original["configurations"]]
    ranked = rank_configurations(configs, len(configs[0]["rows"]))
    winner = ranked[0]
    critical = len(winner["critical_failures"])
    recommendation = {"model": winner["model"], "reasoning": winner["reasoning"],
                      "overall_score": winner["scores"]["overall"], "critical_failures": critical,
                      "state": "review_required" if critical else "provisional",
                      "rationale": "Highest overall historical score in the pooled original and retest measurements."}
    holdout = original["holdout"]
    matches_holdout = all(holdout.get("configuration", {}).get(key) == winner[key] for key in ("model", "reasoning"))
    if not matches_holdout:
        holdout = {"status": "unavailable", "detail": "The original holdout tested a different configuration."}
    complete = len(ranked) == len(configs) and holdout["status"] == "completed"
    result = {**original, "configurations": configs, "created_utc": ledger["started_utc"], "updated_utc": ledger["updated_utc"],
              "recommendation": recommendation, "holdout": holdout, "status": "completed" if complete else "partial",
              "ranking_status": "provisional",
              "ranking_detail": "The pooled report combines separate runs with different worker caps and retry conditions.",
              "detail": None if complete else "Some measurements are still incomplete after the retest."}
    result["budget"] = {**original["budget"], "known_estimated_spend_usd": ledger["known_estimated_spend_usd"],
                        "reserved_for_unknown_usd": ledger["reserved_for_unknown_usd"]}
    result["retest"] = {"configurations": [{"model": model, "reasoning": effort} for model, effort in replacements],
                        "workers": ledger["workers"], "original_workers": original["operating_conditions"]["workers"],
                        "reused_original_holdout": matches_holdout, "transport_retry_limit": 1,
                        "estimated_incremental_spend_usd": ledger["known_estimated_spend_usd"] - original["budget"]["known_estimated_spend_usd"]}
    result["evaluation_only"] = summarize_evaluation_only(result)
    result["retest"]["translation_judging"] = grade_costs([
        check["judge"] for config in repeats for row in config["rows"] for check in row["checks"]["translation"] if "judge" in check])
    return result


def complete_holdout(report, dataset, client, checkpoint):
    contract = checked_contract(report, dataset)["extraction"]
    if not report.get("retest") or report["holdout"]["status"] != "unavailable":
        raise ValueError("Select a pooled retest report with a pending holdout for its new winner.")
    cases = [case for case in dataset.manifest["cases"] if case["split"] == "holdout"]
    compared = {row["case_id"] for config in report["configurations"] for row in config["rows"]}
    if not cases or any(case["id"] in compared for case in cases):
        raise ValueError("The frozen holdout must be separate from the comparison.")
    budget = EvaluationBudget(report["budget"]["limit_usd"], report["budget"]["known_estimated_spend_usd"],
                              report["budget"]["reserved_for_unknown_usd"])
    prior_spend = budget.known_usd
    winner = report["recommendation"]
    config = {"model": winner["model"], "reasoning": winner["reasoning"], "rows": []}
    ledger = {"status": "holdout", "configurations": [config]}

    def record():
        ledger.update(updated_utc=tick(), known_estimated_spend_usd=budget.known_usd,
                      reserved_for_unknown_usd=budget.reserved_unknown_usd)
        checkpoint(ledger)

    for case in cases:
        document = dataset.documents[case["id"]]
        reserved = reserve_extraction(config["model"], document, contract)
        if not budget.fits(reserved):
            raise RuntimeError("Remaining budget cannot cover the next holdout case.")
        row = evaluate_document(case, document, client, config["model"], config["reasoning"], contract)
        handle_budget(budget, row, reserved)
        config["rows"].append(row)
        record()
    with ThreadPoolExecutor(max_workers=1) as pool:
        grade_retest_translations(pool, client, budget, [config], 1, record)
    summarize_configuration(config, len(cases))
    measured = all(row["output"] is not None and all(check["status"] != "judge_error"
                   for check in row["checks"]["translation"]) for row in config["rows"])
    report["holdout"] = {"status": "completed" if measured else "partial", "configuration": config,
                         "provenance": "Same frozen holdout documents as the original winner. Outside comparison scoring."}
    report["status"] = "completed" if measured and all(config["rank"] for config in report["configurations"]) else "partial"
    report["detail"] = None if report["status"] == "completed" else "Some measurements remain incomplete."
    report["updated_utc"] = tick()
    report["budget"].update(known_estimated_spend_usd=budget.known_usd, reserved_for_unknown_usd=budget.reserved_unknown_usd)
    report["retest"]["estimated_holdout_spend_usd"] = budget.known_usd - prior_spend
    report["evaluation_only"] = summarize_evaluation_only(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RUNS / "agent1-phase1-v1.json")
    parser.add_argument("--out", type=Path, default=RUNS / "agent1-phase1-retest-v2.json")
    parser.add_argument("--holdout-only", action="store_true", help="Run the fixed holdout for the new winner in a retest report.")
    args = parser.parse_args()
    progress_path = args.out.parent / "retest-attempts" / args.out.name
    if args.out.exists() or progress_path.exists():
        parser.error("Choose a new --out path to preserve earlier runs.")
    data = args.source.read_bytes()
    source = json.loads(data)
    dataset = load_dataset(DEFAULT_DATASET)
    routing_settings()

    def checkpoint(ledger):
        save_report(progress_path, {"original_report_sha256": hashlib.sha256(data).hexdigest(), **ledger})
        print(f'{ledger["status"]} · {len(ledger["configurations"][0]["rows"])} documents per configuration', flush=True)

    with OpenAI(timeout=90, max_retries=0) as client:
        if args.holdout_only:
            report = complete_holdout(source, dataset, client, checkpoint)
            report["retest"]["holdout_attempts_report"] = str(progress_path.relative_to(args.out.parent))
        else:
            repeats, ledger = retest_configurations(source, dataset, client, checkpoint)
            report = merge_report(source, repeats, ledger)
            report["retest"].update(original_report=args.source.name, original_report_sha256=hashlib.sha256(data).hexdigest(),
                                    attempts_report=str(progress_path.relative_to(args.out.parent)))
    save_report(args.out, report)
    print(f'{sum(config["rank"] is not None for config in report["configurations"])} ranked · {args.out}', flush=True)
    return int(report["status"] != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
