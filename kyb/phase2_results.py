"""CedarGuard comparison, benchmark coverage, and recorded request evidence."""

import pandas as pd
import streamlit as st

from kyb.core import ROOT
from kyb.eval_shared import latency_diagnostics, receipt_outcome, reliability
from kyb.phase1_results import (MEASUREMENTS, MODEL_WEIGHTS, RATE_COMPONENTS, RELIABILITY_COUNTS,
                                RELIABILITY_MEASUREMENTS, compare_row, comparison_table, historical_comparison,
                                measurement_columns, recorded_outcome, recorded_traces, reliability_cells,
                                reliability_columns, result_section, result_status, sort_configurations, span)
from kyb.scoring_methodology import render_scoring_methodology


PHASE2_RUNS = ROOT.parent / "runs" / "kyb-phase2"
DETECTION_RATES = {
    "manipulated_detection_rate": ("Manipulated detection", "HIGH answers divided by all manipulated receipts."),
    "unmanipulated_detection_rate": ("Unmanipulated detection", "LOW answers divided by all unmanipulated receipts."),
    "missed_manipulation_rate": ("Missed manipulation", "LOW answers divided by all manipulated receipts."),
    "false_tampering_flag_rate": ("False tampering flags", "HIGH answers divided by all unmanipulated receipts."),
}


def selection_cases(report):
    measured = {row["case_id"] for config in report.get("configurations", []) for row in config.get("rows", [])}
    measured.update(report.get("measured_case_ids", []))
    return [case for case in report.get("dataset", {}).get("cases", []) if case["id"] in measured
            and case.get("split") != "holdout"]


def benchmark_help(report, method, count=None):
    dataset = report.get("dataset", {})
    name = dataset.get("dataset_name", dataset.get("name", "Public document benchmark"))
    url = dataset.get("source_url")
    source = f"[{name}]({url})" if url else name
    cases = selection_cases(report)
    panel = len([case for case in dataset.get("cases", []) if case.get("split") != "holdout"])
    return (f"{method} Up to {len(cases)} measured documents from the {panel}-document selection panel. "
            f"{len(cases) if count is None else count} documents in the denominator per measured configuration. "
            f"Real-world receipt images include benchmark-created edits. {source}")


def guard_measurements(report, configurations):
    rows = []
    measured_configurations = []
    for config in configurations:
        cases = config.get("rows", [])
        measured = {**latency_diagnostics(cases), **config.get("measurements", {})}
        if cases and "rate_counts" not in measured:
            outcomes = []
            for row in cases:
                outcome = receipt_outcome(row.get("exchanges", []), has_output=row.get("actual_risk") is not None,
                                          service_failure=row.get("service_failure", False))
                outcomes.append({**row, "incomplete_response": outcome == "incomplete_response",
                                 "model_refusal": outcome == "model_refusal",
                                 "invalid_response": outcome in {"invalid_response", "incomplete_response"},
                                 "service_failure": outcome == "service_failure"})
            measured.update(reliability(outcomes))
        measured_configurations.append(measured)
        counts = config.get("accuracy", {})
        rows.append({"Model": config["model"], "Reasoning effort": config["reasoning"],
                     "Correct manipulated": counts.get("manipulated", {}).get("correct"),
                     "Correct unmanipulated": counts.get("unmanipulated", {}).get("correct"),
                     "Missed manipulations": counts.get("missed_manipulation"),
                     "False flags": counts.get("false_tampering_flags"),
                     **{label: measured.get(key) for key, (label, _) in DETECTION_RATES.items()},
                     **{label: measured.get(key) for key, label in MEASUREMENTS.items()},
                     **reliability_cells(measured)})
    counts = {
        label: span(config.get("accuracy", {}).get(label, {}).get("documents", 0) for config in configurations)
        for label in ("manipulated", "unmanipulated")
    }
    denominators = {"manipulated_detection_rate": counts["manipulated"], "missed_manipulation_rate": counts["manipulated"],
                    "unmanipulated_detection_rate": counts["unmanipulated"], "false_tampering_flag_rate": counts["unmanipulated"]}
    columns = {label: st.column_config.NumberColumn(format="%.2f%%", help=benchmark_help(report, method, denominators[key]))
               for key, (label, method) in DETECTION_RATES.items()}
    for label, metric in (("Correct manipulated", "manipulated_detection_rate"),
                          ("Correct unmanipulated", "unmanipulated_detection_rate"),
                          ("Missed manipulations", "missed_manipulation_rate"),
                          ("False flags", "false_tampering_flag_rate")):
        method = DETECTION_RATES[metric][1]
        columns[label] = st.column_config.NumberColumn(help=benchmark_help(report, method, denominators[metric]))
    columns.update(measurement_columns())
    columns.update(reliability_columns(
        benchmark_help(report, RATE_COMPONENTS["answer_accuracy"][2],
                       span(row["gradable_answers"] for row in measured_configurations if row.get("gradable_answers") is not None)),
        benchmark_help(report, RATE_COMPONENTS["overall_task_success_rate"][2],
                       span(row["total_cases"] for row in measured_configurations if row.get("total_cases") is not None)),
    ))
    st.caption("Latency breakdowns show time through a successful response or a terminal failure. "
               "Known API charges include recorded usage. Missing costs remain blank.")
    st.dataframe(pd.DataFrame(
        rows, columns=["Model", "Reasoning effort", *[label for label, _ in DETECTION_RATES.values()],
                       "Correct manipulated", "Correct unmanipulated", "Missed manipulations", "False flags",
                       *MEASUREMENTS.values(), *RELIABILITY_COUNTS.values(), *RELIABILITY_MEASUREMENTS.values()],
    ), column_config=columns, hide_index=True, width="stretch")


def guard_results(report, historical=None):
    report = report or {}
    configurations = sort_configurations(report.get("configurations", []))
    recommendation = report.get("recommendation")
    status = result_status(report)
    concern = ""
    if recommendation:
        if report.get("retest") or report.get("ranking_status") == "provisional":
            status += " / provisional leader"
        if misses := recommendation.get("critical_failures"):
            concern = f"{misses} missed manipulations · Review before routing"
    with result_section("CedarGuard — Visual tampering detection", status=status,
                        recommendation=recommendation, concern=concern):
        st.caption(MODEL_WEIGHTS)
        comparison_table([compare_row(config["model"], config["reasoning"], config.get("scores", {}), config.get("rank"))
                          for config in configurations],
                         benchmark_help(report, "Equal average of manipulated and unmanipulated detection rates."))
        with st.expander("Underlying Measurements"):
            if configurations:
                guard_measurements(report, configurations)
            else:
                st.caption("Measurements appear after a live CedarGuard run.")
        guard_scoring_methodology(report)
        with st.expander("Agent Details"):
            guard_evidence(report, configurations)
            if historical:
                with st.expander("Earlier fraud and quality comparison"):
                    historical_comparison("fraud_quality", historical)
        recorded_traces(configurations, "guard", report.get("holdout"), report.get("contract"))


def guard_evidence(report, configurations):
    with st.expander("Golden dataset and test-case coverage"):
        dataset = report.get("dataset", {})
        if dataset.get("cases"):
            st.markdown(benchmark_help(report, "Labels come from the benchmark."))
            st.dataframe([{"Document": case["id"], "Split": case.get("split"),
                           "Manipulated": case.get("manipulated"), "Original group": case.get("group", case.get("group_id")),
                           "Source": case.get("source_url", dataset.get("source_url"))} for case in dataset["cases"]],
                         column_config={"Source": st.column_config.LinkColumn()}, hide_index=True, width="stretch")
        else:
            st.caption("Dataset provenance appears with the recorded evaluation.")
    with st.expander("Individual evaluation results and failures"):
        rows = guard_selected_rows(configurations, "cases")
        if rows:
            st.dataframe([{"Document": row["case_id"], "Expected": row.get("expected_risk"), "Observed": row.get("actual_risk"),
                           "Result": recorded_outcome(row), "Error": row.get("error")} for row in rows],
                         hide_index=True, width="stretch")
        if (holdout := report.get("holdout", {})).get("configuration"):
            candidate = holdout["configuration"]
            st.caption(f'Holdout · {candidate["model"]} · {candidate["reasoning"]} reasoning · {holdout["status"]}')
            st.json(candidate.get("accuracy", {}), expanded=False)


def guard_scoring_methodology(report):
    accuracy = """
| Metric | Weight | How it is measured |
| --- | ---: | --- |
| Manipulated detection | ½ | Correct high-risk assessments divided by all manipulated documents. |
| Unmanipulated detection | ½ | Correct low-risk assessments divided by all unmanipulated documents. |

Equal weighting balances detection with avoiding false flags. Dataset sources and detailed grading criteria are available in **Underlying Measurements**.
"""
    concurrency = " Historical pooled results remain provisional." if report.get("retest") else ""
    render_scoring_methodology(accuracy, concurrency=concurrency)


def guard_selected_rows(configurations, purpose):
    available = [config for config in configurations if config.get("rows")]
    if not available:
        st.caption("Recorded cases appear after a live CedarGuard run.")
        return []
    selected = st.selectbox("Configuration", range(len(available)), key=f"guard-{purpose}-model",
                            format_func=lambda index: f'{available[index]["model"]} · {available[index]["reasoning"]}')
    return available[selected]["rows"]
