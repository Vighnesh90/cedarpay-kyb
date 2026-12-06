"""Evaluation Lab presentation for the Phase 1 run and prior agent measurements."""

import json
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from kyb.core import ROOT
from kyb.downstream_methodology import downstream_methodology
from kyb.eval_shared import latency_diagnostics, receipt_outcome
from kyb.evaluate import PRIMARY_METRICS
from kyb.phase1_eval import classify_ranking
from kyb.phase1_grading import lens_reliability
from kyb.scoring_methodology import render_scoring_methodology


PHASE1_RUNS = ROOT.parent / "runs" / "kyb-phase1"
COMPARISON_COLUMNS = (
    "Model", "Reasoning effort", "Accuracy score", "Latency score", "Cost score", "Overall score", "Rank",
)
METRICS = {
    "extraction": ("Extraction accuracy", "Whitespace-only exact comparison with the original printed value."),
    "classification": ("Classification accuracy", "Exact agreement with canonical document type, issuer, language and jurisdiction labels."),
    "translation": ("Translation accuracy", "Binary semantic agreement with independent English references, graded by a fixed evaluator."),
}
TRANSLATION_LANGUAGES = {"es": "Spanish", "fr": "French"}
TRANSLATION_REFERENCES = {
    "official_parallel": "Official publisher parallel",
    "official_terminology": "Official terminology",
    "human_validated": "Independently human-validated",
    "provisional": "Provisional reference",
    "provisional_ai": "Provisional AI-generated reference",
}
MEASUREMENTS = {
    "p50_seconds": "P50 latency (s)",
    "p90_seconds": "P90 latency (s)",
    "success_p50_seconds": "Successful P50 latency (s)",
    "success_p90_seconds": "Successful P90 latency (s)",
    "failure_p50_seconds": "Failed P50 latency (s)",
    "failure_p90_seconds": "Failed P90 latency (s)",
    "average_input_tokens": "Average input tokens",
    "average_cached_tokens": "Average cached input tokens",
    "average_output_tokens": "Average output tokens",
    "average_reasoning_tokens": "Average reasoning tokens",
    "average_cost_usd": "Estimated API cost per document (US$)",
    "known_average_cost_usd": "Known API charges per document (US$)",
    "priced_documents": "Fully priced documents",
}
RELIABILITY_MEASUREMENTS = {
    "answer_accuracy": "Answer accuracy",
    "service_failure_rate": "Service failure rate",
    "overall_task_success_rate": "Overall task success rate",
    "retry_rate": "Retry rate",
    "retry_recovery_rate": "Retry recovery rate",
}
RELIABILITY_COUNTS = {
    "correct_answers": "Correct answers",
    "incorrect_answers": "Incorrect answers",
    "service_failures": "Service failures",
    "invalid_responses": "Invalid or incomplete responses",
    "incomplete_responses": "Incomplete responses",
    "model_refusals": "Model refusals",
    "unable_to_assess": "Unable to assess",
    "retried_cases": "Retried cases",
    "recovered_cases": "Recovered after retry",
    "latency_success_count": "Successful latency cases",
    "latency_failure_count": "Failed latency cases",
}
RATE_COMPONENTS = {
    "answer_accuracy": ("correct_answers", "gradable_answers", "Correct cases divided by gradable answers."),
    "overall_task_success_rate": ("correct_answers", "total_cases", "Correct cases divided by all applicable cases."),
    "service_failure_rate": ("service_failures", "total_cases", "Service failures divided by all applicable cases."),
    "retry_rate": ("retried_cases", "total_cases", "Retried cases divided by all applicable cases."),
    "retry_recovery_rate": ("recovered_cases", "retried_cases", "Cases that recovered after retry divided by all retried cases."),
}
MODEL_WEIGHTS = "Model selection weighs accuracy at 80%, latency at 10%, and cost at 10%."
HISTORICAL_SOURCE = "https://github.com/Vighnesh90/cedarpay-kyb/blob/main/kyb/data/golden.json"


def latest_report(directory=PHASE1_RUNS):
    unmeasured = None
    directory = Path(directory)
    recorded = sorted(directory.glob("*.json"), key=lambda item: item.stat().st_mtime, reverse=True)
    bundled = ROOT / "data" / "evaluations" / f"{directory.name}.json"
    for path in [*recorded, bundled]:
        try:
            report = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if report.get("configurations") and "dataset" in report:
            return report
        if unmeasured is None and "configurations" in report and "dataset" in report:
            unmeasured = report
    return unmeasured


def comparison_table(rows, accuracy_help=None):
    row_height = 30
    columns = {
        label: st.column_config.NumberColumn(format="%.2f", help=accuracy_help if label == "Accuracy score" else None)
        for label in COMPARISON_COLUMNS[2:-1]
    }
    columns["Rank"] = st.column_config.NumberColumn(format="%d")
    st.dataframe(pd.DataFrame(rows, columns=COMPARISON_COLUMNS), column_config=columns, row_height=row_height,
                 height=min(480, max(75, (len(rows) + 1) * row_height + 8)), hide_index=True, width="stretch")


def compare_row(model, effort, scores, rank):
    return {"Model": model, "Reasoning effort": effort, "Rank": rank,
            **{f"{name.title()} score": scores.get(name) for name in ("accuracy", "latency", "cost", "overall")}}


def sort_configurations(configurations):
    return sorted(configurations,
                  key=lambda row: (row.get("rank") is None, row.get("rank") or 0,
                                   row["model"], row["reasoning"]))


def metric_tooltip(metric, report):
    label, method = METRICS[metric]
    if not any(row.get("accuracy", {}).get(metric, {}).get("checks")
               for row in report.get("configurations", [])):
        return f"{label}. {method} This run has no recorded checks for this metric."
    sources, coverage = measured_sources(metric, report)
    if not sources:
        return f"{label}. {method} Measurement counts and sources are unavailable for this run."
    lines = []
    for source in sources:
        dataset = source["dataset_name"]
        if source.get("source_url"):
            dataset = f'[{dataset}]({source["source_url"]})'
        lines.append(f'- {dataset} ({source["source_type"]}) · {source["documents"]} documents, {source["checks"]} checks')
    sections = [method, coverage, "\n".join(lines)]
    if metric == "translation":
        reference_help = translation_reference_help(report)
        if reference_help:
            sections.append(reference_help)
    return "\n\n".join(sections)


def translation_observations(configuration, cases):
    """Attach gold language and reference provenance to the checks actually recorded."""
    for row in configuration.get("rows", []):
        case = cases.get(row["case_id"], {})
        if case.get("split") == "holdout":
            continue
        references = {(label["field"], label["source"]): label
                      for label in case.get("translations", [])}
        for check in row.get("checks", {}).get("translation", []):
            label = references.get((check.get("key"), check.get("source")), {})
            language = check.get("language") or case.get("classification", {}).get("language")
            reference = check.get("reference_status") or label.get("reference_status")
            yield (TRANSLATION_LANGUAGES.get(language, language or "Unspecified language"),
                   TRANSLATION_REFERENCES.get(reference, "Unspecified reference provenance"), check["passed"])


def translation_reference_help(report):
    dataset = report.get("dataset", {})
    cases = {case["id"]: case for case in dataset.get("cases", [])}
    measured = [Counter((language, reference) for language, reference, _ in translation_observations(config, cases))
                for config in report.get("configurations", []) if config.get("rows")]
    pairs = {pair for configuration in measured for pair in configuration}
    if not pairs:
        return report.get("translation_provenance_help", "")
    lines = []
    for language, reference in sorted(pairs):
        counts = [configuration[language, reference] for configuration in measured]
        low, high = min(counts), max(counts)
        displayed_count = str(high) if low == high else f"{low}–{high}"
        unit = "check" if low == high == 1 else "checks"
        lines.append(f"- {language} · {reference} · {displayed_count} {unit} per configuration")
    version = dataset.get("dataset_version")
    heading = "**Reference provenance for recorded checks**"
    if version:
        heading += f" · {version}"
    return "\n".join((heading, *lines))


def translation_language_rows(report, configurations):
    cases = {case["id"]: case for case in report.get("dataset", {}).get("cases", [])}
    rows = []
    for config in configurations:
        counts, correct = Counter(), Counter()
        for language, _, passed in translation_observations(config, cases):
            counts[language] += 1
            correct[language] += int(bool(passed))
        for language, count in sorted(counts.items()):
            rows.append({"Model": config["model"], "Reasoning effort": config["reasoning"], "Source language": language,
                         "Checks passed": f"{correct[language]}/{count}", "Translation accuracy": 100 * correct[language] / count})
    return rows or report.get("translation_language_summary", [])


def measured_sources(metric, report):
    dataset = report.get("dataset", {})
    cases = {case["id"]: case for case in dataset.get("cases", [])}
    configurations = report["configurations"]
    if not cases or not any(row.get("rows") for row in configurations):
        return [source for source in dataset.get("provenance", {}).get(metric, [])
                if source.get("split") != "holdout"], "Measured selection panel per configuration"
    grouped = {}
    observed = set()
    for config in configurations:
        documents, checks = Counter(), Counter()
        for row in config.get("rows", []):
            count = len(row.get("checks", {}).get(metric, []))
            case = cases.get(row["case_id"])
            if not count or not case:
                continue
            key = case["dataset_name"], case["source_type"]
            grouped.setdefault(key, {"dataset_name": key[0], "source_type": key[1],
                                     "source_url": case["source_url"], "documents": 0, "checks": 0})
            documents[key] += 1
            checks[key] += count
        observed.add((documents.total(), checks.total()))
        for key in documents:
            grouped[key]["documents"] = max(grouped[key]["documents"], documents[key])
            grouped[key]["checks"] = max(grouped[key]["checks"], checks[key])
    label = "Measured selection panel per configuration" if len(observed) == 1 else (
        "Configurations have different coverage in this run. Counts show the largest measured coverage for each source."
    )
    return list(grouped.values()), label


def reliability_cells(measured):
    values = {label: measured.get(key) for key, label in RELIABILITY_COUNTS.items()}
    for key, label in RELIABILITY_MEASUREMENTS.items():
        numerator_key, denominator_key, _ = RATE_COMPONENTS[key]
        counts = measured.get("rate_counts", {}).get(key, {})
        numerator = counts.get("numerator", measured.get(numerator_key))
        denominator = counts.get("denominator", measured.get(denominator_key))
        rate = measured.get(key)
        if numerator is None or denominator is None:
            values[label] = f"{rate:.2f}%" if rate is not None else None
            continue
        values[label] = f"{numerator}/{denominator}" + (f" ({rate:.2f}%)" if rate is not None else "")
    return values


def reliability_columns(answer_help, task_help=None):
    return {
        label: st.column_config.TextColumn(
            help=answer_help if key == "answer_accuracy" else
            task_help if key == "overall_task_success_rate" and task_help else RATE_COMPONENTS[key][2]
        )
        for key, label in RELIABILITY_MEASUREMENTS.items()
    }


def measurement_columns():
    return {
        label: st.column_config.NumberColumn(
            format="%d" if key == "priced_documents" else "%.6f" if "cost" in key else "%.2f"
        )
        for key, label in MEASUREMENTS.items()
    }


def lens_case_help(report, methodology, measured, denominator_key):
    datasets = {
        (case["dataset_name"], case.get("source_url"), case.get("source_type"))
        for case in report.get("dataset", {}).get("cases", []) if case.get("split") != "holdout"
    }
    sources = [
        f'[{name}]({url}) ({kind})' if url else f'{name} ({kind})'
        for name, url, kind in sorted(datasets, key=lambda source: source[0])
    ]
    denominators = sorted({row[denominator_key] for row in measured if row.get(denominator_key) is not None})
    denominator = "–".join(map(str, (denominators[:1] + denominators[-1:]) if len(denominators) > 1 else denominators))
    description = f" {denominator} cases per configuration in the measured denominator." if denominator else ""
    if sources:
        description += " " + ", ".join(sources) + "."
    return methodology + description


def phase1_measurements(report, configurations):
    rows = []
    measured_configurations = []
    metric_labels = [metric[0] for metric in METRICS.values()]
    check_labels = {metric: f"{label.split()[0]} checks passed" for metric, (label, _) in METRICS.items()}
    for configuration in configurations:
        case_rows = configuration.get("rows", [])
        measured = {**latency_diagnostics(case_rows), **lens_reliability(case_rows),
                    **configuration.get("measurements", {})}
        measured_configurations.append(measured)
        counts = configuration.get("accuracy", {})
        cases = {label: f'{counts[metric]["correct"]}/{counts[metric]["checks"]}'
                 for metric, label in check_labels.items() if counts.get(metric, {}).get("checks")}
        rows.append({"Model": configuration["model"], "Reasoning effort": configuration["reasoning"],
                     **{label: measured.get(f"{metric}_accuracy") for metric, (label, _) in METRICS.items()},
                     **cases, **{label: measured.get(key) for key, label in MEASUREMENTS.items()},
                     **reliability_cells(measured)})
    column_config = {label: st.column_config.NumberColumn(width=125, format="%.2f%%", help=metric_tooltip(metric, report))
                     for metric, (label, _) in METRICS.items()}
    column_config.update({label: st.column_config.TextColumn(help=metric_tooltip(metric, report))
                          for metric, label in check_labels.items()})
    column_config.update(measurement_columns())
    column_config.update(reliability_columns(
        lens_case_help(report, "Cases passing every applicable extraction, classification and translation check, "
                       "divided by gradable cases.", measured_configurations, "gradable_answers"),
        lens_case_help(report, RATE_COMPONENTS["overall_task_success_rate"][2],
                       measured_configurations, "total_cases"),
    ))
    st.caption("Latency breakdowns show time through a successful response or a terminal failure. "
               "Known API charges include recorded usage. Missing costs remain blank.")
    st.dataframe(pd.DataFrame(rows, columns=["Model", "Reasoning effort", *metric_labels, *check_labels.values(), *MEASUREMENTS.values(),
                                           *RELIABILITY_COUNTS.values(), *RELIABILITY_MEASUREMENTS.values()]),
                 column_config=column_config, hide_index=True, width="stretch")
    if by_language := translation_language_rows(report, configurations):
        st.markdown("**Translation accuracy by source language**")
        st.dataframe(by_language, hide_index=True, width="stretch", column_config={
            "Translation accuracy": st.column_config.NumberColumn(format="%.2f%%", help=metric_tooltip("translation", report)),
        })


def result_section(title, *, status, recommendation=None, concern=""):
    """Use independent, native disclosures for each Evaluation Lab result."""
    summary = [f"**{title}**"]
    if recommendation:
        model = recommendation["model"]
        reasoning = recommendation.get("reasoning", recommendation.get("reasoning_effort"))
        summary.append(f"{model} · {reasoning} reasoning" if reasoning else model)
        score = recommendation.get("overall_score", recommendation.get("composite_score"))
        if score is not None:
            summary.append(f"{score:.2f}/100 overall")
    summary.append(status)
    if concern:
        summary.append(concern)
    return st.expander(" · ".join(summary), expanded=False)


def result_status(report):
    status = report.get("status")
    if status in {"completed", "partial", "blocked"}:
        return {"completed": "Evaluation complete", "partial": "Partial evaluation", "blocked": "Evaluation blocked"}[status]
    if status and (status.endswith("running") or status == "starting"):
        return "Evaluation in progress"
    return "Evaluation results pending"


def phase1_results(report, historical=None):
    report = report or {}
    configurations = sort_configurations(report.get("configurations", []))
    recommendation = report.get("recommendation")
    status = result_status(report)
    concern = ""
    ranking_status = report.get("ranking_status")
    ranking_detail = report.get("ranking_detail")
    if recommendation:
        if ranking_status is None:
            ranked = [configuration for configuration in configurations if configuration.get("rank") is not None]
            ranking_status, ranking_detail = classify_ranking(report, ranked)
        if ranking_status != "comparable":
            status += " / provisional leader"
        if failures := recommendation.get("critical_failures"):
            concern = f"{failures} critical failures · Review before routing"
        holdout = (report.get("holdout") or {}).get("configuration") or {}
        if failures := lens_reliability(holdout.get("rows", []))["service_failures"]:
            concern = " · ".join(filter(None, (concern, f"{failures} holdout service failure(s)")))
    with result_section("CedarLens — Document understanding", status=status,
                        recommendation=recommendation, concern=concern):
        if ranking_detail:
            st.caption(ranking_detail)
        phase1_comparison(report, configurations)
        with st.expander("Underlying Measurements"):
            if configurations:
                phase1_measurements(report, configurations)
            else:
                st.caption("Measurements appear after a live CedarLens run.")
        lens_scoring_methodology(report)
        with st.expander("Agent Details"):
            phase1_details(report, configurations)
            if historical:
                with st.expander("Earlier extraction comparison"):
                    historical_agent_results("Extraction before Phase 1", "extraction", historical, details=False)
        recorded_traces(configurations, "phase1", report.get("holdout"),
                        report.get("contract"), include_translation=True)


def phase1_comparison(report, configurations):
    st.caption(MODEL_WEIGHTS)
    if report.get("operating_conditions", {}).get("workers") == 1 and not report.get("retest"):
        st.caption("Single controlled run · one request in flight · up to one retry per eligible failure.")
    unpriced = [config for config in configurations if (measured := config.get("measurements", {}))
                and measured.get("priced_documents") != measured.get("attempted_documents")]
    if unpriced:
        ranked = sum(config.get("rank") is not None for config in configurations)
        st.caption(f"{ranked} configurations ranked · {len(unpriced)} with incomplete usage")
    elif not configurations and report.get("status"):
        st.caption(report.get("detail") or f'Run status · {report["status"].replace("_", " ")}')
    if retest := report.get("retest"):
        ranked = sum(config.get("rank") is not None for config in configurations)
        st.caption(f'{ranked} configurations ranked · {len(retest["configurations"])} retested on the original documents')
    comparison_table([compare_row(config["model"], config["reasoning"], config.get("scores", {}), config.get("rank"))
                      for config in configurations],
                     "Equal average of extraction, classification and translation accuracy. See the measurements for dataset details.")


def phase1_details(report, configurations):
    with st.expander("Golden dataset and test-case coverage"):
        dataset = report.get("dataset", {})
        if dataset:
            st.write(f'{dataset.get("dataset_name", dataset.get("name", "Golden dataset"))} · '
                     f'{dataset.get("dataset_version", "Version unrecorded")}')
            if dataset.get("cases"):
                st.dataframe([{
                    "Case": case.get("id"), "Split": case.get("split"),
                    "Data type": case.get("source_type"), "Dataset": case.get("dataset_name"),
                    "Source": case.get("source_url"), "Evidence": case.get("evidence_mode"),
                } for case in dataset["cases"]], column_config={"Source": st.column_config.LinkColumn()},
                             hide_index=True, width="stretch")
        else:
            st.caption("Dataset provenance appears with the recorded evaluation.")
    with st.expander("Individual evaluation results and failures"):
        case_details(configurations, report.get("holdout"))


def recorded_outcome(row):
    outcome = row.get("evaluation_outcome") or receipt_outcome(
        row.get("exchanges", []), has_output=row.get("output") is not None or row.get("actual_risk") is not None,
        service_failure=bool(row.get("service_failure") or (row.get("error") or "").startswith("OpenAI request failed")),
    )
    if outcome != "gradable":
        return outcome.replace("_", " ").capitalize()
    if row.get("unable_to_assess") or row.get("actual_risk") == "UNABLE_TO_ASSESS":
        label = "Unable to assess"
    elif row.get("correct") is not None:
        label = "Correct" if row["correct"] else "Incorrect"
    else:
        checks = [check for items in row.get("checks", {}).values() for check in items]
        if any(check.get("status") in ("pending", "judge_error") for check in checks):
            label = "Translation grading incomplete"
        else:
            label = "Correct" if checks and all(check["passed"] for check in checks) else "Incorrect"
    if row.get("retry_recovered"):
        label += " · Recovered after retry"
    return label


def recorded_traces(configurations, key, holdout=None, contract=None, *, include_translation=False):
    available = [config for config in configurations if config.get("rows")]
    if holdout and (confirmation := holdout.get("configuration", {})).get("rows"):
        available.append({**confirmation, "holdout": True})
    with st.expander("Request and Response Traces"):
        if not available:
            st.caption("This report contains no saved case traces.")
            if contract:
                st.markdown("**Recorded request template**")
                st.json(contract, expanded=False)
            return
        selected = st.selectbox(
            "Trace configuration", range(len(available)), key=f"{key}-trace-model",
            format_func=lambda index: f'{available[index]["model"]} · {available[index]["reasoning"]}'
            + (" · holdout" if available[index].get("holdout") else ""),
        )
        rows = available[selected]["rows"]
        case = st.selectbox("Trace case", range(len(rows)), key=f"{key}-trace-case",
                            format_func=lambda index: rows[index].get("case_id", rows[index].get("id")))
        row = rows[case]
        exchanges = row.get("exchanges", [])
        if exchanges:
            st.caption("Recorded requests include the prompt, schema and inputs. Image descriptors represent uploaded pages.")
            st.json(exchanges, expanded=False)
        else:
            st.caption("This case has no recorded API exchange.")
        if include_translation:
            judgments = [check["judge"] for check in row.get("checks", {}).get("translation", []) if check.get("judge")]
            if judgments:
                st.markdown("**Translation evaluation traces**")
                if (contract or {}).get("translation_judge"):
                    st.json({"reference_judge_contract": contract["translation_judge"], "judgments": judgments},
                            expanded=False)
                else:
                    st.json(judgments, expanded=False)


def lens_scoring_methodology(report):
    accuracy = """
| Metric | Weight | How it is measured |
| --- | ---: | --- |
| Extraction | ⅓ | Exact match against golden values, allowing harmless whitespace normalization. |
| Classification | ⅓ | Match against expected canonical document categories. |
| Translation | ⅓ | An AI judge checks whether the translation preserves the original meaning. |

All three capabilities are weighted equally because each contributes to reliable document understanding.
"""
    cases = report.get("dataset", {}).get("cases", [])
    development = [case for case in cases if case.get("split") == "development"]
    if development:
        genuine = sum(case.get("source_type") == "genuine" for case in development)
        synthetic = sum(case.get("source_type") == "synthetic" for case in development)
        accuracy += f"\n**Test dataset** · {len(development)} documents"
        if genuine + synthetic == len(development):
            accuracy += f" — {genuine} real-world documents and {synthetic} synthetic specimens"
        accuracy += "."
        if holdout := sum(case.get("split") == "holdout" for case in cases):
            if holdout == 1:
                accuracy += " One additional document is reserved for holdout validation."
            else:
                accuracy += f" {holdout} additional documents are reserved for holdout validation."
        accuracy += "\n"
    accuracy += "\nDataset sources and detailed grading criteria are available in **Underlying Measurements**."
    concurrency = " The controlled CedarLens sweep uses one request at a time."
    if report.get("retest"):
        concurrency += " Historical pooled results remain provisional."
    render_scoring_methodology(accuracy, concurrency=concurrency)


def case_details(configurations, holdout):
    available = [config for config in configurations if config.get("rows")]
    if not available:
        st.caption("Case results appear after a live CedarLens run.")
        return
    selected = st.selectbox("Result configuration", range(len(available)), key="phase1-case-model",
                            format_func=lambda idx: f'{available[idx]["model"]} · {available[idx]["reasoning"]}')
    configuration = available[selected]
    critical = configuration.get("critical_failures", [])
    st.caption(f"Critical failures recorded · {len(critical)}")
    if critical:
        st.dataframe([{"Case": failure["case_id"], "Field": failure["key"], "Reason": failure["critical"],
                       "Expected": failure["expected"], "Observed": failure["actual"]} for failure in critical],
                     hide_index=True, width="stretch")
    accuracy = configuration.get("accuracy", {})
    if accuracy:
        st.dataframe([{"Metric": METRICS[metric][0], "Data type": name, "Correct checks": counts["correct"],
                       "Total checks": counts["checks"], "Documents": counts["documents"]}
                      for metric, value in accuracy.items() for name, counts in value["by_source_type"].items()
                      if counts["checks"]], hide_index=True, width="stretch")
    rows = configuration["rows"]
    case = st.selectbox("Result case", range(len(rows)), key="phase1-case-id",
                        format_func=lambda idx: rows[idx]["case_id"])
    st.markdown(f'**Outcome** · {recorded_outcome(rows[case])}')
    st.json({key: value for key, value in rows[case].items() if key != "exchanges"}, expanded=False)
    if holdout and holdout.get("status") != "not_run":
        st.markdown("**Separate holdout result**")
        measured = holdout.get("configuration", {})
        if measured:
            samples = measured.get("measurements", {})
            usable = samples.get("usable_responses", 0)
            attempted = samples.get("attempted_documents", 0)
            st.caption(f'{measured["model"]} · {measured["reasoning"]} reasoning · {usable} of {attempted} documents returned an answer')
            if failures := sum(bool(row.get("service_failure")) for row in measured.get("rows", [])):
                st.warning(f"Service failures after retry · {failures}")
        else:
            st.caption(holdout.get("detail") or holdout["status"].title())
        if measured.get("accuracy"):
            st.caption("Check totals include every attempted document.")
            st.dataframe([{"Metric": METRICS[metric][0], "Correct checks": counts["correct"],
                           "Total checks": counts["checks"], "Documents": counts["documents"]}
                          for metric, counts in measured["accuracy"].items()], hide_index=True, width="stretch")


def historical_agent_results(title, stage, report, details=True):
    winner = (report or {}).get("winners", {}).get(stage)
    if not details:
        st.subheader(title)
        if winner:
            st.markdown(f'**{winner["model"]}** · {winner["reasoning_effort"]} reasoning · Historical leader')
        historical_comparison(stage, report)
        return
    status = "Historical leader" if winner else "Evaluation results pending"
    concern = ""
    if winner and winner.get("service_failures"):
        concern = f'{winner["service_failures"]} service failure(s)'
    with result_section(title, status=status, recommendation=winner, concern=concern):
        historical_comparison(stage, report)


def historical_comparison(stage, report):
    report = report or {}
    scored_stages = ("validation", "address_verification")
    if stage in scored_stages:
        st.caption(MODEL_WEIGHTS)
    if report:
        st.caption("Historical comparison on synthetic cases from an earlier workflow revision.")
    configs = [(config, config["stages"][stage]) for config in report.get("configurations", [])
               if stage in config["stages"]]
    configs.sort(key=lambda item: (item[1].get("composite_score") is None, -(item[1].get("composite_score") or 0),
                                   -(item[1].get("accuracy") or 0), item[1].get("mean_case_cost_usd") or 0))
    rows = []
    for idx, (config, result) in enumerate(configs, 1):
        scores = {name: result[f"{name}_score"] * 100 if result.get(f"{name}_score") is not None else None
                  for name in ("latency", "cost")}
        scores.update(accuracy=result["accuracy"] * 100 if result.get("accuracy") is not None else None,
                      overall=result.get("composite_score"))
        rows.append(compare_row(config["model"], config["reasoning_effort"], scores,
                                idx if scores["overall"] is not None else None))
    metrics = PRIMARY_METRICS.get(stage, ())
    comparison_table(rows, historical_help(report, configs, metrics))
    with st.expander("Underlying Measurements"):
        if configs:
            historical_measurements(stage, report, configs, metrics)
        else:
            st.caption("Historical measurements are unavailable.")
    if stage in scored_stages:
        downstream_methodology(stage, report)
        with st.expander("Agent Details"):
            st.write(historical_help(report, configs, metrics))
        trace_configurations = [
            {"model": config["model"], "reasoning": config["reasoning_effort"],
             "rows": [row for row in config.get("rows", []) if row.get("stage") == stage and not row.get("skipped")]}
            for config, _ in configs
        ]
        recorded_traces(trace_configurations, stage)


HISTORICAL_METHODS = {
    "Address verification · lookup disposition": (
        "Compare the returned lookup disposition and normalized address against the expected result. "
        "The evaluation uses simulated provider responses."
    ),
    "Validation · field agreement": (
        "Count the required field comparisons whose structured match status agrees with the expected reconciliation."
    ),
}


def span(values):
    values = sorted(set(values))
    return "–".join(str(number) for number in (values[:1] + values[-1:] if len(values) > 1 else values)) or "unrecorded"


def historical_help(report, configurations, metrics):
    checks = span(sum(result["metrics"].get(metric, [0, 0])[1] for metric in metrics)
                  for _, result in configurations)
    documents = span(result.get("attempted", result.get("available", 0)) for _, result in configurations)
    method = " ".join(HISTORICAL_METHODS.get(metric, "") for metric in metrics).strip()
    return (f'{method or "Deterministic checks compare structured findings with synthetic labels."} '
            f'{len(report.get("case_ids", []))} specimens in the historical panel. '
            f'{documents} attempted documents and {checks} reference checks per configuration. '
            f'[CedarPay synthetic golden cases]({HISTORICAL_SOURCE})')


def historical_measurements(stage, report, configurations, metrics):
    labels = {metric: metric.split(" · ", 1)[-1].capitalize() for metric in metrics}
    rows = []
    for config, result in configurations:
        attempts = result.get("attempted") or 0
        relevant = [row for row in config.get("rows", []) if row.get("stage") == stage]
        measured = {**(latency_diagnostics(relevant) if relevant else {}), **result}
        for key, legacy in (("p50_seconds", "p50_ms"), ("p90_seconds", "p90_ms"),
                            ("success_p50_seconds", "success_p50_ms"), ("success_p90_seconds", "success_p90_ms"),
                            ("failure_p50_seconds", "failure_p50_ms"), ("failure_p90_seconds", "failure_p90_ms")):
            if measured.get(key) is None and result.get(legacy) is not None:
                measured[key] = result[legacy] / 1000
        measured.update(average_cost_usd=result.get("mean_case_cost_usd"), priced_documents=result.get("priced_cases"))
        for token in ("input", "cached", "output", "reasoning"):
            total = result.get(f"{token}_tokens")
            if attempts and total is not None:
                measured[f"average_{token}_tokens"] = total / attempts
        row = {"Model": config["model"], "Reasoning effort": config["reasoning_effort"],
               **{label: measured.get(key) for key, label in MEASUREMENTS.items()}, **reliability_cells(measured)}
        for metric, label in labels.items():
            n, d = result["metrics"].get(metric, [0, 0])
            row[label] = f"{n}/{d}" if d else None
        rows.append(row)
    columns = {label: st.column_config.TextColumn(help=historical_help(report, configurations, [metric]))
               for metric, label in labels.items()}
    columns.update(measurement_columns())
    source = f' [CedarPay synthetic golden cases]({HISTORICAL_SOURCE})'
    columns.update(reliability_columns(
        f'All applicable stage checks passed among {span(result["gradable_answers"] for _, result in configurations if result.get("gradable_answers") is not None)} '
        f'gradable cases per configuration in the {len(report.get("case_ids", []))}-specimen panel.' + source,
        RATE_COMPONENTS["overall_task_success_rate"][2] + source,
    ))
    st.dataframe(rows, hide_index=True, width="stretch", column_config=columns)
