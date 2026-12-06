"""CedarPay KYB merchant onboarding, reviewer workspace, evaluation and impact."""
import hashlib
import json
import os
from datetime import date
from statistics import median

import streamlit as st

from kyb.agent_matrix import OUTPUT_DIRECTORY as MATRIX_RUNS
from kyb.agents import BASELINE_MODEL, BASELINE_REASONING, MODEL_STAGES, STAGES, investigate, redact, routing_settings, settings
from kyb.core import (OUTCOMES, ROOT, apply_result, ingest, mask, new_case, read_json,
                      record_event, review_case, reverse_corrections, valid_evidence)
from kyb.evaluate import RUNS, run, save, workflow_fingerprint
from kyb.eval_shared import RETRY_POLICY
from kyb.impact import impact
from kyb.manual_review import MANUAL_REVIEW_PROFILE, manual_demo_document, manual_review
from kyb.merchant_dashboard import merchant_dashboard
from kyb.phase1_results import (historical_agent_results, latest_report, phase1_results, reliability_cells, result_section,
                                reliability_columns)
from kyb.phase2_results import PHASE2_RUNS, guard_results

POLICY = read_json("policies")
PROFILES = {p["account_id"]: p for p in read_json("profiles")}
ARCHIVED_EVALUATIONS = ROOT / "data" / "evaluations"
STAGE_NAMES = {
    "extraction": "CedarLens — Extraction, classification and translation",
    "identification": "Document eligibility",
    "cedar_guard": "CedarGuard — Visual tampering detection",
    "fraud_quality": "Fraud and quality check",
    "address_verification": "CedarLocate — Independent address verification",
    "validation": "CedarMatch — Merchant information validation",
    "decision": "CedarResolve — Verification decision",
    "classification": "Classification",
    "quality": "Document quality",
    "integrity": "Integrity assessment",
    "matching": "Information matching",
}
SCENARIOS = {
    "Approve a matching document": ("CP-K102", "All four details agree once the street abbreviation is standardized."),
    "Flag conflicting registration": (
        "CP-K104", "See how verification handles two conflicting registration numbers.",
    ),
    "Translate a Spanish document": ("CP-K103", "Read the Spanish evidence and compare all four details with the application."),
    "Look up a missing address": ("CP-K121", "Find the address in the business directory and match it to the application."),
    "Catch an expired document": ("CP-K111", "The details can match and the expired document still needs replacing."),
}
MANUAL_SCENARIO = "Manual review walkthrough"
MANUAL_ID = MANUAL_REVIEW_PROFILE["account_id"]
WORKFLOW_MODES = ("Before AI", "After AI")
BUSINESS_FIELDS = {
    "legal_name": "Legal business name",
    "registration_number": "Registration number",
    "address": "Registered business address",
    "expiry_date": "Document expiry date",
}
SOURCE_FIELDS = {**BUSINESS_FIELDS, "issue_date": "Document issue date", "issuing_authority": "Issuing authority"}

CSS = """
<style>
:root {--cedar-ink:#17382f;--cedar-green:#156d52;--cedar-muted:#526860;}
[data-testid="stSidebar"] {border-right:1px solid #e2ebe7;}
[data-testid="stSidebar"] [data-testid="stMarkdown"] p {color:var(--cedar-muted);}
[data-testid="stAppDeployButton"] {display:none;}
[data-testid="stMainBlockContainer"] {padding-top:2rem;max-width:1350px;}
h1,h2,h3 {letter-spacing:-.035em;color:var(--cedar-ink);}
[data-testid="stMetric"] {background:#f0f7f3;border:1px solid #e1ebe5;padding:.75rem 1rem;border-radius:10px;}
[data-testid="stMetricValue"] {font-size:1.3rem;letter-spacing:-.035em;white-space:normal;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:12px;}
[data-testid="stSidebar"] h2 {font-weight:800}
[data-testid="stText"] {white-space:pre-wrap;overflow-wrap:anywhere}

.st-key-cedar-steps {background:#edf4ef;}
.cedar-completed {display:flex;align-items:center;gap:.55rem;margin:.4rem 0;color:#4e645b;font-size:.85rem;}
.cedar-completed span {display:grid;place-items:center;width:1.42rem;height:1.42rem;
    border-radius:50%;background:#dcebe1;color:#246047;}
.cedar-completed .sr-only {position:absolute;width:1px;height:1px;padding:0;overflow:hidden;clip-path:inset(50%);}
.st-key-cedar-steps button {justify-content:flex-start;text-align:left;font-size:.86rem;}
.st-key-cedar-business-summary {background:#fbfcf9;}
@media(max-width:650px) {
    [data-testid="stMainBlockContainer"] {padding-top:2.75rem}
    [data-testid="stMetricValue"] {font-size:1.05rem}
}
</style>
"""


def documents_path(profile):
    return ROOT / "data" / "documents" / profile["file"]


def money(amount):
    return "Unpriced" if amount is None else f"US${amount:.5f}"


def saved_reports():
    reports = []
    local_paths = sorted(RUNS.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    archived_paths = sorted(ARCHIVED_EVALUATIONS.glob("registry-layout-*.json"))
    seen = set()
    for path in [*local_paths, *archived_paths]:
        try:
            report = json.loads(path.read_text())
            identity = (report["timestamp"], report.get("corpus_sha256"),
                        tuple(sorted(report["models"].items())), tuple(sorted(report.get("reasoning", {}).items())))
        except (KeyError, ValueError, OSError):
            continue
        if identity not in seen:
            reports.append(report)
            seen.add(identity)
    return reports


def document_digests():
    return {rid: hashlib.sha256(documents_path(profile).read_bytes()).hexdigest()
            for rid, profile in PROFILES.items()}


def report_matches_documents(report, digests):
    recorded = report.get("document_sha256") or {
        row["id"]: row.get("document_sha256") for row in report.get("rows", ())
    }
    return bool(recorded) and all(digest and digests.get(rid) == digest for rid, digest in recorded.items())


def outcome_label(outcome):
    return OUTCOMES.get(outcome, outcome)


def open_review(rid, mode):
    st.session_state["workspace"] = "Risk Operations"
    st.session_state["risk_workflow"] = mode
    st.session_state["risk-workflow"] = mode
    st.session_state[f"review-case-{mode}"] = rid


def merchant_status(case, mode):
    outcome = case["outcome"]
    result = case["decision"]
    if outcome in {"verified", "human_verified"}:
        st.success("Your business is verified.")
    elif mode == "Before AI":
        st.info("We’re reviewing your business details. This usually takes about 24 hours. "
                "You can check Home for an update.")
    elif outcome == "error":
        st.error("Verification is temporarily unavailable. Risk Operations can review your submission.")
    elif outcome in {"resubmit", "more_evidence"}:
        message = (result["reason"] if result and outcome == result["outcome"]
                   else "Risk Operations requested a replacement document.")
        st.warning(message)
    elif outcome == "rejected":
        st.error("This verification could not be completed under the current policy. Contact Risk Operations for next steps.")
    else:
        st.info("Risk Operations will review the evidence. You can check this page for the decision.")


VERIFY_BUSINESS = "Verify business"
REVIEW_AND_ACTIVATE = "Review & activate"
DASHBOARD_HOME = "Dashboard home"


def onboarding_rail(step, pages, account):
    with st.container(border=True, key="cedar-steps"):
        st.markdown("**Account setup**")
        st.html('<p class="cedar-completed"><span aria-hidden="true">✓</span>Business details'
                '<span class="sr-only">Completed</span></p>')
        for title in (VERIFY_BUSINESS, REVIEW_AND_ACTIVATE):
            active = title == step
            if st.button(title, key=f"cedar-progress-{title}", width="stretch",
                         type="primary" if active else "secondary",
                         help="Current step" if active else None):
                pages[account] = title
                st.rerun()


def business_summary(current, edit_key=None):
    with st.container(border=True, key="cedar-business-summary"):
        st.markdown("**Business details**")
        if any(not current.get(field) for field in BUSINESS_FIELDS):
            st.warning("Required information is missing")
        for field, label in BUSINESS_FIELDS.items():
            if current.get(field):
                st.caption(label)
                st.text(current[field])
        if edit_key is not None:
            with st.popover("Edit business details", width="stretch"):
                with st.form(f"business-{edit_key}"):
                    values = {
                        field: st.text_input(
                            label, current.get(field, ""), max_chars=240,
                            help="Use YYYY-MM-DD." if field == "expiry_date" else None,
                        ).strip()
                        for field, label in BUSINESS_FIELDS.items()
                    }
                    if st.form_submit_button("Save business details", type="primary"):
                        if not all(values.values()):
                            st.error("Enter all four business details.")
                            return
                        try:
                            values["expiry_date"] = date.fromisoformat(values["expiry_date"]).isoformat()
                        except ValueError:
                            st.error("Enter the expiry date in YYYY-MM-DD format.")
                            return
                        st.session_state.setdefault("business_drafts", {})[edit_key] = values
                        st.rerun()


def submit_evidence(profile, case, rid, mode, pages):
    st.subheader("Verify your business")
    st.markdown(f'**{profile["requirement"]}**')
    if case:
        st.success("Document submitted")
        if st.button("View verification status", type="primary"):
            pages[(rid, mode)] = REVIEW_AND_ACTIVATE
            st.rerun()
        return
    st.write("Use a current document that shows your legal business name, registration number, "
             "registered address, and expiry date.")
    st.caption("Fictional documents only. PDF, PNG or JPEG, up to 12 MB.")
    uploaded = st.file_uploader("Document", type=["pdf", "png", "jpg", "jpeg"], key=f"upload-{rid}-{mode}")
    first, second = st.columns(2)
    submit_upload = first.button("Submit uploaded document", disabled=uploaded is None, type="primary")
    submit_seed = second.button("Submit included sample", key=f"sample-{rid}-{mode}")
    if not (submit_upload or submit_seed):
        return
    try:
        if submit_upload:
            doc = ingest(uploaded.name, uploaded.getvalue())
        elif rid == MANUAL_ID:
            doc = manual_demo_document()
        else:
            doc = ingest(profile["file"], documents_path(profile).read_bytes())
    except ValueError as exc:
        st.error(str(exc))
        return
    submitted = new_case(profile, doc)
    submitted["history"][-1]["action"] += f" · {doc.name}"
    if mode == "After AI":
        with st.status("Investigating the document", expanded=True) as status:
            def progress(name):
                st.write(f"{STAGE_NAMES[name]} completed")
            result = investigate(submitted["document"], submitted["profile"], POLICY, progress=progress)
            apply_result(submitted, result, POLICY)
            status.update(label="Verification analysis completed", state="complete")
    st.session_state.cases[(rid, mode)] = submitted
    pages[(rid, mode)] = REVIEW_AND_ACTIVATE
    st.session_state["risk_workflow"] = mode
    st.session_state["risk-workflow"] = mode
    st.session_state[f"review-case-{mode}"] = rid
    st.rerun()


def activation_review(case, rid, mode, pages):
    def go_home():
        pages[(rid, mode)] = DASHBOARD_HOME

    st.subheader("Review and activate")
    if case:
        merchant_status(case, mode)
        st.button("View in Risk Operations", on_click=open_review, args=(rid, mode))
    else:
        st.info("Submit a business document to start verification.")
    st.button("Go to home", type="primary", on_click=go_home)
    if not case and st.button("Submit a document"):
        pages[(rid, mode)] = VERIFY_BUSINESS
        st.rerun()


def dashboard_home(profile, case, enabled, pages, account):
    def show_setup():
        pages[account] = REVIEW_AND_ACTIVATE if case else VERIFY_BUSINESS

    merchant_dashboard(profile, case, account[1], enabled, show_setup)


def merchant():
    header = st.container()
    pages = st.session_state.setdefault("onboarding_pages", {})
    was_dashboard = pages.get(st.session_state.get("merchant_account")) == DASHBOARD_HOME
    with st.expander("Demo settings", expanded=not was_dashboard):
        toggle, selection = st.columns([1, 1.25])
        preferred = st.session_state.get("merchant_workflow", "After AI")
        mode = toggle.radio("Verification workflow", WORKFLOW_MODES, horizontal=True,
                            key="workflow", index=WORKFLOW_MODES.index(preferred))
        st.session_state["merchant_workflow"] = mode
        if mode == "Before AI":
            selection.markdown(f"**{MANUAL_SCENARIO}**")
            selection.caption("See how a quick review can miss warning signs and approve the business.")
            rid = MANUAL_ID
        else:
            options = list(SCENARIOS)
            label = selection.selectbox("Use case", options, key="demo-scenario",
                                        index=st.session_state.get("demo_scenario_index", 0))
            st.session_state["demo_scenario_index"] = options.index(label)
            rid, description = SCENARIOS[label]
            selection.caption(description)
    profile = MANUAL_REVIEW_PROFILE if rid == MANUAL_ID else PROFILES[rid]
    account = rid, mode
    st.session_state["merchant_account"] = account
    case = st.session_state.cases.get(account)
    default = REVIEW_AND_ACTIVATE if case else VERIFY_BUSINESS
    step = pages.get(account, default)
    current = case["profile"] if case else {**profile, **st.session_state.get("business_drafts", {}).get(account, {})}
    outcome = case["outcome"] if case else "pending"
    enabled = outcome in {"verified", "human_verified"}
    with header:
        st.title("Home" if step == DASHBOARD_HOME else "Accept payments", anchor=False)
        if step != DASHBOARD_HOME:
            st.caption("CedarPay onboarding · US verification")
    if step == DASHBOARD_HOME:
        dashboard_home(current, case, enabled, pages, account)
        return
    rail, form, summary = st.columns([1.05, 2.35, 1.25], gap="large", vertical_alignment="top")
    with rail:
        onboarding_rail(step, pages, account)
    with form:
        if step == VERIFY_BUSINESS:
            submit_evidence(current, case, rid, mode, pages)
        else:
            activation_review(case, rid, mode, pages)
    with summary:
        business_summary(current, edit_key=account if not case and rid != MANUAL_ID and step == VERIFY_BUSINESS else None)
        if case and any(not change["reversed"] for change in case["corrections"]):
            st.caption("CedarPay standardized the address format using the submitted document.")


def evidence_choices(result):
    choices = {}
    if result:
        for name, item in result["stages"].items():
            out = item.output
            if not out:
                continue
            if getattr(out, "evidence", None):
                choices[STAGE_NAMES[name]] = (out.evidence, None)
            if getattr(out, "heading_evidence", None):
                choices["Information extraction · Document heading"] = (
                    out.heading_evidence, getattr(out, "document_heading_translation", None))
            for field in getattr(out, "fields", []):
                if field.evidence:
                    choices[f"{STAGE_NAMES[name]} · {SOURCE_FIELDS.get(field.name, field.name)}"] = (
                        field.evidence, getattr(field, "translation", None))
                for index, alternative in enumerate(getattr(field, "alternatives", []), start=1):
                    choices[f"{SOURCE_FIELDS.get(field.name, field.name)} · Reading {index}"] = (
                        alternative.evidence, alternative.translation)
            integrity = getattr(out, "integrity", out)
            for index, signal in enumerate(getattr(integrity, "signals", []), start=1):
                if signal.evidence:
                    choices[f"Integrity finding {index}"] = (signal.evidence, None)
    return choices


def stage_display(name, item):
    responses = [exchange["response"] for exchange in item.exchanges if exchange.get("response")]
    models = ", ".join(dict.fromkeys(response["model"] for response in responses))
    efforts = ", ".join(dict.fromkeys(exchange["request"].get("reasoning", {}).get("effort", "model default")
                                     for exchange in item.exchanges))
    if item.tool_result.get("execution") == "deterministic":
        st.caption("Local policy rules · No OpenAI request")
    else:
        st.caption(" · ".join(part for part in (
            models or "No provider response", f"{efforts} reasoning" if efforts else "",
            f"{item.latency_ms / 1000:.1f} s", money(item.estimated_cost),
        ) if part))
    if item.output is None:
        st.warning(item.error or "No validated output was returned.")
        return
    out = item.output
    if name in {"identification", "classification"}:
        issuer = out.issuer or "Authority unconfirmed"
        st.text(redact(f'{out.kind.replace("_", " ").title()} · {issuer}'))
        st.text(redact(f'{out.verdict.title()} · {out.policy_id}'))
        if out.uncertainty:
            st.text(redact(out.uncertainty))
        if name == "identification" and item.tool_result:
            st.caption("Applied policy")
            st.json(redact(item.tool_result), expanded=False)
    elif name == "cedar_guard":
        assessment = out.visual_tampering
        st.markdown(f'**Visual assessment** · {assessment.risk_level.replace("_", " ").title()}')
        st.text(redact(assessment.rationale))
        for finding in assessment.signals:
            field = f" · {finding.affected_field}" if finding.affected_field else ""
            st.caption(redact(f"Page {finding.page_number}{field}"))
            st.text(redact(finding.signal))
            st.text(redact(finding.supporting_evidence))
    elif name in {"fraud_quality", "quality", "integrity"}:
        quality = out.quality if name == "fraud_quality" else out if name == "quality" else None
        integrity = out.integrity if name == "fraud_quality" else out if name == "integrity" else None
        if name == "fraud_quality":
            st.markdown(f"**Recommendation:** {out.recommendation.title()}")
        if quality:
            st.text(redact(f"Clarity {quality.blur}/5 · {quality.readability}"))
            for flag in quality.flags:
                st.text(redact(flag))
        if integrity:
            st.text(redact(f"Integrity: {integrity.concern.replace('_', ' ').title()}"))
            st.text(redact(integrity.rationale))
            for signal in integrity.signals:
                st.text(f'{signal.risk.title()} · {redact(signal.description)}')
        signals = item.tool_result
        if signals:
            provider = signals.get("third_party", {})
            font_analysis = signals.get("font_analysis", {})
            if provider:
                st.text(redact(f'{provider.get("source", "Risk provider")}: {provider.get("status", "unreported")}'))
            if font_analysis.get("status") == "measured":
                st.caption(f'{font_analysis.get("mixed_style_line_count", 0)} lines with mixed typography. '
                           "Inspect the source before interpreting a style variation.")
            st.caption("Metadata, typography and provider signals")
            st.json(redact(signals), expanded=False)
    elif name == "extraction":
        if getattr(out, "document_kind", None) and out.jurisdiction:
            st.caption(f'{out.document_kind.replace("_", " ").title()} · {out.language} · {out.jurisdiction}')
        if uncertainty := getattr(out, "classification_uncertainty", None):
            st.text(redact(uncertainty))
        st.dataframe([{"Field": SOURCE_FIELDS.get(f.name, f.name.replace("_", " ")), "Source value": mask(f.name, f.value),
                       "Normalized value": f.normalized,
                       "Status": f.certainty, "Page": f.evidence.page if f.evidence else None,
                       **({"Translation": redact(f.translation)} if f.translation else {})}
                      for f in out.fields], hide_index=True, width="stretch")
        if out.translation_uncertainty:
            st.text(redact(out.translation_uncertainty))
    elif name == "address_verification":
        st.text(redact(f"Lookup result: {out.status.replace('_', ' ').title()}"))
        if out.address:
            st.text(redact(out.address))
        st.text(redact(out.rationale))
    elif name == "decision":
        st.text(f"Verification outcome · {outcome_label(out.disposition)}")
        st.text(redact(out.rationale))
        if fraud_check := item.tool_result.get("fraud_check"):
            st.caption(f'CedarGuard policy action · {fraud_check.replace("_", " ").title()}')
    elif name in {"validation", "matching"}:
        st.dataframe([{"Field": BUSINESS_FIELDS.get(f.name, f.name.replace("_", " ")), "Result": f.state,
                       "Submitted": mask(f.name, f.submitted), "Observed": mask(f.name, f.observed)}
                      for f in out.fields], hide_index=True, width="stretch")
        if out.address_interpretation:
            st.text(redact(out.address_interpretation))
    if name in {"address_verification", "matching"} and item.tool_result:
        st.caption(f'{item.tool_result.get("source", "Address lookup")} · {item.tool_result.get("status", "Unreported")}')
        if item.tool_result.get("detail"):
            st.text(redact(item.tool_result["detail"]))


def request_details(stages):
    requests = {name: item.exchanges for name, item in stages.items() if item.exchanges}
    if not requests:
        return
    with st.expander("What was sent to OpenAI?"):
        name = st.selectbox("Agent request", list(requests), format_func=STAGE_NAMES.get)
        first = requests[name][0]["request"]
        st.caption(f'{first["model"]} · {first.get("reasoning", {}).get("effort", "model default")} reasoning')
        st.text(first["instructions"])
        pages = [part["source_page"] for part in first["input"] if isinstance(part, dict)
                 and part.get("type") == "input_image" and "source_page" in part]
        if pages:
            st.caption("Uploaded page images · " + ", ".join(map(str, pages)))
        st.caption("The request metadata below omits image bytes.")
        st.json([exchange["request"] for exchange in requests[name]], expanded=False)


def document_preview(doc, key, width="stretch"):
    page = (st.number_input("Source page", min_value=1, max_value=doc.pages, value=1,
                            key=f"page-{key}") if doc.pages > 1 else 1)
    try:
        st.image(doc.preview(page, 2), width=width)
    except (ValueError, RuntimeError):
        st.warning("The selected document page could not be rendered.")



def record_manual_submission(case, review, outcome):
    note = (f'Reviewer entered registration {review["recorded_registration_number"]} and '
            f'address {review["recorded_address"]}.')
    if review["omitted_checks"]:
        note += " Skipped " + ", ".join(review["omitted_checks"]).lower() + "."
    review_case(case, outcome, note)
    case["manual_review"] = review
    if outcome == "human_verified":
        st.session_state["onboarding_pages"][(MANUAL_ID, "Before AI")] = DASHBOARD_HOME
        st.session_state["manual_review_completed"] = True


def workbench():
    st.title("Risk Operations")
    preferred = st.session_state.get("risk_workflow", st.session_state.get("merchant_workflow", "After AI"))
    mode = st.radio("Review workflow", WORKFLOW_MODES, horizontal=True, key="risk-workflow",
                    index=WORKFLOW_MODES.index(preferred))
    st.session_state["risk_workflow"] = mode
    available = {rid: case for (rid, case_mode), case in st.session_state.cases.items() if case_mode == mode}
    if not available:
        st.info(f"Submit a document in {mode} from Merchant onboarding to review it here.")
        return
    needs_review = sum(case["outcome"] in {"pending", "review", "more_evidence", "error"}
                       for case in available.values())
    open_audits = sum(case["audit"] == "Selected for audit" for case in available.values())
    st.caption(f"{len(available)} submitted · {needs_review} awaiting review or evidence · {open_audits} open audits")
    rid = st.selectbox("Business", list(available), key=f"review-case-{mode}",
                       format_func=lambda account: available[account]["profile"]["legal_name"])
    case = available[rid]
    if mode == "Before AI":
        manual_review(
            case, preview=document_preview,
            approve=lambda review: record_manual_submission(case, review, "human_verified"),
            refer=lambda review: record_manual_submission(case, review, "review"),
        )
        return
    result = case["decision"]
    doc = case["document"]
    findings = evidence_choices(result)
    left, right = st.columns([1, 1.07], gap="large")
    with left:
        st.subheader(case["profile"]["legal_name"])
        version = result.get("policy_version", POLICY["version"]) if result else POLICY["version"]
        st.caption(f'{case["profile"]["requirement"]} · {version} · {case["audit"]}')
        st.metric("Current disposition", outcome_label(case["outcome"]))
        if result:
            if result["outcome"] != case["outcome"]:
                st.caption(f'Original automated disposition · {outcome_label(result["outcome"])}')
            st.write(result["reason"])
            st.caption(f'{result["latency_ms"] / 1000:.1f} s end to end · {money(result["estimated_cost"])}')
            complete = sum(stage.output is not None for stage in result["stages"].values())
            lookup_ran = "address_verification" in result["stages"]
            expected = len(STAGES) if lookup_ran else len(STAGES) - 1
            st.progress(min(complete / expected, 1.0), text=f"{complete}/{expected} structured findings available")
            if not lookup_ran:
                st.caption("Address lookup skipped. A complete document, missing required address, and supported business identity are required.")
            for name in STAGES:
                if name not in result["stages"]:
                    continue
                with st.expander(STAGE_NAMES[name], expanded=name in {"identification", "classification", "validation", "matching", "decision"}):
                    stage_display(name, result["stages"][name])
            request_details(result["stages"])
            with st.expander("What information was received from OpenAI?"):
                for name, item in result["stages"].items():
                    if item.exchanges:
                        st.markdown(f"**{STAGE_NAMES[name]}**")
                        st.json([exchange.get("response") for exchange in item.exchanges], expanded=False)
        st.subheader("Human review & audit")
        if case["outcome"] == "verified" and case["audit"] == "Not selected":
            if st.button("Select this decision for demo audit"):
                case["audit"] = "Selected for audit"
                record_event(case, "Risk Operations", "Selected for audit by explicit demo action.")
                st.rerun()
        if case["outcome"] in {"review", "more_evidence", "error", "resubmit", "rejected"} or case["audit"] == "Selected for audit":
            with st.form(f"human-{rid}"):
                outcome = st.selectbox("Disposition", ["review", "resubmit", "human_verified"],
                                       format_func=OUTCOMES.get)
                rationale = st.text_input("Reviewer rationale", max_chars=350)
                submitted = st.form_submit_button("Record reviewer decision")
                if submitted:
                    try:
                        review_case(case, outcome, rationale)
                    except ValueError as exc:
                        st.warning(str(exc))
                    else:
                        st.rerun()
        if case["corrections"]:
            st.dataframe(case["corrections"], hide_index=True, width="stretch")
            if any(not item["reversed"] for item in case["corrections"]) and st.button("Reverse standardization"):
                reverse_corrections(case)
                case["outcome"] = "review"
                record_event(case, "Risk Operations", "Returned to review after record restoration.")
                st.rerun()
        st.subheader("Action history")
        st.dataframe(case["history"], hide_index=True, width="stretch")
    with right:
        st.subheader("Source document")
        st.text(doc.name)
        if doc.pages == len(doc.selected):
            st.caption(f"Full document analyzed · {doc.pages} page(s)")
        else:
            st.caption(f"Analyzed {len(doc.selected)} of {doc.pages} pages · {', '.join(map(str, doc.selected))}")
        document_preview(doc, f"{rid}-{hash(doc.data)}")
        st.caption("Open the preview fullscreen to inspect small text.")
        if findings:
            with st.expander("Source excerpts and translations"):
                for label, (ref, translation) in findings.items():
                    st.write(label)
                    if ref.page not in doc.selected:
                        st.caption(f"Page {ref.page} · Outside the pages analyzed")
                    elif not valid_evidence(ref, doc, require_text=True):
                        st.caption(f"Page {ref.page} · Excerpt unconfirmed")
                    else:
                        st.caption(f"Page {ref.page} · Original excerpt")
                    st.text(redact(ref.snippet))
                    if translation:
                        st.caption("English translation")
                        st.text(redact(translation))


def stage_run_rows(report):
    rules = report.get("deterministic_stages", [])
    stages = dict.fromkeys([*STAGE_NAMES, *report["models"], *rules])
    for name in stages:
        if name not in report["models"] and name not in rules:
            continue
        samples = [row["stages"][name] for row in report["rows"] if name in row["stages"]]
        costs = [sample["estimated_cost"] for sample in samples if sample["estimated_cost"] is not None]
        versions = {
            exchange["response"]["model"] for sample in samples for exchange in sample["exchanges"]
            if exchange.get("response")
        }
        yield {
            "Stage": STAGE_NAMES.get(name, name),
            "Model or rule": "Local policy rules" if name in rules else
            ", ".join(sorted(versions)) or report["models"].get(name, "—"),
            "Reasoning": "—" if name in rules else report.get("reasoning", {}).get(name, "Unrecorded"),
            "Cases attempted": f'{len(samples)}/{len(report["rows"])}',
            "Structured outputs": f'{sum(sample["output"] is not None for sample in samples)}/{len(samples)}' if samples else "—",
            "Median s · attempted": round(median(sample["latency_ms"] for sample in samples) / 1000, 3) if samples else None,
            "Mean estimated cost": money(sum(costs) / len(costs) if costs else None),
            "Priced stages": f"{len(costs)}/{len(samples)}",
        }


RESULT_METRICS = {
    "Expected outcomes matched": (
        "Final · correct disposition",
        "A case matches when the final decision is the same as the expected decision.",
    ),
    "Incorrect approvals": (
        "Final · false acceptance",
        "Approvals among cases expected to stay unverified.",
    ),
    "Incorrect rejections": (
        "Final · false rejection",
        "Rejections or replacement requests among cases expected to be approved. Manual review is counted separately.",
    ),
}


def case_results(report, alternate):
    ids = {row["id"]: row for row in report["rows"]}
    different = {row["id"]: row for row in alternate["rows"]} if alternate else {}
    filter_ = st.radio("Cases to show", ["All cases", "Outcome differences", "Review or more evidence"],
                      horizontal=True, key="workflow-case-filter")
    if filter_ == "Outcome differences":
        ids = {rid: row for rid, row in ids.items()
               if row["actual"] != row["expected"]["outcome"]
               or (alternate and different[rid]["actual"] != row["expected"]["outcome"])}
    elif filter_ == "Review or more evidence":
        ids = {rid: row for rid, row in ids.items() if row["actual"] in {"review", "more_evidence"}
               or (alternate and different[rid]["actual"] in {"review", "more_evidence"})}
    if not ids:
        st.info("No cases match this filter.")
        return
    st.dataframe([{"Case": rid, "Scenario": row["case_type"],
                   "Expected": outcome_label(row["expected"]["outcome"]), "Final outcome": outcome_label(row["actual"]),
                   **({"Comparison outcome": outcome_label(different[rid]["actual"])} if alternate else {})}
                  for rid, row in ids.items()],
                 hide_index=True, width="stretch")
    rid = st.selectbox("Inspect a case", list(ids),
                      format_func=lambda key: f'{key} · {ids[key]["case_type"]}', key="workflow-case")
    row = ids[rid]
    st.caption(f'Expected outcome · {outcome_label(row["expected"]["outcome"])}')
    views = st.columns(2) if alternate else [st.container(border=True)]
    for view, selected_row, title in zip(views, (row, different.get(rid)), ("Selected run", "Comparison run")):
        with view:
            recommendation = selected_row["stages"].get("decision", {}).get("output") or {}
            verdict = recommendation.get("disposition")
            st.markdown(f'**{title} · {outcome_label(selected_row["actual"])}**')
            st.write(selected_row["reason"])
            eligibility = selected_row["stages"].get("identification", {})
            if eligibility.get("execution") == "deterministic" and eligibility.get("output"):
                check = eligibility["output"]
                authority = check["issuer"] or "Authority unconfirmed"
                st.caption(f'Local document eligibility · {check["verdict"].title()} · {authority}')
            if verdict and "decision" not in (report if title == "Selected run" else alternate).get("deterministic_stages", []):
                st.caption(f'Agent recommendation · {outcome_label(verdict)}')
                if recommendation.get("rationale"):
                    st.text(recommendation["rationale"])
    if st.checkbox("Show stage evidence and reference labels", key="workflow-show-evidence"):
        rules = report.get("deterministic_stages", [])
        stages = [name for name in STAGE_NAMES if name in report["models"] or name in rules]
        name = st.selectbox("Stage output", stages, index=stages.index("decision") if "decision" in stages else 0,
                           format_func=lambda stage: STAGE_NAMES.get(stage, stage), key="workflow-agent")
        if alternate:
            base, comparison = st.columns(2)
            with base:
                case_stage(row, name, "Selected run")
            with comparison:
                case_stage(different[rid], name, "Comparison run")
        else:
            case_stage(row, name, "Local policy rules" if name in rules else report["models"].get(name, name))
        st.markdown("**Synthetic reference labels**")
        st.json(row["expected"], expanded=False)


def workflow_run_label(report, setup):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    recorded = datetime.fromisoformat(report["timestamp"]).astimezone(ZoneInfo("Asia/Singapore"))
    case_count = len(report["rows"])
    return f"{setup} · {case_count} {'sample' if case_count == 1 else 'samples'} · {recorded:%d %b %Y %H:%M:%S} SGT"


def baseline_settings():
    return dict.fromkeys(MODEL_STAGES, BASELINE_MODEL), dict.fromkeys(MODEL_STAGES, BASELINE_REASONING)


def comparable_runs(report, alternate):
    return (all(report.get(key) == alternate.get(key) for key in
                ("policy_version", "address_mode", "report_schema", "corpus_sha256", "workflow_sha256"))
            and {row["id"] for row in report["rows"]} == {row["id"] for row in alternate["rows"]})


def workflow_methodology():
    with st.expander("Scoring Methodology and Rationale"):
        st.markdown(
            "#### Accuracy\n"
            "Compare the enforced disposition with the golden decision for every workflow case. "
            "False acceptance uses expected non-approvals as the denominator. False rejection uses expected approvals. "
            "The recorded runs use CedarPay synthetic golden cases and simulated providers. "
            "[Golden case source](https://github.com/Vighnesh90/cedarpay-kyb/blob/main/kyb/data/golden.json)\n\n"
            "#### Latency and cost\n"
            "Workflow timing covers parallel stages, conditional lookup, local policy, and any evaluation retries. "
            "Use terminal latency and the sum of priced model exchanges, including timed waits and billable retries. "
            "A run with missing usage has incomplete cost coverage.\n\n"
            "#### Evaluation retry policy\n"
            f"{RETRY_POLICY} Grade recovered answers normally and record terminal service failures separately from wrong answers.\n\n"
            "#### Comparison and selection\n"
            "Compare saved runs with matching case IDs, policy, report schema, corpus, workflow revision, "
            "and provider mode. These workflow reports show measured outcomes, timings, and cost. "
            "The agent matrices provide the 80/10/10 scores for isolated model selection."
        )


def workflow_runs(reports, digests, historical_matrix_report):
    if not reports:
        st.info("No results yet. Open Run a test to evaluate a sample document.")
        with st.expander("Underlying Measurements"):
            st.caption("Measurements appear after a recorded run.")
        workflow_methodology()
        with st.expander("Agent Details"):
            st.caption("Case details appear after a recorded run.")
        with st.expander("Request and Response Traces"):
            st.caption("No workflow traces are recorded.")
        return
    configured, baseline = routing_settings(), baseline_settings()

    def setup_name(report):
        recorded = report["models"], report.get("reasoning", {})
        if recorded == configured:
            return "CedarPay setup"
        if recorded == baseline:
            return "GPT-5.4 baseline"
        recorded_models = ", ".join(dict.fromkeys(report["models"].values()))
        return report.get("routing_label") or recorded_models or "Recorded setup"

    workflow = workflow_fingerprint()
    current = [idx for idx, report in enumerate(reports)
               if report["policy_version"] == POLICY["version"] and report.get("workflow_sha256") == workflow
               and report_matches_documents(report, digests)]
    current.sort(key=lambda idx: (len(reports[idx]["rows"]), setup_name(reports[idx]) == "CedarPay setup"),
                 reverse=True)
    matrix = st.container()
    summary = st.container()
    measurements = st.expander("Underlying Measurements")
    workflow_methodology()
    details = st.expander("Agent Details")
    with details:
        historical = [idx for idx in range(len(reports)) if idx not in current]
        historical.sort(key=lambda idx: (len(reports[idx]["rows"]), setup_name(reports[idx]) == "CedarPay setup"),
                        reverse=True)
        show_all = bool(historical) and (not current or st.checkbox("Include previous revisions"))
        choices = [*current, *historical] if show_all else current
        labels = {idx: workflow_run_label(reports[idx], setup_name(reports[idx])) for idx in choices}
        picked = st.selectbox("Recorded run", choices, format_func=labels.__getitem__, key="workflow-run")
        report = reports[picked]
        comparable = [idx for idx in choices if idx != picked and comparable_runs(report, reports[idx])]
        alternate = None
        if comparable:
            preferred = "GPT-5.4 baseline" if setup_name(report) == "CedarPay setup" else "CedarPay setup"
            suggested = next((i for i, idx in enumerate(comparable, start=1) if setup_name(reports[idx]) == preferred), 0)
            other = st.selectbox("Compare with", [None, *comparable], index=suggested,
                                 format_func=lambda idx: "No comparison" if idx is None else labels[idx],
                                 key="workflow-comparison")
            if other is not None:
                alternate = reports[other]
    with summary:
        st.subheader(setup_name(report))
        st.caption(labels[picked].removeprefix(f"{setup_name(report)} · "))
        if picked not in current:
            st.info("Historical run on fictional documents with simulated providers.")
        for col, (label, (key, help_text)) in zip(st.columns(3), RESULT_METRICS.items()):
            _, checks = report["metrics"].get(key, [0, 0])
            help_text = (f'{help_text} Synthetic CedarPay golden cases · {len(report["rows"])} documents, '
                         f'{checks} reference checks. [Answer key](https://github.com/Vighnesh90/cedarpay-kyb/blob/main/kyb/data/golden.json)')
            col.metric(label, count_for(report, key).replace("/", " of "), help=help_text)
        duration = seconds(report["median_latency_ms"])
        timing = f"{duration:g} s per case (median)" if duration is not None else "Duration unavailable"
        coverage = " in known charges with incomplete usage" if report.get("complete_cost_estimate") is False else ""
        st.caption(f'{timing} · {money(report["total_estimated_cost"])} estimated model cost{coverage}')
    with matrix:
        st.dataframe([{
            "Setup": setup_name(run),
            **{label: count_for(run, key) for label, (key, _) in RESULT_METRICS.items()},
            "Median time (s)": seconds(run["median_latency_ms"]),
            "Model cost": money(run["total_estimated_cost"]),
        } for run in (report, alternate) if run is not None], hide_index=True, width="stretch")
    with details:
        case_results(report, alternate)
        if historical_matrix_report:
            with st.expander("Earlier decision model comparison"):
                historical_agent_results("Historical decision recommendation", "decision",
                                         historical_matrix_report, details=False)
    with measurements:
        reliability = report.get("evaluation_reliability", {})
        if reliability:
            st.dataframe([
                {"Scope": label, **reliability_cells(values),
                 "Usable-response P50 (s)": values.get("success_p50_seconds"),
                 "Usable-response P90 (s)": values.get("success_p90_seconds"),
                 "Failure P50 (s)": values.get("failure_p50_seconds"),
                 "Failure P90 (s)": values.get("failure_p90_seconds")}
                for label, values in [("End-to-end workflow", reliability.get("workflow", {})),
                                      *((STAGE_NAMES.get(stage, stage), values)
                                        for stage, values in reliability.get("stages", {}).items())]
            ], column_config=reliability_columns(
                "Synthetic CedarPay golden cases. Correct usable responses divided by gradable responses. "
                "[Golden case source](https://github.com/Vighnesh90/cedarpay-kyb/blob/main/kyb/data/golden.json)"
            ), hide_index=True, width="stretch")
        metrics = sorted(report["metrics"].keys() | alternate["metrics"].keys()) if alternate else report["metrics"]
        golden = "[CedarPay synthetic golden cases](https://github.com/Vighnesh90/cedarpay-kyb/blob/main/kyb/data/golden.json)"
        st.dataframe([{"Metric": name, "Selected run": count_for(report, name),
                       **({"Comparison run": count_for(alternate, name)} if alternate else {})}
                      for name in metrics],
                     column_config={"Selected run": st.column_config.TextColumn(
                         help=f'{golden} · {len(report["rows"])} synthetic documents. Each cell shows '
                              "the count meeting the listed metric over all applicable checks."),
                         **({"Comparison run": st.column_config.TextColumn(
                             help=f'{golden} · {len(alternate["rows"])} synthetic documents. Each cell shows '
                                  "the count meeting the listed metric over all applicable checks."
                         )} if alternate else {})},
                     hide_index=True, width="stretch")
        st.dataframe(list(stage_run_rows(report)), hide_index=True, width="stretch")
        if alternate:
            st.write("**Comparison stage performance**")
            st.dataframe(list(stage_run_rows(alternate)), hide_index=True, width="stretch")
        st.caption("Stage latency covers attempted stages. Average cost covers priced attempts.")

    with st.expander("Request and Response Traces"):
        available = {"Selected run": report}
        if alternate:
            available["Comparison run"] = alternate
        run = st.selectbox("Trace run", available, key="workflow-trace-run")
        cases = {row["id"]: row for row in available[run]["rows"]}
        case = st.selectbox("Trace case", cases, key="workflow-trace-case")
        if case:
            exchanges = {STAGE_NAMES.get(name, name): stage["exchanges"]
                         for name, stage in cases[case]["stages"].items() if stage.get("exchanges")}
            if exchanges:
                st.json(exchanges, expanded=False)
            else:
                st.caption("This case has no recorded API exchanges.")


def count_for(report, name):
    count = report["metrics"].get(name)
    return f"{count[0]}/{count[1]}" if count is not None else "—"


def case_stage(row, name, label):
    st.markdown(f"**{label}**")
    item = row["stages"].get(name)
    if item is None:
        st.caption("No output recorded for this agent.")
        return
    st.caption(f'{item["latency_ms"] / 1000:.1f} s · {money(item["estimated_cost"])}')
    if item.get("error"):
        st.warning(item["error"])
    if item.get("output"):
        st.json(item["output"], expanded=False)


def seconds(milliseconds):
    return round(milliseconds / 1000, 3) if milliseconds is not None else None


def historical_matrix():
    paths = sorted(MATRIX_RUNS.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
    path = paths[0] if paths else ARCHIVED_EVALUATIONS / "agent-matrix.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def live_lab_controls(labels):
    if message := st.session_state.get("eval_test_result"):
        st.success(message)
    documents, setup = st.columns(2)
    scope = documents.selectbox("Documents to test", ["One sample", "Choose several", "All samples"])
    setup_name = setup.selectbox("Setup", ["CedarPay setup", "GPT-5.4 baseline", "Compare both",
                                          "Custom model comparison"], key="evaluation-test-setup")

    def sample_name(rid):
        return f'{rid} · {labels[rid]["case_type"]}'

    if scope == "One sample":
        chosen = [st.selectbox("Sample to test", list(labels), format_func=sample_name)]
    elif scope == "Choose several":
        chosen = st.multiselect("Samples to test", list(labels), format_func=sample_name)
    else:
        chosen = list(labels)

    models, efforts = routing_settings()
    configurations = [("CedarPay setup", models, efforts)]
    ready = bool(chosen)
    if setup_name in {"GPT-5.4 baseline", "Compare both"}:
        baseline = ("GPT-5.4 baseline", *baseline_settings())
        configurations = [baseline] if setup_name == "GPT-5.4 baseline" else [*configurations, baseline]
    elif setup_name == "Custom model comparison":
        stage_column, model_column = st.columns(2)
        vary_all = "All OpenAI stages"
        stage = stage_column.selectbox("Model stage to vary", [vary_all, *MODEL_STAGES],
                                       format_func=lambda name: STAGE_NAMES.get(name, name))
        model = model_column.text_input("Comparison model", value=BASELINE_MODEL).strip()
        comparison = dict.fromkeys(models, model) if stage == vary_all else {**models, stage: model}
        configurations.append(("Custom model comparison", comparison, efforts))
        ready = ready and bool(model)

    st.caption("Runs use live OpenAI requests on fictional samples. Address lookup responses are simulated.")
    if not st.button("Run test", type="primary", disabled=not ready):
        return
    if not os.getenv("OPENAI_API_KEY"):
        st.error("Set OPENAI_API_KEY to run live inference.")
        return
    with st.status("Running test", expanded=False) as status:
        outcomes = []
        for label, config, effort_config in configurations:
            report = run(chosen, config, lambda row: st.write(f'{row["id"]} · {row["actual"]}'),
                         efforts=effort_config)
            report["routing_label"] = label
            save(report)
            outcomes.append(f'{label} matched {count_for(report, "Final · correct disposition")} expected outcomes.')
        status.update(label="Test complete", state="complete")
    st.session_state["eval_test_result"] = " ".join([*outcomes, "Find this test in Results under Choose a run."])
    st.rerun()


def sample_documents(labels):
    options = list(labels)
    rid = st.selectbox("Sample document", options, index=options.index("CP-K126") if "CP-K126" in options else 0,
                       format_func=lambda key: f'{key} · {labels[key]["case_type"]}', key="sample-document")
    label = labels[rid]
    profile = PROFILES[rid]
    file = documents_path(profile)
    source = file.read_bytes()
    doc = ingest(file.name, source)
    preview, notes = st.columns([1.15, 1], gap="large")
    with preview:
        document_preview(doc, f"fixture-{rid}", width=490)
    with notes:
        st.subheader(label["case_type"])
        st.write(f'Expected outcome · {outcome_label(label["outcome"])}')
        st.caption("Fictional sample used for live model evaluations.")
        st.download_button("Download source document", source, file_name=file.name,
                           mime="application/pdf" if file.suffix == ".pdf" else f"image/{file.suffix[1:]}")
    with st.expander("Golden cases and provenance"):
        st.caption("Hand-authored synthetic reference labels. No expert adjudication or public benchmark results.")
        st.dataframe([{"Case": rid, "Scenario": item["case_type"], "Expected outcome": outcome_label(item["outcome"])}
                      for rid, item in labels.items()], hide_index=True, width="stretch")


def lab():
    st.title("Evaluation Lab")
    labels = read_json("golden")
    digests = document_digests()
    results, samples, live = st.tabs(["Results", "Sample documents", "Run a test"])
    with results:
        historical = historical_matrix()
        phase1_results(latest_report(), historical)
        guard_results(latest_report(PHASE2_RUNS), historical)
        for stage in ("validation", "address_verification"):
            historical_agent_results(STAGE_NAMES[stage], stage, historical)
        reports = saved_reports()
        status = "Recorded workflow results" if reports else "Evaluation results pending"
        concerns = []
        if reports:
            latest = reports[0]
            metrics = latest["metrics"]
            for metric, label in (("Final · false acceptance", "false approvals"),
                                  ("Final · false rejection", "false rejections")):
                if count := metrics.get(metric, (0, 0))[0]:
                    concerns.append(f"{count} {label}")
            reliability = latest.get("evaluation_reliability", {}).get("workflow", {})
            if failures := reliability.get("service_failures"):
                concerns.append(f"{failures} service failure(s)")
        concern = f"Latest recorded run · {', '.join(concerns)}" if concerns else ""
        with result_section("End-to-End Evaluation — Workflow outcomes", status=status, concern=concern):
            workflow_runs(reports, digests, historical)
    with samples:
        sample_documents(labels)
    with live:
        live_lab_controls(labels)


def main():
    st.set_page_config(page_title="CedarPay | KYB Intelligence", layout="wide")
    settings()
    st.html(CSS)
    if "cases" not in st.session_state:
        st.session_state.cases = {}
    if st.session_state.pop("manual_review_completed", False):
        st.session_state["workspace"] = "Merchant onboarding"
        st.session_state["merchant_workflow"] = "Before AI"
        st.session_state["workflow"] = "Before AI"
    with st.sidebar:
        st.header("CedarPay")
        st.caption("KYB Intelligence")
        view = st.radio("Workspace", ["Merchant onboarding", "Risk Operations", "Evaluation lab", "Business impact"],
                        label_visibility="collapsed", key="workspace")
        st.divider()
        st.caption(f'US POLICY · {POLICY["version"]}')
        st.caption("Fictional demo workspace")
    if view == "Merchant onboarding":
        merchant()
    elif view == "Risk Operations":
        workbench()
    elif view == "Evaluation lab":
        lab()
    else:
        digests = document_digests()
        reports = [report for report in saved_reports() if report_matches_documents(report, digests)]
        impact(reports, POLICY["version"], workflow_fingerprint())


if __name__ == "__main__":
    main()
