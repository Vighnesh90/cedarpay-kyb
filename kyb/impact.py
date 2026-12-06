"""Editable financial scenarios. All financial inputs are assumptions."""
import streamlit as st


def impact(reports, policy_version, workflow):
    st.title("Business impact")
    st.caption("Fictional rollout scenarios · USD · Annual values unless stated")
    scope = st.radio("Projection", ["United States", "Global"], horizontal=True, key="impact-scope")
    projection = st.container(border=True)
    measured = [r for r in reports if r["rows"] and r["policy_version"] == policy_version
                and r.get("workflow_sha256") == workflow]
    if measured:
        latest = max(measured, key=lambda report: (len(report["rows"]), report["timestamp"]))
        metrics = latest["metrics"]
        with st.container(border=True):
            st.subheader("Measured on synthetic evaluations")
            st.caption(f'{len(latest["rows"])} cases · {policy_version} · {latest["address_mode"]}')
            cols = st.columns(5)
            for col, label, key in zip(cols[:3], ["False acceptance", "False rejection", "Review or more evidence"],
                                       ["Final · false acceptance", "Final · false rejection",
                                        "Final · review or additional evidence"]):
                n, d = metrics.get(key, (0, 0))
                col.metric(label, f"{n}/{d}" if d else "Unmeasured")
            cols[3].metric("Median latency", f'{latest["median_latency_ms"] / 1000:.1f} s')
            failed, attempted = metrics.get("Final · unavailable", (0, 0))
            cols[4].metric("Available decisions", f"{attempted-failed}/{attempted}" if attempted else "Unmeasured")
            st.caption("The largest recorded run for the active policy is shown. Use the Evaluation Lab to inspect its cases and compare models.")
    else:
        st.info("Evaluation metrics will appear here after a live run with the active policy.")
    with st.expander("Edit scenario assumptions"):
        a, b, c = st.columns(3)
        us = a.number_input("US verifications per week", min_value=0, value=20_000, step=1_000)
        international = b.number_input("Non-US verifications per week", min_value=0, value=30_000, step=1_000,
                                       disabled=scope != "Global")
        markets = c.number_input("Markets in rollout scope", min_value=1, max_value=100, value=100,
                                 disabled=scope != "Global")
        manual = a.slider("US baseline manual review share", 0, 100, 50) / 100
        non_us_manual = b.slider("Non-US baseline manual review share", 0, 100, 50, disabled=scope != "Global") / 100
        us_eligible = a.slider("US automation eligibility", 0, 100, 90) / 100
        intl_eligible = b.slider("Non-US automation eligibility", 0, 100, 60, disabled=scope != "Global") / 100
        adoption = c.slider("Rollout adoption", 0, 100, 100) / 100
        minutes = a.number_input("Active analyst minutes per review", min_value=0.0, value=12.0)
        wages = b.number_input("US loaded hourly cost", min_value=0.0, value=42.0)
        intl_wages = c.number_input("Non-US loaded hourly cost", min_value=0.0, value=28.0, disabled=scope != "Global")
        weeks = a.number_input("Operating weeks", min_value=1, max_value=53, value=50)
        realized = b.slider("Share of capacity realized as savings", 0, 100, 60) / 100
        audit = c.slider("Post-decision audit sample", 0, 100, 1) / 100
        inference = a.number_input("Model cost per processed case", min_value=0.0, value=0.025, format="%.4f")
        tools = b.number_input("Tool cost per processed case", min_value=0.0, value=0.010, format="%.4f")
        infra = c.number_input("Annual storage and infrastructure", min_value=0.0, value=12000.0)
        audit_cost = a.number_input("Cost per audit", min_value=0.0, value=8.0)
        escalation = b.number_input("Incremental cost per escalated case", min_value=0.0, value=1.0)
        activation = c.slider("Automated merchants who activate", 0, 100, 65) / 100
        early_volume = a.number_input("Early payment volume per activated merchant", min_value=0.0, value=120.0)
        fee = b.number_input("Effective processing revenue rate (%)", min_value=0.0, max_value=100.0, value=0.6) / 100
        fraud_losses = c.number_input("Baseline annual fraud losses", min_value=0.0, value=0.0)
        fraud_delta = a.slider("Hypothetical fraud-loss reduction (%)", -100, 100, 0) / 100
        incremental = b.slider("Incremental activation share (%)", 0, 100, 0) / 100
        lifetime_volume = c.number_input("Annual payment volume per incremental activation", min_value=0.0, value=5000.0)
    us_manual = us * manual
    non_us = international * non_us_manual if scope == "Global" else 0
    us_avoided = us_manual * us_eligible * adoption
    intl_avoided = non_us * intl_eligible * adoption
    avoided = us_avoided + intl_avoided
    baseline = us_manual + non_us
    routed = baseline * adoption
    hours = avoided * minutes * weeks / 60
    gross = minutes * weeks / 60 * (us_avoided * wages + intl_avoided * intl_wages)
    audits = avoided * audit
    model_and_tool_cost = weeks * routed * (inference + tools)
    audit_and_escalation_cost = weeks * (audits * audit_cost + (routed - avoided) * escalation)
    spent = model_and_tool_cost + audit_and_escalation_cost + infra
    with projection:
        st.subheader(f"{scope} rollout scenario")
        c1, c2, c3 = st.columns(3)
        c1.metric("Routine reviews avoided per week", f"{avoided:,.0f}",
                  f"{avoided / baseline:.0%} modeled" if baseline else None)
        c2.metric("Routine reviews remaining per week", f"{baseline - avoided:,.0f}")
        c3.metric("Eligible turnaround target", "≈ 1 min", "from ≈ 24 h elapsed")
        st.caption(f"{baseline:,.0f} baseline manual reviews and {audits:,.0f} modeled post-decision audits per week. "
                   f"{hours:,.0f} annual analyst hours freed before audits.")
        st.table([
            {"Annual scenario output": title, "USD": f"${amount:,.0f}"} for title, amount in (
                ("Gross labor capacity", gross), ("Potential realized labor savings", gross * realized),
                ("Model and tool costs", model_and_tool_cost), ("Audit and escalation costs", audit_and_escalation_cost),
                ("Storage and infrastructure", infra), ("Net modeled operating benefit", gross * realized - spent),
                ("Processing revenue brought forward", avoided * weeks * activation * early_volume * fee),
                ("Possible incremental processing revenue", avoided * weeks * incremental * lifetime_volume * fee),
                ("Hypothetical fraud-loss reduction", fraud_losses * fraud_delta),
            )
        ])
        st.caption("Revenue timing, incremental activation and fraud effects are separate from modeled operating benefit.")
        if scope == "Global":
            st.info(f"This projection spans up to {markets} markets. Local policy approval determines rollout.")
