"""Merchant Home for the new-account payment simulation."""

from datetime import datetime, timedelta
from html import escape
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import streamlit as st


DASHBOARD_TZ = ZoneInfo("Asia/Singapore")
PERIODS = {"Last 7 days": 7, "Last 30 days": 30}
VERIFICATION_STATUS = {
    "pending": "Under review",
    "review": "Under review",
    "more_evidence": "More evidence needed",
    "resubmit": "Replacement requested",
    "rejected": "Verification declined",
    "error": "Verification unavailable",
    "verified": "Verified",
    "human_verified": "Verified",
}

STYLES = """
<style>
.cedar-merchant-header {
    border-radius: 18px;
    padding: 1.5rem 1.8rem;
    background: linear-gradient(112deg, #112f28 0%, #19483b 72%, #205849 100%);
    border: 1px solid #23473c;
    color: #f4f9f5;
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 1rem;
    flex-wrap: wrap;
}
.cedar-merchant-header p {margin: 0 0 .35rem; color: #c2dfd1; font-size: .86rem;}
.cedar-merchant-header h2 {margin: 0; padding: 0; color: #f4f9f5; letter-spacing: -.04em;
    font-size: clamp(1.25rem, 3vw, 2.15rem); overflow-wrap: anywhere;}
.cedar-merchant-header .cedar-merchant-region {margin: 0; white-space: nowrap;}
.st-key-cedar-dash-actions {background: #fffaf0; border-color: #e7d7b4;}
.st-key-cedar-dash-approved {background: #f2f8f3; border-color: #d6e5da;}
.st-key-cedar-dash-activity, .st-key-cedar-dash-readiness {
    background: #fcfefc;
    border-color: #dce8e0;
}
.st-key-cedar-dash-activity [data-testid="stMetric"],
.st-key-cedar-dash-readiness [data-testid="stMetric"] {
    background: #f4f8f5;
    border-color: #e3ede5;
    padding: .65rem .85rem;
}
@media (max-width: 650px) {
    .cedar-merchant-header {padding: 1rem;}
}
</style>
"""


def payment_activity(days):
    today = datetime.now(DASHBOARD_TZ).date()
    points = [{"day": (today - timedelta(days=days - 1 - index)).isoformat(), "volume": 0}
              for index in range(days)]
    chart = alt.Chart(alt.Data(values=points)).mark_line(color="#217a5a", strokeWidth=2.5, point=False).encode(
        x=alt.X("day:T", title=None, axis=alt.Axis(format="%b %d", tickCount=5, grid=False,
                                                  labelColor="#526860", domainColor="#d7e4dc")),
        y=alt.Y("volume:Q", title=None, scale=alt.Scale(domain=[-.06, 1], nice=False),
                axis=alt.Axis(values=[0], format="$.2f", grid=True, gridColor="#e3eee7",
                              domain=False, labelColor="#526860")),
        tooltip=[alt.Tooltip("day:T", title="Date", format="%b %d"),
                 alt.Tooltip("volume:Q", title="Gross payment volume", format="$.2f")],
    ).properties(height=180).configure_view(stroke=None)
    st.altair_chart(chart, width="stretch", theme=None)


def account_activity(case):
    rows = []
    for event in (case["history"] if case else ()):
        status = event["action"].partition(" · ")[0]
        if event["actor"] == "Merchant":
            activity, detail = "Verification document submitted", "Received"
        elif event["actor"] in {"Policy engine", "Risk Operations"} and status in VERIFICATION_STATUS:
            activity, detail = "Business verification updated", VERIFICATION_STATUS[status]
        else:
            continue
        when = datetime.fromisoformat(event["time"]).astimezone(DASHBOARD_TZ)
        rows.append({"Activity": activity, "Status": detail, "Time (SGT)": when.strftime("%d %b %Y, %H:%M")})
    if rows:
        st.dataframe(rows[::-1], hide_index=True, width="stretch")
    else:
        st.info("Verification updates will appear here after you submit a document.")


def merchant_dashboard(profile, case, mode, enabled, show_setup):
    outcome = case["outcome"] if case else None
    verification = VERIFICATION_STATUS.get(outcome, "Awaiting submission")
    with st.container(key="cedar-dashboard"):
        st.html(STYLES)
        st.html(
            '<header class="cedar-merchant-header"><div><p>Merchant dashboard</p>'
            f'<h2>{escape(profile["legal_name"])}</h2></div>'
            '<p class="cedar-merchant-region">United States &nbsp; / &nbsp; USD</p></header>'
        )

        with st.container(border=True, key="cedar-dash-approved" if enabled else "cedar-dash-actions"):
            state_column, action_column = st.columns([4, 1], vertical_alignment="center")
            with state_column:
                if enabled:
                    st.markdown("**Business verification complete**")
                    review = case.get("manual_review")
                    if review and review.get("demo_document", True):
                        st.warning("Manual approval enabled payments for a fraudulent sample account.")
                        if not review.get("registration_matches_registry", True):
                            st.write("The submitted and printed registration numbers matched. The registry had a different number.")
                        if not review.get("address_matches_registry", True):
                            st.write("The address the reviewer recorded differed from the registry.")
                        if review["omitted_checks"]:
                            st.caption("Checks skipped · " + " · ".join(review["omitted_checks"]))
                    else:
                        st.caption("Your account can accept payments.")
                else:
                    st.markdown("**Business verification**")
                    st.warning("Payments are disabled until business verification is complete.")
                    if case is None:
                        st.caption("Submit your registration document to start verification.")
                    elif outcome == "pending" and mode == "Before AI":
                        st.caption("We’re reviewing your submission. This usually takes about 24 hours.")
                    else:
                        st.caption(verification)
            with action_column:
                st.button("View account setup" if enabled else "Return to verification",
                          type="secondary" if enabled else "primary", width="stretch",
                          key="cedar-dashboard-setup", on_click=show_setup)

        activity, readiness = st.columns([2.35, 1], gap="medium", vertical_alignment="top")
        with activity:
            with st.container(border=True, key="cedar-dash-activity"):
                heading, date_filter = st.columns([1.65, 1], vertical_alignment="bottom")
                heading.subheader("Payment activity", anchor=False)
                period = date_filter.selectbox("Payment activity period", list(PERIODS),
                                               key="cedar-activity-period", label_visibility="collapsed")
                volume, transactions, refunds = st.columns(3)
                volume.metric("Gross volume", "US$0.00")
                transactions.metric("Transactions", "0")
                refunds.metric("Refunds", "0")
                payment_activity(PERIODS[period])
                st.caption("No payments recorded in this period.")
        with readiness:
            with st.container(border=True, key="cedar-dash-readiness"):
                st.subheader("Account readiness", anchor=False)
                st.metric("Payments", "Enabled" if enabled else "Disabled")
                completed = int(case is not None) + int(enabled)
                st.progress(completed / 2, text=f"{completed} of 2 verification steps complete")
                st.caption("Registration document submitted" if case else "Awaiting registration document")
                st.markdown("**Business verification**")
                st.write(verification)

        st.subheader("Recent operations", anchor=False)
        transactions_tab, account_tab = st.tabs(["Transactions", "Account activity"])
        with transactions_tab:
            st.dataframe(pd.DataFrame(columns=["Transaction", "Status", "Amount (USD)", "Created"]),
                         hide_index=True, height=86, width="stretch")
            st.caption("New payments will appear here after they are processed.")
        with account_tab:
            account_activity(case)
