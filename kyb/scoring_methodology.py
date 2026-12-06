"""Concise scoring explanations shared by the Evaluation Lab agent views."""

import streamlit as st

from kyb.eval_shared import RETRY_POLICY


def render_scoring_methodology(accuracy, *, concurrency="", model_scope=""):
    with st.expander("Scoring Methodology and Rationale"):
        st.markdown(
            "**Accuracy 80% · Latency 10% · Cost 10%**\n\n"
            "Accuracy comes first because incorrect document understanding can lead to incorrect KYB decisions. "
            "Latency and cost account for merchant experience and scalability.\n\n"
            "#### 1. Accuracy\n" + accuracy
        )
        st.markdown(
            "#### 2. Latency\n"
            "| Metric | Weight | Rationale |\n"
            "| --- | ---: | --- |\n"
            "| P50 | 75% | Typical processing time. |\n"
            "| P90 | 25% | Accounts for slower merchant experiences. |\n\n"
            "Normalize each metric across comparable configurations. The fastest scores 100 and the slowest scores 0. "
            "Identical values earn full credit. Combine the two scores using the weights above.\n\n"
            "#### 3. Cost\n"
            "Average estimated API cost per attempted document uses measured tokens and model pricing, including retries. "
            "The cheapest scores 100 and the most expensive scores 0. Identical costs earn full credit. "
            "Evaluation-only costs, such as translation judging, are excluded.\n\n"
            "#### 4. Overall score\n"
            "**Overall score = 0.8 × Accuracy + 0.1 × Latency + 0.1 × Cost**\n\n"
            "All components are out of 100. Rank configurations by overall score and review material accuracy "
            "and reliability concerns before recommending a configuration.\n\n"
            "#### 5. Evaluation assumptions\n"
            "- Use identical datasets, prompts, and response schemas.\n"
            f"- Use consistent concurrency across configurations.{concurrency}\n"
            f"- {RETRY_POLICY} Include both attempts, the wait, and all known charges.\n"
            "- Report service failures separately from wrong answers and retain them in applicable accuracy denominators.\n"
            "- Exclude evaluation-only calls from operational measurements.\n\n"
            "#### 6. Model-selection rationale\n"
            f"{model_scope}"
            "| Model | Reason for inclusion |\n"
            "| --- | --- |\n"
            "| Luna | Evaluate lower-cost configurations. |\n"
            "| Terra | Evaluate the balance between capability and efficiency. |\n"
            "| Sol | Test whether higher capability justifies additional cost and latency. |\n"
            "| Astra | Excluded to limit scope for this high-volume, repeatable workload. |\n\n"
            "These are initial hypotheses. Final selection uses measured performance."
        )
