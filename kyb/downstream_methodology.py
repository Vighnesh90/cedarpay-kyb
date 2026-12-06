"""Scoring methodology for CedarLocate and CedarMatch."""

from kyb.scoring_methodology import render_scoring_methodology


ACCURACY = {
    "address_verification": (
        "| Lookup disposition | 100% | Match the expected outcome on lookup-eligible cases. "
        "A found match also requires the normalized address to match the reference. |"
    ),
    "validation": (
        "| Field agreement | 100% | Compare the model's match or mismatch with the expected result "
        "for each required field that can be verified. |"
    ),
}


def downstream_methodology(stage, report):
    accuracy = (
        "| Metric | Weight | How it is measured |\n"
        "| --- | ---: | --- |\n"
        f"{ACCURACY[stage]}\n\n"
        "Dataset sources and detailed grading criteria are available in **Underlying Measurements**."
    )
    model_scope = "The table describes the controlled candidate sweeps. The historical matrix lists the models tested here.\n\n"
    concurrency = ""
    if report and not report.get("evaluation_assumptions"):
        concurrency = " Historical concurrency and retry coverage are unverified."
    render_scoring_methodology(accuracy, concurrency=concurrency, model_scope=model_scope)
