"""Attempt policy and comparable measurements for all CedarPay evaluations."""

import re
import time
from dataclasses import dataclass
from statistics import mean


RETRY_DELAY_SECONDS = 0.5
TRANSPORT_ERRORS = frozenset({"APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError"})
RETRYABLE_HTTP = frozenset({408, 429, 500, 502, 503, 504})
RETRYABLE_RESPONSE_CODES = frozenset({"server_error", "rate_limit_exceeded", "vector_store_timeout"})
UNUSABLE_OUTCOMES = frozenset({"service_failure", "invalid_response", "incomplete_response", "model_refusal"})
TOKEN_KEYS = ("input", "cached", "output", "reasoning")
RETRY_POLICY = (
    "Run one attempt and retry once after a timeout, connection error, rate limit, or transient server error. "
    "Retry only the failed OpenAI request and reuse any tool result already returned. "
    "An output-token-limit response uses the same allowance when a higher cap is available. "
    "SDK retries are disabled."
)
METHODOLOGY = (
    RETRY_POLICY + " "
    "Grade the final returned answer, include both attempts and the retry delay in measured latency, and retain "
    "all known charges with separate coverage for unpriced requests. Answer accuracy considers gradable answers. "
    "Incorrect answers do not trigger retries. Report unsuccessful requests, unusable outputs and refusals separately. "
    "Model-selection accuracy and task success retain all applicable cases. Response and failure latency are also "
    "reported separately as diagnostics."
)


@dataclass(frozen=True)
class Attempts:
    first: object
    final: object
    reason: str | None
    latency_ms: int

    @property
    def count(self):
        return 2 if self.reason else 1


def transient_error(error):
    return (isinstance(error, dict)
            and (error.get("type") in TRANSPORT_ERRORS or error.get("status") in RETRYABLE_HTTP
                 or error.get("code") in RETRYABLE_RESPONSE_CODES))


def run_attempts(invoke, classify_retry):
    """Invoke once and share the sole retry allowance across all eligible failure causes."""
    started = time.perf_counter()
    first = invoke(None)
    reason = classify_retry(first)
    if reason is None:
        return Attempts(first, first, None, round((time.perf_counter() - started) * 1000))
    if reason == "technical":
        time.sleep(RETRY_DELAY_SECONDS)
    final = invoke(reason)
    return Attempts(first, final, reason, round((time.perf_counter() - started) * 1000))


def stage_error(result):
    """Read current structured errors and retained Phase 1 error strings."""
    trace = result.exchanges[-1] if result.exchanges else {}
    error = dict(trace.get("provider_error") or {})
    response = trace.get("response") or {}
    if response.get("error_code") in RETRYABLE_RESPONSE_CODES:
        error.setdefault("code", response["error_code"])
    match = re.fullmatch(r"OpenAI request failed \(([\w]+)\)\.", result.error or "")
    if match:
        code = match.group(1)
        error.setdefault("type", None if code.isdecimal() else code)
        if code.isdecimal():
            error["status"] = int(code)
    return error


def stage_retry_reason(result, *, allow_output_cap_retry=True):
    if result.output is not None:
        return None
    if transient_error(stage_error(result)):
        return "technical"
    last = result.exchanges[-1] if result.exchanges else {}
    if allow_output_cap_retry and (last.get("response") or {}).get("incomplete_reason") == "max_output_tokens":
        return "output_cap"
    return None


def receipt_outcome(exchanges, *, has_output, service_failure=False):
    """Classify a terminal receipt. Preserve distinctions when reading saved trace rows."""
    if has_output:
        return "gradable"
    trace = exchanges[-1] if exchanges else {}
    if service_failure or trace.get("provider_error"):
        return "service_failure"
    response = trace.get("response") or {}
    if response.get("error_code") in RETRYABLE_RESPONSE_CODES:
        return "service_failure"
    if any(item.get("type") == "refusal" or
           any(content.get("type") == "refusal" for content in item.get("content") or ())
           for item in response.get("output") or ()):
        return "model_refusal"
    if response.get("status") == "incomplete" or response.get("incomplete_reason"):
        return "incomplete_response"
    return "invalid_response"


def stage_outcome(result):
    if result.output is not None:
        risk = getattr(getattr(result.output, "visual_tampering", None), "risk_level", None)
        return "unable_to_assess" if risk == "UNABLE_TO_ASSESS" else "gradable"
    return receipt_outcome(result.exchanges, has_output=False, service_failure=bool(stage_error(result)))


def mark_retry(exchange, reason):
    exchange["retry_reason"] = reason
    exchange["retry_delay_ms"] = round(RETRY_DELAY_SECONDS * 1000) if reason == "technical" else 0


def evaluate_stage(invoke, *, allow_output_cap_retry=True):
    """Apply the shared policy to a production stage with SDK retries disabled."""
    attempts = run_attempts(invoke, lambda result: stage_retry_reason(result, allow_output_cap_retry=allow_output_cap_retry))
    result = attempts.final
    # Classify the terminal result before including receipts from the first attempt.
    outcome = stage_outcome(result)
    if attempts.reason:
        for exchange in result.exchanges[:1]:
            mark_retry(exchange, attempts.reason)
        result.exchanges = [*attempts.first.exchanges, *result.exchanges]
        prices = [(row.get("response") or {}).get("estimated_cost_usd") for row in result.exchanges]
        result.estimated_cost = sum(prices) if prices and all(price is not None for price in prices) else None
        result.latency_ms = attempts.latency_ms
    result.evaluation_outcome = outcome
    result.evaluation_attempts = attempts.count
    result.evaluation_retry_reason = attempts.reason
    result.evaluation_recovered = attempts.count == 2 and outcome not in UNUSABLE_OUTCOMES
    return result


def evaluation_outcome(result):
    """A stage result can also come from a historical artifact or a deterministic adapter."""
    return getattr(result, "evaluation_outcome", None) or stage_outcome(result)


def stage_measurement(result):
    outcome = evaluation_outcome(result)
    reason = getattr(result, "evaluation_retry_reason", None)
    retry_delay = sum(exchange.get("retry_delay_ms", 0) for exchange in result.exchanges)
    return {"evaluation_outcome": outcome, "service_failure": outcome == "service_failure",
            "invalid_response": outcome in {"invalid_response", "incomplete_response"},
            "incomplete_response": outcome == "incomplete_response", "model_refusal": outcome == "model_refusal",
            "unable_to_assess": outcome == "unable_to_assess",
            "retries": max(getattr(result, "evaluation_attempts", None) or 1, 1) - 1,
            "retry_reason": reason, "retry_delay_ms": retry_delay,
            "retry_recovered": bool(getattr(result, "evaluation_recovered", False))}


def rate(numerator, denominator):
    return 100 * numerator / denominator if denominator else None


def reliability(rows):
    """Summarize attributable outcomes and retain each reported rate's exact denominator."""
    total = len(rows)
    failures = sum(bool(row.get("service_failure")) for row in rows)
    invalid = sum(bool(row.get("invalid_response")) for row in rows)
    incomplete = sum(bool(row.get("incomplete_response")) for row in rows)
    refusals = sum(bool(row.get("model_refusal")) for row in rows)
    unable = sum(bool(row.get("unable_to_assess") or row.get("actual_risk") == "UNABLE_TO_ASSESS") for row in rows)
    graded = [row for row in rows if row.get("correct") is not None]
    right = sum(bool(row["correct"]) for row in graded)
    wrong = sum(not row["correct"] and not (row.get("unable_to_assess") or row.get("actual_risk") == "UNABLE_TO_ASSESS")
                for row in graded)
    retried = sum(bool(row.get("retries")) for row in rows)
    recovered = sum(bool(row.get("retry_recovered")) for row in rows)
    rate_counts = {"answer_accuracy": (right, len(graded)), "service_failure_rate": (failures, total),
                   "overall_task_success_rate": (right, total), "retry_rate": (retried, total),
                   "retry_recovery_rate": (recovered, retried)}
    return {"total_cases": total, "gradable_answers": len(graded), "correct_answers": right,
            "incorrect_answers": wrong, "service_failures": failures, "invalid_responses": invalid,
            "incomplete_responses": incomplete, "model_refusals": refusals, "unable_to_assess": unable,
            "retried_cases": retried, "recovered_cases": recovered,
            "rate_counts": {name: {"numerator": numerator, "denominator": denominator}
                            for name, (numerator, denominator) in rate_counts.items()},
            **{name: rate(numerator, denominator) for name, (numerator, denominator) in rate_counts.items()}}


def aggregate_usage(exchanges, cost_for_response):
    rows = [exchange.get("response") or {} for exchange in exchanges]
    costs = [cost_for_response(row.get("model"), row.get("tokens")) for row in rows]
    tokens = [row.get("tokens") or {} for row in rows]
    totals = {name: sum(item[name] for item in tokens)
              if tokens and all(item.get(name) is not None for item in tokens) else None for name in TOKEN_KEYS}
    known_totals = {name: sum(item.get(name) or 0 for item in tokens) if any(item.get(name) is not None for item in tokens)
                    else None for name in TOKEN_KEYS}
    visible_costs = [cost for cost in costs if cost is not None]
    known = sum(visible_costs) if visible_costs else None
    for row, cost in zip(rows, costs):
        if row:
            row["estimated_cost_usd"] = cost
    return {"tokens": totals, "known_tokens": known_totals, "estimated_cost_usd": known if len(visible_costs) == len(costs) else None,
            "known_cost_usd": known, "priced_attempts": len(visible_costs), "request_count": len(costs)}


def complete_mean(values):
    return mean(values) if values and all(value is not None for value in values) else None


def percentile(values, p):
    if not values:
        return None
    ranked = sorted(values)
    index, fraction = divmod((len(ranked) - 1) * p, 1)
    index = int(index)
    return ranked[index] + fraction * (ranked[min(index + 1, len(ranked) - 1)] - ranked[index])


def lower_is_better(value, values):
    best, worst = min(values), max(values)
    return 1.0 if best == worst else (worst - value) / (worst - best)


def latency_diagnostics(rows):
    """Keep terminal latency for all attempts and split usable responses from failed outcomes."""
    successful, failed = [], []
    for row in rows:
        if row.get("latency_ms") is None or row.get("skipped"):
            continue
        outcome = row.get("evaluation_outcome")
        unusable = outcome in UNUSABLE_OUTCOMES or any(
            row.get(flag) for flag in ("service_failure", "invalid_response", "model_refusal"))
        if outcome is None and "output" in row:
            unusable = unusable or row["output"] is None
        (failed if unusable else successful).append(row["latency_ms"] / 1000)
    return {"latency_success_count": len(successful), "latency_failure_count": len(failed),
            "success_p50_seconds": percentile(successful, .5), "success_p90_seconds": percentile(successful, .9),
            "failure_p50_seconds": percentile(failed, .5), "failure_p90_seconds": percentile(failed, .9)}


def performance(rows, total_cases):
    latency = [row["latency_ms"] / 1000 for row in rows]
    known_costs = [value for row in rows
                   if (value := row.get("known_cost_usd", row.get("estimated_cost_usd"))) is not None]
    priced = sum(row.get("estimated_cost_usd") is not None for row in rows)
    costs = [row["estimated_cost_usd"] for row in rows]
    return {"p50_seconds": percentile(latency, .5), "p90_seconds": percentile(latency, .9),
            **latency_diagnostics(rows),
            **{f"average_{name}_tokens": complete_mean([row["tokens"].get(name) for row in rows]) for name in TOKEN_KEYS},
            "average_cost_usd": complete_mean(costs),
            "known_average_cost_usd": sum(known_costs) / len(rows) if known_costs else None,
            "attempted_documents": len(rows), "expected_documents": total_cases, "priced_documents": priced,
            "retries": sum(row.get("retries", max(0, len(row.get("exchanges", [])) - 1)) for row in rows)}


def rank_comparable(configurations):
    """Use balanced or weighted accuracy supplied by the specific agent grader."""
    fields = ("p50_seconds", "p90_seconds", "average_cost_usd")
    for config in configurations:
        config["scores"].update(latency=None, cost=None, overall=None)
        config["rank"] = None
    comparable = [config for config in configurations if config["scores"]["accuracy"] is not None
                  and config["measurements"]["attempted_documents"] == config["measurements"]["expected_documents"]
                  and all(config["measurements"][field] is not None for field in fields)
                  and not config.get("grading_incomplete")]
    populations = {field: [config["measurements"][field] for config in comparable] for field in fields}
    for config in comparable:
        values = config["measurements"]
        p50, p90, cost = (100 * lower_is_better(values[field], populations[field]) for field in fields)
        latency = .75 * p50 + .25 * p90
        scores = config["scores"]
        scores.update(latency=latency, cost=cost, overall=.8 * scores["accuracy"] + .1 * latency + .1 * cost)
    ranked = sorted(comparable, key=lambda config: (-config["scores"]["overall"], -config["scores"]["accuracy"],
                                                   config["measurements"]["average_cost_usd"],
                                                   config["measurements"]["p90_seconds"], config["model"], config["reasoning"]))
    for rank, config in enumerate(ranked, 1):
        config["rank"] = rank
    return ranked


def run_evaluated_stage(name, client, model, *args, **kwargs):
    from kyb.agents import _document_token_limits, run_stage

    effort = kwargs.get("effort")
    cap, retry_cap = _document_token_limits(name, effort, kwargs.pop("max_output_tokens", None),
                                            kwargs.pop("retry_max_output_tokens", None), cap_retry=False)
    if name in {"address_verification", "validation", "matching"}:
        def send(client, request, view, result):
            return evaluate_exchange(client, request, view, result, retry_cap)

        result = run_stage(name, client, model, *args, **kwargs, cap_retry=False, max_output_tokens=cap, exchange_runner=send)
        retries = [entry["retry_reason"] for entry in result.exchanges if entry.get("retry_reason")]
        result.evaluation_outcome = stage_outcome(result)
        result.evaluation_attempts = 1 + len(retries)
        result.evaluation_retry_reason = retries[-1] if retries else None
        result.evaluation_recovered = bool(retries) and result.evaluation_outcome not in UNUSABLE_OUTCOMES
        return result

    def invoke(reason):
        return run_stage(name, client, model, *args, **kwargs, cap_retry=False,
                         max_output_tokens=retry_cap if reason == "output_cap" else cap,
                         retry_max_output_tokens=retry_cap)
    return evaluate_stage(invoke, allow_output_cap_retry=retry_cap > cap)


def evaluate_exchange(client, request, view, result, retry_cap):
    """Retry one tool-backed agent request without restarting the tool round trip."""
    from openai import OpenAIError

    from kyb.agents import exchange, record_provider_error

    def invoke(reason):
        args = {**request, "max_output_tokens": retry_cap} if reason == "output_cap" else request
        try:
            return exchange(client, args, view, result)
        except OpenAIError as exc:
            record_provider_error(exc, result)
            return exc

    attempts = run_attempts(invoke, lambda _: stage_retry_reason(
        result, allow_output_cap_retry=retry_cap > request["max_output_tokens"]))
    if attempts.reason:
        mark_retry(result.exchanges[-1], attempts.reason)
    if isinstance(attempts.final, OpenAIError):
        raise attempts.final
    return attempts.final
