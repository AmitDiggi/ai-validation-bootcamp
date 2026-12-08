from __future__ import annotations

import math


def _validate_non_negative_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"'{name}' must be a non-negative integer.")
    return value


def _validate_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"'{name}' must be a positive integer.")
    return value


def _validate_non_negative_finite_number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{name}' must be numeric.")
    if value < 0:
        raise ValueError(f"'{name}' must be non-negative.")
    try:
        numeric_value = float(value)
    except OverflowError as exc:
        raise ValueError(f"'{name}' exceeds supported numeric range.") from exc
    if not math.isfinite(numeric_value):
        raise ValueError(f"'{name}' must be finite.")
    return numeric_value


def validate_token_usage(
    usage: dict,
    max_prompt_tokens: int = 4096,
    max_completion_tokens: int = 1024,
    input_cost_per_million: float = 2.0,
    output_cost_per_million: float = 8.0,
) -> dict:
    # A. Input and contract validation
    if not isinstance(usage, dict):
        raise ValueError("usage must be a dictionary.")

    required_fields = {"prompt_tokens", "completion_tokens", "total_tokens"}
    if not required_fields.issubset(usage.keys()):
        missing = sorted(required_fields - set(usage.keys()))
        raise ValueError(f"Missing mandatory usage field(s): {', '.join(missing)}.")

    prompt_tokens = _validate_non_negative_int(usage["prompt_tokens"], "prompt_tokens")
    completion_tokens = _validate_non_negative_int(usage["completion_tokens"], "completion_tokens")
    total_tokens = _validate_non_negative_int(usage["total_tokens"], "total_tokens")

    if total_tokens != prompt_tokens + completion_tokens:
        raise ValueError("total_tokens must equal prompt_tokens + completion_tokens.")

    max_prompt = _validate_positive_int(max_prompt_tokens, "max_prompt_tokens")
    max_completion = _validate_positive_int(max_completion_tokens, "max_completion_tokens")

    in_price = _validate_non_negative_finite_number(
        input_cost_per_million, "input_cost_per_million"
    )
    out_price = _validate_non_negative_finite_number(
        output_cost_per_million, "output_cost_per_million"
    )

    # B. Token limit validation (independent gates; exceeding limit is a quality failure)
    prompt_limit_passed = prompt_tokens <= max_prompt
    completion_limit_passed = completion_tokens <= max_completion
    passed = prompt_limit_passed and completion_limit_passed

    # C. Overflow-safe cost calculation (divide before multiplying and guard huge token ints)
    try:
        raw_input_cost = (prompt_tokens / 1_000_000) * in_price
        raw_output_cost = (completion_tokens / 1_000_000) * out_price
    except OverflowError as exc:
        raise ValueError("Calculated token cost exceeds supported numeric range.") from exc

    raw_total_cost = raw_input_cost + raw_output_cost

    if not all(
        math.isfinite(cost)
        for cost in (raw_input_cost, raw_output_cost, raw_total_cost)
    ):
        raise ValueError("Calculated token cost must be finite.")

    input_cost = round(raw_input_cost, 8)
    output_cost = round(raw_output_cost, 8)
    total_cost = round(raw_total_cost, 8)

    # D. Failure reporting (collect all failed gates independently without elif)
    failure_reasons = []
    if not prompt_limit_passed:
        failure_reasons.append("Prompt token limit exceeded.")
    if not completion_limit_passed:
        failure_reasons.append("Completion token limit exceeded.")

    reason = (
        "Token usage validation passed."
        if passed
        else "Token usage validation failed."
    )

    return {
        "metric": "token_usage_validation",
        "passed": passed,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "prompt_limit_passed": prompt_limit_passed,
        "completion_limit_passed": completion_limit_passed,
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": total_cost,
        "failure_reasons": failure_reasons,
        "reason": reason,
    }