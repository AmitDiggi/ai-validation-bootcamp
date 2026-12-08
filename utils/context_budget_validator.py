from __future__ import annotations

from fractions import Fraction
import json
import math


def _validate_non_negative_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"'{name}' must be a non-negative integer.")
    return value


def _validate_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"'{name}' must be a positive integer.")
    return value


def _validate_warning_threshold(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("'warning_threshold' must be a numeric value, not a boolean.")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("'warning_threshold' must be a finite numeric value.")
    if not (0 <= value <= 1):
        raise ValueError("'warning_threshold' must be between 0.0 and 1.0 inclusive.")
    return float(value)


def validate_context_budget(
    context: dict,
    max_context_tokens: int = 8192,
    min_reserved_output_tokens: int = 256,
    warning_threshold: float = 0.90,
) -> dict:
    # A. Input validation
    if not isinstance(context, dict):
        raise ValueError("context must be a dictionary.")

    required_fields = {
        "system_tokens",
        "history_tokens",
        "retrieval_tokens",
        "user_tokens",
        "reserved_output_tokens",
    }
    if not required_fields.issubset(context.keys()):
        missing = sorted(required_fields - set(context.keys()))
        raise ValueError(f"Missing mandatory context field(s): {', '.join(missing)}.")

    system_tokens = _validate_non_negative_int(context["system_tokens"], "system_tokens")
    history_tokens = _validate_non_negative_int(context["history_tokens"], "history_tokens")
    retrieval_tokens = _validate_non_negative_int(context["retrieval_tokens"], "retrieval_tokens")
    user_tokens = _validate_non_negative_int(context["user_tokens"], "user_tokens")
    reserved_output_tokens = _validate_non_negative_int(
        context["reserved_output_tokens"], "reserved_output_tokens"
    )

    max_context = _validate_positive_int(max_context_tokens, "max_context_tokens")
    min_reserved = _validate_positive_int(
        min_reserved_output_tokens, "min_reserved_output_tokens"
    )

    if min_reserved > max_context:
        raise ValueError(
            "min_reserved_output_tokens cannot exceed max_context_tokens."
        )

    warn_thresh = _validate_warning_threshold(warning_threshold)

    # B. Context calculation (allow utilization > 1.0 without clamping)
    input_tokens = (
        system_tokens
        + history_tokens
        + retrieval_tokens
        + user_tokens
    )
    total_allocated_tokens = input_tokens + reserved_output_tokens

    try:
        raw_utilization = total_allocated_tokens / max_context
    except OverflowError as exc:
        raise ValueError("Total allocated tokens exceed supported numeric range.") from exc

    if not math.isfinite(raw_utilization):
        raise ValueError("Calculated utilization must be finite.")

    utilization = round(raw_utilization, 4)

    # C. Remaining capacity and overflow
    remaining_tokens = max(0, max_context - total_allocated_tokens)
    overflow_tokens = max(0, total_allocated_tokens - max_context)

    # D. Mandatory acceptance gates
    context_limit_passed = total_allocated_tokens <= max_context
    output_reservation_passed = reserved_output_tokens >= min_reserved
    passed = context_limit_passed and output_reservation_passed

    # E. Exact warning evaluation using rational Fraction arithmetic
    warning = Fraction(total_allocated_tokens, max_context) >= Fraction(str(warn_thresh))

    # F. Failure reporting (collect both reasons independently without elif)
    failure_reasons = []
    if not context_limit_passed:
        failure_reasons.append("Context token limit exceeded.")
    if not output_reservation_passed:
        failure_reasons.append("Reserved output tokens are below the minimum requirement.")

    reason = (
        "Context budget validation passed."
        if passed
        else "Context budget validation failed."
    )

    return {
        "metric": "context_budget_validation",
        "passed": passed,
        "warning": warning,
        "input_tokens": input_tokens,
        "reserved_output_tokens": reserved_output_tokens,
        "total_allocated_tokens": total_allocated_tokens,
        "max_context_tokens": max_context,
        "remaining_tokens": remaining_tokens,
        "overflow_tokens": overflow_tokens,
        "utilization": utilization,
        "raw_utilization": raw_utilization,
        "warning_threshold": warn_thresh,
        "context_limit_passed": context_limit_passed,
        "output_reservation_passed": output_reservation_passed,
        "failure_reasons": failure_reasons,
        "reason": reason,
    }


if __name__ == "__main__":
    sample_context = {
        "system_tokens": 500,
        "history_tokens": 2000,
        "retrieval_tokens": 2500,
        "user_tokens": 200,
        "reserved_output_tokens": 1000,
    }
    print(json.dumps(validate_context_budget(sample_context), indent=4))
