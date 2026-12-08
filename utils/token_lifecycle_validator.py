from __future__ import annotations

import json

from utils.context_budget_validator import validate_context_budget
from utils.token_usage_validator import validate_token_usage


def validate_token_lifecycle(
    context: dict,
    usage: dict,
    max_context_tokens: int = 8192,
    min_reserved_output_tokens: int = 256,
    warning_threshold: float = 0.90,
    input_cost_per_million: float = 2.0,
    output_cost_per_million: float = 8.0,
) -> dict:
    # A. Reuse context budget validator first (raises ValueError on invalid inputs)
    context_report = validate_context_budget(
        context=context,
        max_context_tokens=max_context_tokens,
        min_reserved_output_tokens=min_reserved_output_tokens,
        warning_threshold=warning_threshold,
    )

    planned_input_tokens = context_report["input_tokens"]
    planned_output_tokens = context_report["reserved_output_tokens"]

    # Pass max(1, planned_limit) to validate_token_usage (which requires positive limits)
    # and enforce exact zero planned budgets independently below.
    usage_report = validate_token_usage(
        usage=usage,
        max_prompt_tokens=max(1, planned_input_tokens),
        max_completion_tokens=max(1, planned_output_tokens),
        input_cost_per_million=input_cost_per_million,
        output_cost_per_million=output_cost_per_million,
    )

    actual_prompt_tokens = usage_report["prompt_tokens"]
    actual_completion_tokens = usage_report["completion_tokens"]
    actual_total_tokens = usage_report["total_tokens"]

    # B. Calculate token deltas
    input_token_delta = actual_prompt_tokens - planned_input_tokens
    output_token_delta = actual_completion_tokens - planned_output_tokens

    # C. Calculate output utilization (None when reserved output is 0)
    output_utilization = (
        round(actual_completion_tokens / planned_output_tokens, 4)
        if planned_output_tokens > 0
        else None
    )

    # D. Independent acceptance gates
    context_budget_passed = context_report["passed"]
    token_usage_passed = (
        usage_report["passed"]
        and actual_prompt_tokens <= planned_input_tokens
        and actual_completion_tokens <= planned_output_tokens
    )
    actual_context_limit_passed = actual_total_tokens <= max_context_tokens

    passed = (
        context_budget_passed
        and token_usage_passed
        and actual_context_limit_passed
    )

    # E. Collect all failure reasons independently in exact specification order
    failure_reasons = []
    if not context_budget_passed:
        failure_reasons.append("Planned context budget validation failed.")
    if not token_usage_passed:
        failure_reasons.append("Actual token usage validation failed.")
    if not actual_context_limit_passed:
        failure_reasons.append("Actual context token limit exceeded.")

    reason = (
        "Token lifecycle validation passed."
        if passed
        else "Token lifecycle validation failed."
    )

    return {
        "metric": "token_lifecycle_validation",
        "passed": passed,
        "planned_input_tokens": planned_input_tokens,
        "planned_output_tokens": planned_output_tokens,
        "actual_prompt_tokens": actual_prompt_tokens,
        "actual_completion_tokens": actual_completion_tokens,
        "actual_total_tokens": actual_total_tokens,
        "input_token_delta": input_token_delta,
        "output_token_delta": output_token_delta,
        "output_utilization": output_utilization,
        "total_cost": usage_report["total_cost"],
        "gates": {
            "context_budget_passed": context_budget_passed,
            "token_usage_passed": token_usage_passed,
            "actual_context_limit_passed": actual_context_limit_passed,
        },
        "failure_reasons": failure_reasons,
        "reason": reason,
        "breakdown": {
            "context": context_report,
            "usage": usage_report,
        },
    }


if __name__ == "__main__":
    sample_context = {
        "system_tokens": 500,
        "history_tokens": 2000,
        "retrieval_tokens": 2500,
        "user_tokens": 200,
        "reserved_output_tokens": 1000,
    }
    sample_usage = {
        "prompt_tokens": 5200,
        "completion_tokens": 600,
        "total_tokens": 5800,
    }
    print(json.dumps(validate_token_lifecycle(sample_context, sample_usage), indent=4))
