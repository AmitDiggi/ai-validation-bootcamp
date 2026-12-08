import pytest

from utils.token_lifecycle_validator import validate_token_lifecycle

SAMPLE_CONTEXT = {
    "system_tokens": 500,
    "history_tokens": 2000,
    "retrieval_tokens": 2500,
    "user_tokens": 200,
    "reserved_output_tokens": 1000,
}


def test_it01_standard_lifecycle_pass_and_exact_structure():
    usage = {"prompt_tokens": 5200, "completion_tokens": 600, "total_tokens": 5800}
    result = validate_token_lifecycle(SAMPLE_CONTEXT, usage)

    assert result["metric"] == "token_lifecycle_validation"
    assert result["passed"] is True
    assert result["planned_input_tokens"] == 5200
    assert result["planned_output_tokens"] == 1000
    assert result["actual_prompt_tokens"] == 5200
    assert result["actual_completion_tokens"] == 600
    assert result["actual_total_tokens"] == 5800
    assert result["input_token_delta"] == 0
    assert result["output_token_delta"] == -400
    assert result["output_utilization"] == 0.6
    assert result["total_cost"] == 0.0152
    assert result["gates"] == {
        "context_budget_passed": True,
        "token_usage_passed": True,
        "actual_context_limit_passed": True,
    }
    assert result["failure_reasons"] == []
    assert result["reason"] == "Token lifecycle validation passed."
    assert result["breakdown"]["context"]["metric"] == "context_budget_validation"
    assert result["breakdown"]["usage"]["metric"] == "token_usage_validation"


def test_it02_exact_planned_consumption_pass():
    usage = {"prompt_tokens": 5200, "completion_tokens": 1000, "total_tokens": 6200}
    result = validate_token_lifecycle(SAMPLE_CONTEXT, usage)
    assert result["passed"] is True
    assert result["input_token_delta"] == 0
    assert result["output_token_delta"] == 0
    assert result["output_utilization"] == 1.0


def test_it03_actual_prompt_exceeds_planned_input():
    usage = {"prompt_tokens": 5201, "completion_tokens": 600, "total_tokens": 5801}
    result = validate_token_lifecycle(SAMPLE_CONTEXT, usage)
    assert result["passed"] is False
    assert result["input_token_delta"] == 1
    assert result["gates"]["token_usage_passed"] is False
    assert result["gates"]["actual_context_limit_passed"] is True
    assert result["failure_reasons"] == ["Actual token usage validation failed."]


def test_it04_actual_completion_exceeds_planned_output():
    usage = {"prompt_tokens": 5200, "completion_tokens": 1001, "total_tokens": 6201}
    result = validate_token_lifecycle(SAMPLE_CONTEXT, usage)
    assert result["passed"] is False
    assert result["output_token_delta"] == 1
    assert result["output_utilization"] == 1.001
    assert result["gates"]["token_usage_passed"] is False
    assert result["failure_reasons"] == ["Actual token usage validation failed."]


def test_it05_planned_context_exceeded_and_actual_exceeds_max_context():
    oversized_ctx = {
        "system_tokens": 1000,
        "history_tokens": 3000,
        "retrieval_tokens": 3000,
        "user_tokens": 500,
        "reserved_output_tokens": 1000,
    }
    usage = {"prompt_tokens": 7500, "completion_tokens": 800, "total_tokens": 8300}
    result = validate_token_lifecycle(oversized_ctx, usage, max_context_tokens=8192)
    assert result["passed"] is False
    assert result["gates"] == {
        "context_budget_passed": False,
        "token_usage_passed": True,
        "actual_context_limit_passed": False,
    }
    assert result["failure_reasons"] == [
        "Planned context budget validation failed.",
        "Actual context token limit exceeded.",
    ]


def test_it06_context_warning_alone_does_not_fail_lifecycle():
    high_ctx = {
        "system_tokens": 1000,
        "history_tokens": 3000,
        "retrieval_tokens": 2500,
        "user_tokens": 500,
        "reserved_output_tokens": 1000,
    }
    usage = {"prompt_tokens": 7000, "completion_tokens": 500, "total_tokens": 7500}
    result = validate_token_lifecycle(high_ctx, usage, max_context_tokens=8192)
    assert result["breakdown"]["context"]["warning"] is True
    assert result["passed"] is True


def test_it07_zero_reserved_output_returns_none_utilization():
    zero_out_ctx = {
        "system_tokens": 500,
        "history_tokens": 500,
        "retrieval_tokens": 0,
        "user_tokens": 200,
        "reserved_output_tokens": 0,
    }
    usage = {"prompt_tokens": 1200, "completion_tokens": 0, "total_tokens": 1200}
    result = validate_token_lifecycle(zero_out_ctx, usage)
    assert result["output_utilization"] is None
    assert result["gates"]["context_budget_passed"] is False
    assert result["gates"]["token_usage_passed"] is True


def test_it08_invalid_inputs_raise_value_error():
    with pytest.raises(ValueError):
        validate_token_lifecycle({}, {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})
    with pytest.raises(ValueError):
        validate_token_lifecycle(SAMPLE_CONTEXT, {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 99})


def test_it05_both_actual_token_budgets_exceeded():
    usage = {
        "prompt_tokens": 5201,
        "completion_tokens": 1001,
        "total_tokens": 6202,
    }
    result = validate_token_lifecycle(SAMPLE_CONTEXT, usage)

    assert result["input_token_delta"] == 1
    assert result["output_token_delta"] == 1
    assert result["passed"] is False
    assert result["gates"] == {
        "context_budget_passed": True,
        "token_usage_passed": False,
        "actual_context_limit_passed": True,
    }
    assert result["failure_reasons"] == ["Actual token usage validation failed."]
    assert result["breakdown"]["usage"]["failure_reasons"] == [
        "Prompt token limit exceeded.",
        "Completion token limit exceeded.",
    ]


def test_it06_actual_usage_and_context_capacity_exceeded():
    usage = {
        "prompt_tokens": 7500,
        "completion_tokens": 1000,
        "total_tokens": 8500,
    }
    result = validate_token_lifecycle(SAMPLE_CONTEXT, usage)

    assert result["passed"] is False
    assert result["gates"] == {
        "context_budget_passed": True,
        "token_usage_passed": False,
        "actual_context_limit_passed": False,
    }
    assert result["failure_reasons"] == [
        "Actual token usage validation failed.",
        "Actual context token limit exceeded.",
    ]


def test_it07_only_planned_context_capacity_exceeded():
    context = {
        **SAMPLE_CONTEXT,
        "history_tokens": 5000,
    }
    usage = {
        "prompt_tokens": 5200,
        "completion_tokens": 600,
        "total_tokens": 5800,
    }
    result = validate_token_lifecycle(context, usage)

    assert result["passed"] is False
    assert result["gates"] == {
        "context_budget_passed": False,
        "token_usage_passed": True,
        "actual_context_limit_passed": True,
    }
    assert result["failure_reasons"] == [
        "Planned context budget validation failed.",
    ]

def test_it08_planned_output_reservation_below_minimum():
    context = {
        **SAMPLE_CONTEXT,
        "reserved_output_tokens": 255,
    }
    usage = {
        "prompt_tokens": 5200,
        "completion_tokens": 200,
        "total_tokens": 5400,
    }
    result = validate_token_lifecycle(context, usage)

    assert result["passed"] is False
    assert result["gates"] == {
        "context_budget_passed": False,
        "token_usage_passed": True,
        "actual_context_limit_passed": True,
    }
    assert result["output_token_delta"] == -55
    assert result["output_utilization"] == 0.7843
    assert result["failure_reasons"] == [
        "Planned context budget validation failed.",
    ]
    assert result["breakdown"]["context"]["failure_reasons"] == [
        "Reserved output tokens are below the minimum requirement.",
    ]


def test_it10_zero_actual_token_consumption():
    usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }
    result = validate_token_lifecycle(SAMPLE_CONTEXT, usage)

    assert result["passed"] is True
    assert result["input_token_delta"] == -5200
    assert result["output_token_delta"] == -1000
    assert result["output_utilization"] == 0.0
    assert result["total_cost"] == 0.0
    assert result["gates"] == {
        "context_budget_passed": True,
        "token_usage_passed": True,
        "actual_context_limit_passed": True,
    }
    assert result["failure_reasons"] == []


def test_it14_custom_context_capacity_and_pricing():
    usage = {
        "prompt_tokens": 5000,
        "completion_tokens": 800,
        "total_tokens": 5800,
    }
    result = validate_token_lifecycle(
        context=SAMPLE_CONTEXT,
        usage=usage,
        max_context_tokens=16384,
        min_reserved_output_tokens=512,
        warning_threshold=0.80,
        input_cost_per_million=3.0,
        output_cost_per_million=12.0,
    )

    assert result["passed"] is True
    assert result["input_token_delta"] == -200
    assert result["output_token_delta"] == -200
    assert result["output_utilization"] == 0.8
    assert result["breakdown"]["usage"]["input_cost"] == 0.015
    assert result["breakdown"]["usage"]["output_cost"] == 0.0096
    assert result["total_cost"] == 0.0246
    assert result["breakdown"]["context"]["remaining_tokens"] == 10184
    assert result["breakdown"]["context"]["warning"] is False
    assert result["breakdown"]["context"]["max_context_tokens"] == 16384
    assert result["breakdown"]["context"]["warning_threshold"] == 0.80
    assert result["gates"] == {
        "context_budget_passed": True,
        "token_usage_passed": True,
        "actual_context_limit_passed": True,
    }

def test_it14_custom_context_capacity_and_pricing():
    usage = {
        "prompt_tokens": 5000,
        "completion_tokens": 800,
        "total_tokens": 5800,
    }
    result = validate_token_lifecycle(
        context=SAMPLE_CONTEXT,
        usage=usage,
        max_context_tokens=16384,
        min_reserved_output_tokens=512,
        warning_threshold=0.80,
        input_cost_per_million=3.0,
        output_cost_per_million=12.0,
    )

    assert result["passed"] is True
    assert result["input_token_delta"] == -200
    assert result["output_token_delta"] == -200
    assert result["output_utilization"] == 0.8
    assert result["breakdown"]["usage"]["input_cost"] == 0.015
    assert result["breakdown"]["usage"]["output_cost"] == 0.0096
    assert result["total_cost"] == 0.0246
    assert result["breakdown"]["context"]["remaining_tokens"] == 10184
    assert result["breakdown"]["context"]["warning"] is False
    assert result["breakdown"]["context"]["max_context_tokens"] == 16384
    assert result["breakdown"]["context"]["warning_threshold"] == 0.80
    assert result["gates"] == {
        "context_budget_passed": True,
        "token_usage_passed": True,
        "actual_context_limit_passed": True,
    }
    assert result["failure_reasons"] == []

def test_it15_all_three_acceptance_gates_fail():
    context = {
        **SAMPLE_CONTEXT,
        "history_tokens": 5000,
    }
    usage = {
        "prompt_tokens": 8500,
        "completion_tokens": 1500,
        "total_tokens": 10000,
    }
    result = validate_token_lifecycle(context, usage)

    assert result["planned_input_tokens"] == 8200
    assert result["planned_output_tokens"] == 1000
    assert result["breakdown"]["context"]["total_allocated_tokens"] == 9200
    assert result["actual_total_tokens"] == 10000
    assert result["input_token_delta"] == 300
    assert result["output_token_delta"] == 500
    assert result["output_utilization"] == 1.5
    assert result["total_cost"] == 0.029
    assert result["passed"] is False
    assert result["gates"] == {
        "context_budget_passed": False,
        "token_usage_passed": False,
        "actual_context_limit_passed": False,
    }
    assert result["failure_reasons"] == [
        "Planned context budget validation failed.",
        "Actual token usage validation failed.",
        "Actual context token limit exceeded.",
    ]


def test_it16_zero_planned_input_and_zero_actual_prompt_tokens():
    context = {
        "system_tokens": 0,
        "history_tokens": 0,
        "retrieval_tokens": 0,
        "user_tokens": 0,
        "reserved_output_tokens": 1000,
    }
    usage = {
        "prompt_tokens": 0,
        "completion_tokens": 500,
        "total_tokens": 500,
    }
    result = validate_token_lifecycle(context, usage)

    assert result["planned_input_tokens"] == 0
    assert result["input_token_delta"] == 0
    assert result["output_token_delta"] == -500
    assert result["output_utilization"] == 0.5
    assert result["total_cost"] == 0.004
    assert result["gates"] == {
        "context_budget_passed": True,
        "token_usage_passed": True,
        "actual_context_limit_passed": True,
    }
    assert result["passed"] is True
    assert result["failure_reasons"] == []

def test_it17_zero_planned_input_with_nonzero_actual_prompt():
    context = {
        "system_tokens": 0,
        "history_tokens": 0,
        "retrieval_tokens": 0,
        "user_tokens": 0,
        "reserved_output_tokens": 1000,
    }
    usage = {
        "prompt_tokens": 1,
        "completion_tokens": 500,
        "total_tokens": 501,
    }
    result = validate_token_lifecycle(context, usage)

    assert result["planned_input_tokens"] == 0
    assert result["input_token_delta"] == 1
    assert result["output_token_delta"] == -500
    assert result["output_utilization"] == 0.5
    assert result["total_cost"] == 0.004002
    assert result["breakdown"]["usage"]["passed"] is True
    assert result["passed"] is False
    assert result["gates"] == {
        "context_budget_passed": True,
        "token_usage_passed": False,
        "actual_context_limit_passed": True,
    }
    assert result["failure_reasons"] == [
        "Actual token usage validation failed.",
    ]

from utils.context_budget_validator import validate_context_budget
from utils.token_usage_validator import validate_token_usage


def test_it18_exact_consolidated_response_contract():
    usage = {
        "prompt_tokens": 5200,
        "completion_tokens": 600,
        "total_tokens": 5800,
    }
    result = validate_token_lifecycle(SAMPLE_CONTEXT, usage)

    # Requirement 1 — Exact top-level keys (15 keys)
    expected_keys = {
        "metric",
        "passed",
        "planned_input_tokens",
        "planned_output_tokens",
        "actual_prompt_tokens",
        "actual_completion_tokens",
        "actual_total_tokens",
        "input_token_delta",
        "output_token_delta",
        "output_utilization",
        "total_cost",
        "gates",
        "failure_reasons",
        "reason",
        "breakdown",
    }
    assert set(result.keys()) == expected_keys

    # Requirement 2 — Complete nested reports and exact breakdown keys
    expected_context_report = validate_context_budget(SAMPLE_CONTEXT)
    expected_usage_report = validate_token_usage(
        usage=usage,
        max_prompt_tokens=5200,
        max_completion_tokens=1000,
    )

    assert set(result["breakdown"].keys()) == {"context", "usage"}
    assert result["breakdown"]["context"] == expected_context_report
    assert result["breakdown"]["usage"] == expected_usage_report

    # Requirement 3 — Consolidated values
    assert result["metric"] == "token_lifecycle_validation"
    assert result["passed"] is True
    assert result["planned_input_tokens"] == 5200
    assert result["planned_output_tokens"] == 1000
    assert result["actual_prompt_tokens"] == 5200
    assert result["actual_completion_tokens"] == 600
    assert result["actual_total_tokens"] == 5800
    assert result["input_token_delta"] == 0
    assert result["output_token_delta"] == -400
    assert result["output_utilization"] == 0.6
    assert result["total_cost"] == 0.0152
    assert result["gates"] == {
        "context_budget_passed": True,
        "token_usage_passed": True,
        "actual_context_limit_passed": True,
    }
    assert result["failure_reasons"] == []
    assert result["reason"] == "Token lifecycle validation passed."


def test_it19_zero_reserved_output_with_one_actual_completion_token():
    context = {
        **SAMPLE_CONTEXT,
        "reserved_output_tokens": 0,
    }
    usage = {
        "prompt_tokens": 5200,
        "completion_tokens": 1,
        "total_tokens": 5201,
    }
    result = validate_token_lifecycle(context, usage)

    assert result["planned_input_tokens"] == 5200
    assert result["planned_output_tokens"] == 0
    assert result["actual_completion_tokens"] == 1
    assert result["input_token_delta"] == 0
    assert result["output_token_delta"] == 1
    assert result["output_utilization"] is None
    assert result["total_cost"] == 0.010408
    assert result["breakdown"]["usage"]["passed"] is True
    assert result["passed"] is False
    assert result["gates"] == {
        "context_budget_passed": False,
        "token_usage_passed": False,
        "actual_context_limit_passed": True,
    }
    assert result["failure_reasons"] == [
        "Planned context budget validation failed.",
        "Actual token usage validation failed.",
    ]
    assert result["breakdown"]["context"]["failure_reasons"] == [
        "Reserved output tokens are below the minimum requirement.",
    ]
