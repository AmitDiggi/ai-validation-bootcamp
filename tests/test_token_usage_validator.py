import copy
import math
import pytest

from utils.token_usage_validator import validate_token_usage


def test_tc01_tc30_standard_valid_usage_and_exact_contract():
    result = validate_token_usage(
        {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}
    )
    assert result == {
        "metric": "token_usage_validation",
        "passed": True,
        "prompt_tokens": 1000,
        "completion_tokens": 500,
        "total_tokens": 1500,
        "prompt_limit_passed": True,
        "completion_limit_passed": True,
        "input_cost": 0.002,
        "output_cost": 0.004,
        "total_cost": 0.006,
        "failure_reasons": [],
        "reason": "Token usage validation passed.",
    }


def test_tc02_exact_boundary_limits():
    result = validate_token_usage(
        {"prompt_tokens": 4096, "completion_tokens": 1024, "total_tokens": 5120}
    )
    assert result["passed"] is True
    assert result["prompt_limit_passed"] is True
    assert result["completion_limit_passed"] is True


def test_tc03_prompt_limit_exceeded():
    result = validate_token_usage(
        {"prompt_tokens": 4097, "completion_tokens": 500, "total_tokens": 4597}
    )
    assert result["passed"] is False
    assert result["prompt_limit_passed"] is False
    assert result["completion_limit_passed"] is True
    assert result["failure_reasons"] == ["Prompt token limit exceeded."]


def test_tc04_completion_limit_exceeded():
    result = validate_token_usage(
        {"prompt_tokens": 1000, "completion_tokens": 1025, "total_tokens": 2025}
    )
    assert result["passed"] is False
    assert result["prompt_limit_passed"] is True
    assert result["completion_limit_passed"] is False
    assert result["failure_reasons"] == ["Completion token limit exceeded."]


def test_tc05_both_limits_exceeded():
    result = validate_token_usage(
        {"prompt_tokens": 5000, "completion_tokens": 1500, "total_tokens": 6500}
    )
    assert result["passed"] is False
    assert result["failure_reasons"] == [
        "Prompt token limit exceeded.",
        "Completion token limit exceeded.",
    ]


def test_tc06_zero_token_counts():
    result = validate_token_usage(
        {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    )
    assert result["passed"] is True
    assert result["total_cost"] == 0.0


def test_tc16_valid_usage_with_zero_pricing():
    result = validate_token_usage(
        {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500},
        input_cost_per_million=0.0,
        output_cost_per_million=0.0,
    )
    assert result["passed"] is True
    assert result["total_cost"] == 0.0


def test_tc25_intermediate_cost_overflow_prevented():
    result = validate_token_usage(
        {"prompt_tokens": 1000, "completion_tokens": 0, "total_tokens": 1000},
        input_cost_per_million=1e308,
        output_cost_per_million=0.0,
    )
    assert math.isfinite(result["input_cost"])
    assert result["input_cost"] == pytest.approx(1e305)


def test_tc25b_final_cost_exceeds_float_range_raises_value_error():
    with pytest.raises(ValueError):
        validate_token_usage(
            {"prompt_tokens": 10**7, "completion_tokens": 0, "total_tokens": 10**7},
            input_cost_per_million=1e308,
        )


def test_tc26_custom_valid_token_limits():
    result = validate_token_usage(
        {"prompt_tokens": 500, "completion_tokens": 200, "total_tokens": 700},
        max_prompt_tokens=400,
        max_completion_tokens=200,
    )
    assert result["prompt_limit_passed"] is False
    assert result["completion_limit_passed"] is True
    assert result["passed"] is False


def test_tc27_fractional_pricing():
    result = validate_token_usage(
        {"prompt_tokens": 2500, "completion_tokens": 1000, "total_tokens": 3500},
        input_cost_per_million=0.15,
        output_cost_per_million=0.60,
    )
    assert result["input_cost"] == 0.000375
    assert result["output_cost"] == 0.0006
    assert result["total_cost"] == 0.000975


def test_tc28_input_dictionary_immutability():
    usage = {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500}
    snapshot = copy.deepcopy(usage)
    validate_token_usage(usage)
    assert usage == snapshot


def test_tc29_component_vs_total_rounding():
    result = validate_token_usage(
        {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        input_cost_per_million=0.004,
        output_cost_per_million=0.004,
    )
    assert result["input_cost"] == 0.0
    assert result["output_cost"] == 0.0
    assert result["total_cost"] == 0.00000001


@pytest.mark.parametrize(
    "usage, kwargs",
    [
        pytest.param({"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1600}, {}, id="TC07_total_mismatch"),
        pytest.param({"prompt_tokens": -10, "completion_tokens": 500, "total_tokens": 490}, {}, id="TC08_negative_prompt"),
        pytest.param({"prompt_tokens": True, "completion_tokens": 500, "total_tokens": 501}, {}, id="TC09_bool_prompt"),
        pytest.param({"prompt_tokens": 1000.5, "completion_tokens": 500, "total_tokens": 1500.5}, {}, id="TC10_float_prompt"),
        pytest.param({"prompt_tokens": 1000, "completion_tokens": 500}, {}, id="TC11_missing_field"),
        pytest.param("not_a_dict", {}, id="TC12_invalid_usage_obj"),
        pytest.param({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}, {"max_prompt_tokens": 0}, id="TC13_invalid_limit"),
        pytest.param({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}, {"input_cost_per_million": -1.0}, id="TC14_negative_pricing"),
        pytest.param({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}, {"output_cost_per_million": float("nan")}, id="TC15_nan_pricing"),
        pytest.param({"prompt_tokens": 100, "completion_tokens": -5, "total_tokens": 95}, {}, id="TC17_negative_completion"),
        pytest.param({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": True}, {}, id="TC18_bool_total"),
        pytest.param({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}, {"max_prompt_tokens": True}, id="TC19_bool_limit"),
        pytest.param({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}, {"max_completion_tokens": -1}, id="TC20_neg_completion_limit"),
        pytest.param({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}, {"input_cost_per_million": "2.0"}, id="TC21_str_pricing"),
        pytest.param({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}, {"output_cost_per_million": True}, id="TC22_bool_pricing"),
        pytest.param({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}, {"input_cost_per_million": float("inf")}, id="TC23_inf_pricing"),
        pytest.param({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150}, {"input_cost_per_million": 10**400}, id="TC24_huge_int_pricing"),
    ],
)
def test_negative_validation_scenarios(usage, kwargs):
    with pytest.raises(ValueError):
        validate_token_usage(usage, **kwargs)
