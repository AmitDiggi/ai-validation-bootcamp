import pytest
import copy

from utils.context_budget_validator import validate_context_budget

BASE_CONTEXT = {
    "system_tokens": 500,
    "history_tokens": 2000,
    "retrieval_tokens": 2500,
    "user_tokens": 200,
    "reserved_output_tokens": 1000,
}


# =========================================================
# Part A: Functional & boundary scenarios (TC01 - TC11, TC22 - TC24)
# =========================================================

def test_tc01_standard_sample_input():
    result = validate_context_budget(BASE_CONTEXT)
    assert result["metric"] == "context_budget_validation"
    assert result["passed"] is True
    assert result["warning"] is False
    assert result["input_tokens"] == 5200
    assert result["total_allocated_tokens"] == 6200
    assert result["remaining_tokens"] == 1992
    assert result["overflow_tokens"] == 0
    assert result["utilization"] == 0.7568
    assert result["reason"] == "Context budget validation passed."


def test_tc02_total_allocation_8192_exact_capacity():
    ctx = {
        "system_tokens": 1000,
        "history_tokens": 3000,
        "retrieval_tokens": 3000,
        "user_tokens": 192,
        "reserved_output_tokens": 1000,
    }
    result = validate_context_budget(ctx)
    assert result["total_allocated_tokens"] == 8192
    assert result["remaining_tokens"] == 0
    assert result["overflow_tokens"] == 0
    assert result["utilization"] == 1.0
    assert result["passed"] is True
    assert result["warning"] is True


def test_tc03_total_allocation_8193_overflow_1():
    ctx = {
        "system_tokens": 1000,
        "history_tokens": 3000,
        "retrieval_tokens": 3000,
        "user_tokens": 193,
        "reserved_output_tokens": 1000,
    }
    result = validate_context_budget(ctx)
    assert result["total_allocated_tokens"] == 8193
    assert result["remaining_tokens"] == 0
    assert result["overflow_tokens"] == 1
    assert result["raw_utilization"] > 1.0
    assert result["passed"] is False
    assert result["warning"] is True
    assert result["failure_reasons"] == ["Context token limit exceeded."]
    assert result["reason"] == "Context budget validation failed."


def test_tc04_total_allocation_8191_pass_with_warning():
    ctx = {
        "system_tokens": 1000,
        "history_tokens": 3000,
        "retrieval_tokens": 3000,
        "user_tokens": 191,
        "reserved_output_tokens": 1000,
    }
    result = validate_context_budget(ctx)
    assert result["total_allocated_tokens"] == 8191
    assert result["remaining_tokens"] == 1
    assert result["overflow_tokens"] == 0
    assert result["passed"] is True
    assert result["warning"] is True


def test_tc05_reserved_output_256_exact_minimum():
    ctx = {
        "system_tokens": 500,
        "history_tokens": 1000,
        "retrieval_tokens": 1000,
        "user_tokens": 200,
        "reserved_output_tokens": 256,
    }
    result = validate_context_budget(ctx)
    assert result["output_reservation_passed"] is True
    assert result["passed"] is True


def test_tc06_reserved_output_255_below_minimum():
    ctx = {
        "system_tokens": 500,
        "history_tokens": 1000,
        "retrieval_tokens": 1000,
        "user_tokens": 200,
        "reserved_output_tokens": 255,
    }
    result = validate_context_budget(ctx)
    assert result["output_reservation_passed"] is False
    assert result["passed"] is False
    assert result["failure_reasons"] == [
        "Reserved output tokens are below the minimum requirement."
    ]


def test_tc07_capacity_exceeded_and_output_below_minimum():
    ctx = {
        "system_tokens": 3000,
        "history_tokens": 3000,
        "retrieval_tokens": 2000,
        "user_tokens": 200,
        "reserved_output_tokens": 100,
    }
    result = validate_context_budget(ctx)
    assert result["context_limit_passed"] is False
    assert result["output_reservation_passed"] is False
    assert result["passed"] is False
    assert result["failure_reasons"] == [
        "Context token limit exceeded.",
        "Reserved output tokens are below the minimum requirement.",
    ]


def test_tc08_all_context_counts_zero():
    ctx = {
        "system_tokens": 0,
        "history_tokens": 0,
        "retrieval_tokens": 0,
        "user_tokens": 0,
        "reserved_output_tokens": 0,
    }
    result = validate_context_budget(ctx)
    assert result["input_tokens"] == 0
    assert result["total_allocated_tokens"] == 0
    assert result["context_limit_passed"] is True
    assert result["output_reservation_passed"] is False
    assert result["passed"] is False
    assert result["failure_reasons"] == [
        "Reserved output tokens are below the minimum requirement."
    ]


def test_tc09_utilization_exactly_equals_warning_threshold():
    ctx = {
        "system_tokens": 2000,
        "history_tokens": 3000,
        "retrieval_tokens": 3000,
        "user_tokens": 0,
        "reserved_output_tokens": 1000,
    }
    result = validate_context_budget(ctx, max_context_tokens=10000, warning_threshold=0.90)
    assert result["raw_utilization"] == 0.90
    assert result["passed"] is True
    assert result["warning"] is True


def test_tc10_utilization_just_below_warning_threshold():
    ctx = {
        "system_tokens": 2000,
        "history_tokens": 3000,
        "retrieval_tokens": 2999,
        "user_tokens": 0,
        "reserved_output_tokens": 1000,
    }
    result = validate_context_budget(ctx, max_context_tokens=10000, warning_threshold=0.90)
    assert result["raw_utilization"] == 0.8999
    assert result["passed"] is True
    assert result["warning"] is False


def test_tc11_utilization_rounds_to_threshold_but_raw_below():
    ctx = {
        "system_tokens": 10000,
        "history_tokens": 30000,
        "retrieval_tokens": 40000,
        "user_tokens": 8996,
        "reserved_output_tokens": 1000,
    }
    result = validate_context_budget(ctx, max_context_tokens=100000, warning_threshold=0.90)
    assert result["total_allocated_tokens"] == 89996
    assert result["utilization"] == 0.9000
    assert result["raw_utilization"] == pytest.approx(0.89996)
    assert result["warning"] is False
    assert result["passed"] is True


def test_tc22_warning_threshold_zero():
    ctx = {
        "system_tokens": 0,
        "history_tokens": 0,
        "retrieval_tokens": 0,
        "user_tokens": 0,
        "reserved_output_tokens": 256,
    }
    result = validate_context_budget(ctx, warning_threshold=0)
    assert result["passed"] is True
    assert result["warning"] is True


def test_tc23_warning_threshold_one_below_capacity():
    result = validate_context_budget(BASE_CONTEXT, warning_threshold=1)
    assert result["passed"] is True
    assert result["warning"] is False


def test_tc24_custom_valid_context_configuration():
    ctx = {
        "system_tokens": 1000,
        "history_tokens": 2000,
        "retrieval_tokens": 4000,
        "user_tokens": 500,
        "reserved_output_tokens": 2000,
    }
    result = validate_context_budget(
        ctx,
        max_context_tokens=16384,
        min_reserved_output_tokens=1024,
        warning_threshold=0.50,
    )
    assert result["input_tokens"] == 7500
    assert result["total_allocated_tokens"] == 9500
    assert result["remaining_tokens"] == 6884
    assert result["overflow_tokens"] == 0
    assert result["passed"] is True
    assert result["warning"] is True


def test_exact_fraction_comparison_for_extreme_context_sizes():
    max_cap = 10**20
    ctx = {
        "system_tokens": max_cap - 1001,
        "history_tokens": 0,
        "retrieval_tokens": 0,
        "user_tokens": 0,
        "reserved_output_tokens": 1000,
    }
    # Total allocated is 10**20 - 1 (strictly less than 10**20, even though float rounds to 1.0)
    result = validate_context_budget(ctx, max_context_tokens=max_cap, warning_threshold=1.0)
    assert result["passed"] is True
    assert result["warning"] is False


# =========================================================
# Part B: Negative validation scenarios (TC12 - TC21)
# =========================================================

NEGATIVE_VALIDATION_SCENARIOS = [
        pytest.param(
            {"system_tokens": 100, "history_tokens": 100},
            {},
            id="TC12_missing_mandatory_field",
        ),
        pytest.param(
            {**BASE_CONTEXT, "history_tokens": -1},
            {},
            id="TC13_negative_token_count",
        ),
        pytest.param(
            {**BASE_CONTEXT, "system_tokens": True},
            {},
            id="TC14_boolean_token_count",
        ),
        pytest.param(
            {**BASE_CONTEXT, "user_tokens": 10.5},
            {},
            id="TC15_float_token_count",
        ),
        pytest.param("not_a_dict", {}, id="TC16a_string_context"),
        pytest.param(None, {}, id="TC16b_none_context"),
        pytest.param(
            BASE_CONTEXT,
            {"max_context_tokens": 0},
            id="TC17_max_context_capacity_zero",
        ),
        pytest.param(
            BASE_CONTEXT,
            {"min_reserved_output_tokens": 0},
            id="TC18_min_reserved_output_zero",
        ),
        pytest.param(
            BASE_CONTEXT,
            {"max_context_tokens": 1000, "min_reserved_output_tokens": 1001},
            id="TC19_min_reservation_exceeds_capacity",
        ),
        pytest.param(
            BASE_CONTEXT,
            {"warning_threshold": -0.01},
            id="TC20a_negative_warning_threshold",
        ),
        pytest.param(
            BASE_CONTEXT,
            {"warning_threshold": 1.01},
            id="TC20b_warning_threshold_above_1",
        ),
        pytest.param(
            BASE_CONTEXT,
            {"warning_threshold": True},
            id="TC20c_boolean_warning_threshold",
        ),
        pytest.param(
            BASE_CONTEXT,
            {"warning_threshold": "0.90"},
            id="TC20d_string_warning_threshold",
        ),
        pytest.param(
            BASE_CONTEXT,
            {"warning_threshold": 10**400},
            id="TC20e_huge_int_warning_threshold",
        ),
        pytest.param(
            BASE_CONTEXT,
            {"warning_threshold": float("nan")},
            id="TC21a_nan_warning_threshold",
        ),
        pytest.param(
            BASE_CONTEXT,
            {"warning_threshold": float("inf")},
            id="TC21b_inf_warning_threshold",
        ),
]


# =========================================================
# Part C: Additional contract & edge scenarios (TC25 - TC31)
# =========================================================

def test_tc25_boolean_maximum_context():
    with pytest.raises(ValueError):
        validate_context_budget(BASE_CONTEXT, max_context_tokens=True)


def test_tc26_float_minimum_reservation():
    with pytest.raises(ValueError):
        validate_context_budget(BASE_CONTEXT, min_reserved_output_tokens=256.5)


def test_tc27_extremely_large_allocation_utilization_overflow():
    huge_ctx = {
        "system_tokens": 10**400,
        "history_tokens": 0,
        "retrieval_tokens": 0,
        "user_tokens": 0,
        "reserved_output_tokens": 1000,
    }
    with pytest.raises(ValueError):
        validate_context_budget(huge_ctx)


def test_tc28_input_dictionary_immutability():
    ctx = copy.deepcopy(BASE_CONTEXT)
    snapshot = copy.deepcopy(ctx)
    validate_context_budget(ctx)
    assert ctx == snapshot


def test_tc29_warning_threshold_one_exact_capacity():
    exact_ctx = {
        "system_tokens": 2000,
        "history_tokens": 3000,
        "retrieval_tokens": 2000,
        "user_tokens": 192,
        "reserved_output_tokens": 1000,
    }
    result = validate_context_budget(exact_ctx, max_context_tokens=8192, warning_threshold=1.0)
    assert result["passed"] is True
    assert result["warning"] is True


def test_tc30_minimum_reservation_equals_capacity_with_zero_input():
    zero_in_ctx = {
        "system_tokens": 0,
        "history_tokens": 0,
        "retrieval_tokens": 0,
        "user_tokens": 0,
        "reserved_output_tokens": 1024,
    }
    result = validate_context_budget(
        zero_in_ctx,
        max_context_tokens=1024,
        min_reserved_output_tokens=1024,
    )
    assert result["input_tokens"] == 0
    assert result["passed"] is True


def test_tc31_required_output_contract_validation():
    result = validate_context_budget(BASE_CONTEXT)
    required_contract = {
        "metric": "context_budget_validation",
        "passed": True,
        "warning": False,
        "input_tokens": 5200,
        "reserved_output_tokens": 1000,
        "total_allocated_tokens": 6200,
        "max_context_tokens": 8192,
        "remaining_tokens": 1992,
        "overflow_tokens": 0,
        "utilization": 0.7568,
        "context_limit_passed": True,
        "output_reservation_passed": True,
        "failure_reasons": [],
        "reason": "Context budget validation passed.",
    }
    for key, expected_val in required_contract.items():
        assert key in result
        assert result[key] == expected_val


@pytest.mark.parametrize("context, kwargs", NEGATIVE_VALIDATION_SCENARIOS)
def test_negative_validation_scenarios(context, kwargs):
    with pytest.raises(ValueError):
        validate_context_budget(context, **kwargs)