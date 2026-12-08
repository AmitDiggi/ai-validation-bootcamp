import json

import pytest

from evaluators.evaluation_summary import (
    generate_evaluation_summary
)


# Part A: Valid evaluation scenarios (TC01 - TC05)

@pytest.mark.parametrize(
    "results, expected_summary",
    [
        # TC01: Valid six-result dataset
        pytest.param(
            [
                {"test_id": "TC01", "intent": "order_tracking", "score": 0.95, "passed": True},
                {"test_id": "TC02", "intent": "order_cancellation", "score": 0.65, "passed": False},
                {"test_id": "TC03", "intent": "refund", "score": 0.85, "passed": True},
                {"test_id": "TC04", "intent": "product_return", "score": 0.70, "passed": False},
                {"test_id": "TC05", "intent": "order_tracking", "score": 1.0, "passed": True},
                {"test_id": "TC06", "intent": "refund", "score": 0.90, "passed": True},
            ],
            {
                "total_tests": 6,
                "passed_tests": 4,
                "failed_tests": 2,
                "pass_percentage": 66.67,
                "average_score": 0.8417,
                "highest_score": 1.0,
                "lowest_score": 0.65,
                "failed_test_ids": ["TC02", "TC04"],
                "unique_intents": [
                    "order_cancellation",
                    "order_tracking",
                    "product_return",
                    "refund",
                ],
                "overall_status": "FAIL",
            },
            id="TC01_valid_six_result_dataset",
        ),
        # TC02: All test cases passed
        pytest.param(
            [
                {"test_id": "TC01", "intent": "refund", "score": 0.90, "passed": True},
                {"test_id": "TC02", "intent": "order_tracking", "score": 1.00, "passed": True},
            ],
            {
                "total_tests": 2,
                "passed_tests": 2,
                "failed_tests": 0,
                "pass_percentage": 100.0,
                "average_score": 0.95,
                "highest_score": 1.0,
                "lowest_score": 0.9,
                "failed_test_ids": [],
                "unique_intents": ["order_tracking", "refund"],
                "overall_status": "PASS",
            },
            id="TC02_all_test_cases_passed",
        ),
        # TC03: All test cases failed
        pytest.param(
            [
                {"test_id": "TC01", "intent": "refund", "score": 0.40, "passed": False},
                {"test_id": "TC02", "intent": "order_tracking", "score": 0.20, "passed": False},
            ],
            {
                "total_tests": 2,
                "passed_tests": 0,
                "failed_tests": 2,
                "pass_percentage": 0.0,
                "average_score": 0.3,
                "highest_score": 0.4,
                "lowest_score": 0.2,
                "failed_test_ids": ["TC01", "TC02"],
                "unique_intents": ["order_tracking", "refund"],
                "overall_status": "FAIL",
            },
            id="TC03_all_test_cases_failed",
        ),
        # TC04: Exactly 80% pass rate (4/5 passed -> PASS)
        pytest.param(
            [
                {"test_id": "TC01", "intent": "refund", "score": 0.90, "passed": True},
                {"test_id": "TC02", "intent": "refund", "score": 0.85, "passed": True},
                {"test_id": "TC03", "intent": "refund", "score": 0.80, "passed": True},
                {"test_id": "TC04", "intent": "refund", "score": 0.95, "passed": True},
                {"test_id": "TC05", "intent": "refund", "score": 0.50, "passed": False},
            ],
            {
                "total_tests": 5,
                "passed_tests": 4,
                "failed_tests": 1,
                "pass_percentage": 80.0,
                "average_score": 0.8,
                "highest_score": 0.95,
                "lowest_score": 0.5,
                "failed_test_ids": ["TC05"],
                "unique_intents": ["refund"],
                "overall_status": "PASS",
            },
            id="TC04_exactly_80_percent_pass_rate",
        ),
        # TC05: 60% pass rate (3/5 passed -> FAIL)
        pytest.param(
            [
                {"test_id": "TC01", "intent": "refund", "score": 0.90, "passed": True},
                {"test_id": "TC02", "intent": "refund", "score": 0.85, "passed": True},
                {"test_id": "TC03", "intent": "refund", "score": 0.80, "passed": True},
                {"test_id": "TC04", "intent": "refund", "score": 0.60, "passed": False},
                {"test_id": "TC05", "intent": "refund", "score": 0.50, "passed": False},
            ],
            {
                "total_tests": 5,
                "passed_tests": 3,
                "failed_tests": 2,
                "pass_percentage": 60.0,
                "average_score": 0.73,
                "highest_score": 0.9,
                "lowest_score": 0.5,
                "failed_test_ids": ["TC04", "TC05"],
                "unique_intents": ["refund"],
                "overall_status": "FAIL",
            },
            id="TC05_60_percent_pass_rate",
        ),
    ],
)
def test_generate_evaluation_summary_valid(results, expected_summary):
    summary = generate_evaluation_summary(results)
    print(json.dumps(summary, indent=4))
    assert summary == expected_summary


# Part B: Invalid input scenarios (TC06 - TC16)

@pytest.mark.parametrize(
    "invalid_results, expected_error",
    [
        # TC06: Empty list
        pytest.param(
            [],
            "non-empty list",
            id="TC06_empty_list",
        ),
        # TC07: None input
        pytest.param(
            None,
            "non-empty list",
            id="TC07_none_input",
        ),
        # TC08: Non-dictionary result
        pytest.param(
            ["not_a_dict"],
            "must be a dict",
            id="TC08_non_dictionary_result",
        ),
        # TC09: Missing required field
        pytest.param(
            [{"test_id": "TC01", "intent": "refund", "score": 0.90}],
            "must be a dict containing",
            id="TC09_missing_required_field",
        ),
        # TC10: Score greater than 1
        pytest.param(
            [{"test_id": "TC01", "intent": "refund", "score": 1.01, "passed": True}],
            "between 0.0 and 1.0",
            id="TC10_score_greater_than_1",
        ),
        # TC11: Negative score
        pytest.param(
            [{"test_id": "TC01", "intent": "refund", "score": -0.01, "passed": False}],
            "between 0.0 and 1.0",
            id="TC11_negative_score",
        ),
        # TC12: Boolean score
        pytest.param(
            [{"test_id": "TC01", "intent": "refund", "score": True, "passed": True}],
            "finite numeric value",
            id="TC12_boolean_score",
        ),
        # TC13a: NaN score
        pytest.param(
            [{"test_id": "TC01", "intent": "refund", "score": float("nan"), "passed": False}],
            "finite numeric value",
            id="TC13a_nan_score",
        ),
        # TC13b: Infinite score
        pytest.param(
            [{"test_id": "TC01", "intent": "refund", "score": float("inf"), "passed": True}],
            "finite numeric value",
            id="TC13b_infinite_score",
        ),
        # TC14: Integer instead of Boolean for 'passed'
        pytest.param(
            [{"test_id": "TC01", "intent": "refund", "score": 0.90, "passed": 1}],
            "must be a boolean value",
            id="TC14_integer_instead_of_boolean",
        ),
        # TC15: Duplicate test IDs
        pytest.param(
            [
                {"test_id": "TC01", "intent": "refund", "score": 0.90, "passed": True},
                {"test_id": "TC01", "intent": "order_tracking", "score": 0.85, "passed": True},
            ],
            "Duplicate test_id",
            id="TC15_duplicate_test_ids",
        ),
        # TC16a: Whitespace-only test_id
        pytest.param(
            [{"test_id": "   ", "intent": "refund", "score": 0.90, "passed": True}],
            "'test_id' must be a non-empty string",
            id="TC16a_whitespace_only_test_id",
        ),
        # TC16b: Whitespace-only intent
        pytest.param(
            [{"test_id": "TC01", "intent": "   \t ", "score": 0.90, "passed": True}],
            "'intent' must be a non-empty string",
            id="TC16b_whitespace_only_intent",
        ),
    ],
)
def test_generate_evaluation_summary_invalid(invalid_results, expected_error):
    with pytest.raises(ValueError, match=expected_error):
        generate_evaluation_summary(invalid_results)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))
