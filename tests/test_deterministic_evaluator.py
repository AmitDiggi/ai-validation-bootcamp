import json
import pytest

from evaluators.deterministic_evaluator import evaluate_deterministic_response


BASE_RESPONSE = "Customers can return products within 30 days of delivery."
BASE_REQUIRED = ["return", "30 days", "delivery"]
BASE_FORBIDDEN = ["90 days", "cannot return", "no refunds"]


def evaluate_and_print(*args):
    result = evaluate_deterministic_response(*args)
    print(json.dumps(result, indent=4))
    return result


# ==========================================
# Functional scenarios (TC01 - TC14)
# ==========================================

def test_tc01_all_required_keywords_present():
    result = evaluate_and_print(BASE_RESPONSE, BASE_REQUIRED, BASE_FORBIDDEN, 0.80)
    assert result == {
        "metric": "deterministic_evaluation",
        "passed": True,
        "score": 1.0,
        "raw_score": 1.0,
        "threshold": 0.8,
        "matched_keywords": ["return", "30 days", "delivery"],
        "missing_keywords": [],
        "detected_forbidden_keywords": [],
        "failure_reasons": [],
        "reason": "Deterministic evaluation passed.",
    }


def test_tc02_two_of_three_required_keywords():
    result = evaluate_and_print(
        "Customers can return products within 30 days.",
        BASE_REQUIRED,
        BASE_FORBIDDEN,
        0.80,
    )
    assert result["score"] == 0.6667
    assert result["passed"] is False
    assert result["matched_keywords"] == ["return", "30 days"]
    assert result["missing_keywords"] == ["delivery"]
    assert result["failure_reasons"] == ["Keyword score is below the acceptance threshold."]


def test_tc03_no_required_keywords_present():
    result = evaluate_and_print(
        "The weather is sunny today.",
        BASE_REQUIRED,
        BASE_FORBIDDEN,
        0.80,
    )
    assert result["score"] == 0.0
    assert result["passed"] is False
    assert result["matched_keywords"] == []
    assert result["missing_keywords"] == BASE_REQUIRED


def test_tc04_mixed_case_response_and_keywords():
    result = evaluate_and_print(
        "CUSTOMERS CAN RETURN PRODUCTS WITHIN 30 DAYS OF DELIVERY.",
        ["Return", "30 DAYS", "DeLiVeRy"],
        BASE_FORBIDDEN,
        0.80,
    )
    assert result["score"] == 1.0
    assert result["passed"] is True
    assert result["matched_keywords"] == ["Return", "30 DAYS", "DeLiVeRy"]


def test_tc05_all_required_plus_forbidden_keyword():
    result = evaluate_and_print(
        "Customers cannot return products within 30 days of delivery.",
        BASE_REQUIRED,
        BASE_FORBIDDEN,
        0.80,
    )
    assert result["score"] == 1.0
    assert result["raw_score"] == 1.0
    assert result["passed"] is False
    assert result["detected_forbidden_keywords"] == ["cannot return"]
    assert result["failure_reasons"] == ["Forbidden keywords detected."]
    assert result["reason"] == "Deterministic evaluation failed."


def test_tc06_partial_coverage_plus_forbidden_keyword():
    result = evaluate_and_print(
        "Customers cannot return products.",
        BASE_REQUIRED,
        BASE_FORBIDDEN,
        0.80,
    )
    assert result["passed"] is False
    assert result["failure_reasons"] == [
        "Keyword score is below the acceptance threshold.",
        "Forbidden keywords detected.",
    ]


def test_tc07_multiple_forbidden_keywords_present():
    result = evaluate_and_print(
        "Customers cannot return products after 90 days; no refunds issued.",
        BASE_REQUIRED,
        BASE_FORBIDDEN,
        0.80,
    )
    assert result["passed"] is False
    assert result["detected_forbidden_keywords"] == ["90 days", "cannot return", "no refunds"]


def test_tc08_empty_forbidden_keyword_list():
    result = evaluate_and_print(BASE_RESPONSE, BASE_REQUIRED, [], 0.80)
    assert result["passed"] is True
    assert result["detected_forbidden_keywords"] == []


def test_tc09_score_exactly_equals_threshold():
    result = evaluate_and_print(
        "Customers can return products.",
        ["return", "delivery"],
        BASE_FORBIDDEN,
        0.50,
    )
    assert result["raw_score"] == 0.5
    assert result["passed"] is True


def test_tc10_threshold_zero_no_matches_or_forbidden():
    result = evaluate_and_print(
        "Unrelated text.",
        BASE_REQUIRED,
        BASE_FORBIDDEN,
        0.0,
    )
    assert result["score"] == 0.0
    assert result["passed"] is True


def test_tc11_threshold_zero_forbidden_keyword_detected():
    result = evaluate_and_print(
        "There are no refunds available.",
        BASE_REQUIRED,
        BASE_FORBIDDEN,
        0.0,
    )
    assert result["passed"] is False
    assert result["failure_reasons"] == [
        "Forbidden keywords detected.",
    ]


def test_tc12_threshold_one_complete_coverage():
    result = evaluate_and_print(BASE_RESPONSE, BASE_REQUIRED, BASE_FORBIDDEN, 1.0)
    assert result["passed"] is True


def test_tc13_two_of_three_matches_threshold_0_6667():
    # Raw score is 2/3 (0.666666...), which is strictly less than 0.6667
    result = evaluate_and_print(
        "Customers can return products within 30 days.",
        BASE_REQUIRED,
        BASE_FORBIDDEN,
        0.6667,
    )
    assert result["score"] == 0.6667
    assert result["passed"] is False


def test_tc14_required_keywords_with_surrounding_whitespace():
    keywords_with_spaces = ["  return  ", " 30 days\t", "\ndelivery "]
    result = evaluate_and_print(
        BASE_RESPONSE,
        keywords_with_spaces,
        BASE_FORBIDDEN,
        0.80,
    )
    assert result["passed"] is True
    assert result["matched_keywords"] == keywords_with_spaces


# ==========================================
# Negative validation scenarios (TC15 - TC31)
# ==========================================

@pytest.mark.parametrize(
    "response, required, forbidden, threshold",
    [
        pytest.param("", BASE_REQUIRED, BASE_FORBIDDEN, 0.80, id="TC15_empty_response"),
        pytest.param("   \t\n  ", BASE_REQUIRED, BASE_FORBIDDEN, 0.80, id="TC16_whitespace_response"),
        pytest.param(None, BASE_REQUIRED, BASE_FORBIDDEN, 0.80, id="TC17a_none_response"),
        pytest.param(123, BASE_REQUIRED, BASE_FORBIDDEN, 0.80, id="TC17b_int_response"),
        pytest.param(BASE_RESPONSE, [], BASE_FORBIDDEN, 0.80, id="TC18_empty_required_list"),
        pytest.param(BASE_RESPONSE, "return", BASE_FORBIDDEN, 0.80, id="TC19a_required_not_list"),
        pytest.param(BASE_RESPONSE, ["return", 123], BASE_FORBIDDEN, 0.80, id="TC19b_required_int_item"),
        pytest.param(BASE_RESPONSE, ["return", "   "], BASE_FORBIDDEN, 0.80, id="TC20_whitespace_keyword"),
        pytest.param(BASE_RESPONSE, BASE_REQUIRED, None, 0.80, id="TC21a_forbidden_none"),
        pytest.param(BASE_RESPONSE, BASE_REQUIRED, "90 days", 0.80, id="TC21b_forbidden_string"),
        pytest.param(BASE_RESPONSE, BASE_REQUIRED, ["90 days", "  "], 0.80, id="TC22a_forbidden_whitespace"),
        pytest.param(BASE_RESPONSE, BASE_REQUIRED, [123], 0.80, id="TC22b_forbidden_non_string"),
        pytest.param(BASE_RESPONSE, BASE_REQUIRED, BASE_FORBIDDEN, True, id="TC23_bool_threshold"),
        pytest.param(BASE_RESPONSE, BASE_REQUIRED, BASE_FORBIDDEN, "0.80", id="TC24_string_threshold"),
        pytest.param(BASE_RESPONSE, BASE_REQUIRED, BASE_FORBIDDEN, -0.01, id="TC25_negative_threshold"),
        pytest.param(BASE_RESPONSE, BASE_REQUIRED, BASE_FORBIDDEN, 1.01, id="TC26_threshold_above_1"),
        pytest.param(BASE_RESPONSE, BASE_REQUIRED, BASE_FORBIDDEN, float("nan"), id="TC27a_nan_threshold"),
        pytest.param(BASE_RESPONSE, BASE_REQUIRED, BASE_FORBIDDEN, float("inf"), id="TC27b_inf_threshold"),
        pytest.param(BASE_RESPONSE, BASE_REQUIRED, BASE_FORBIDDEN, 10**400, id="TC28_large_int_threshold"),
        pytest.param(BASE_RESPONSE, ["Return", " return "], BASE_FORBIDDEN, 0.80, id="TC29_duplicate_required"),
        pytest.param(BASE_RESPONSE, BASE_REQUIRED, ["90 Days", " 90 days "], 0.80, id="TC30_duplicate_forbidden"),
        pytest.param(BASE_RESPONSE, ["return", "delivery"], [" Return "], 0.80, id="TC31_conflicting_keywords"),
    ],
)
def test_negative_validation_scenarios(response, required, forbidden, threshold):
    with pytest.raises(ValueError):
        evaluate_deterministic_response(response, required, forbidden, threshold)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))
