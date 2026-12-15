# """Comprehensive pytest suite for PromptResponseEvaluator covering TC01-TC100."""

from __future__ import annotations

import copy
import math
import pytest

from evaluators.prompt_response_evaluator import (
    MAX_NESTING_DEPTH,
    PromptResponseEvaluator,
)


@pytest.fixture
def evaluator() -> PromptResponseEvaluator:
    """Provide a fresh PromptResponseEvaluator instance."""
    return PromptResponseEvaluator()


def _expected_invalid_json_report() -> dict:
    """Return the exact 13-field dictionary expected for any invalid JSON response."""
    return {
        "metric": "prompt_response_evaluation",
        "passed": False,
        "parsed_response": None,
        "missing_fields": [],
        "invalid_field_types": {},
        "extra_fields": [],
        "matched_required_phrases": [],
        "missing_required_phrases": [],
        "detected_forbidden_phrases": [],
        "value_mismatches": {},
        "gates": {
            "json_format_passed": False,
            "schema_passed": None,
            "required_phrases_passed": None,
            "forbidden_phrases_passed": None,
            "expected_values_passed": None,
        },
        "failure_reasons": ["Response is not a valid JSON object."],
        "reason": "Prompt response evaluation failed.",
    }


# ---------------------------------------------------------------------------
# Group A — Positive and Baseline (TC01 - TC10)
# ---------------------------------------------------------------------------


def test_tc01_valid_baseline_response_exact_contract(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC01: Valid baseline response asserts exact 13-field contract and all five gates."""
    response = (
        '{"answer": "You can return items within 30 days with a valid receipt.", '
        '"intent": "RETURN", "eligible": true, "extra_note": "ok"}'
    )
    result = evaluator.evaluate(
        response=response,
        required_fields={"answer": str, "intent": str, "eligible": bool},
        required_phrases=["30 days", "valid receipt"],
        forbidden_phrases=["guaranteed refund"],
        expected_values={"intent": "RETURN", "eligible": True},
    )

    assert result == {
        "metric": "prompt_response_evaluation",
        "passed": True,
        "parsed_response": {
            "answer": "You can return items within 30 days with a valid receipt.",
            "intent": "RETURN",
            "eligible": True,
            "extra_note": "ok",
        },
        "missing_fields": [],
        "invalid_field_types": {},
        "extra_fields": ["extra_note"],
        "matched_required_phrases": ["30 days", "valid receipt"],
        "missing_required_phrases": [],
        "detected_forbidden_phrases": [],
        "value_mismatches": {},
        "gates": {
            "json_format_passed": True,
            "schema_passed": True,
            "required_phrases_passed": True,
            "forbidden_phrases_passed": True,
            "expected_values_passed": True,
        },
        "failure_reasons": [],
        "reason": "Prompt response evaluation passed.",
    }


def test_tc02_only_answer_field(evaluator: PromptResponseEvaluator) -> None:
    """TC02: Minimal schema containing only the mandatory answer field."""
    result = evaluator.evaluate(
        response='{"answer": "Your order has been confirmed."}',
        required_fields={"answer": str},
        required_phrases=["confirmed"],
        forbidden_phrases=["cancelled"],
        expected_values={"answer": "Your order has been confirmed."},
    )

    assert result["passed"] is True
    assert result["gates"] == {
        "json_format_passed": True,
        "schema_passed": True,
        "required_phrases_passed": True,
        "forbidden_phrases_passed": True,
        "expected_values_passed": True,
    }
    assert result["failure_reasons"] == []


def test_tc03_all_six_supported_types_in_one_response(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC03: Single response containing all six supported schema types (str, int, float, bool, list, dict)."""
    response = (
        '{"answer": "Order summary ready.", '
        '"count": 3, '
        '"total": 49.95, '
        '"express": true, '
        '"tags": ["priority", "fragile"], '
        '"metadata": {"warehouse": "BLR-1"}}'
    )
    result = evaluator.evaluate(
        response=response,
        required_fields={
            "answer": str,
            "count": int,
            "total": float,
            "express": bool,
            "tags": list,
            "metadata": dict,
        },
        required_phrases=["summary"],
        forbidden_phrases=[],
        expected_values={
            "count": 3,
            "total": 49.95,
            "express": True,
            "tags": ["priority", "fragile"],
            "metadata": {"warehouse": "BLR-1"},
        },
    )

    assert result["passed"] is True
    assert result["invalid_field_types"] == {}
    assert result["gates"]["schema_passed"] is True
    assert result["gates"]["expected_values_passed"] is True


def test_tc04_empty_required_phrases(evaluator: PromptResponseEvaluator) -> None:
    """TC04: Empty required_phrases list explicitly passes required_phrases_passed gate."""
    result = evaluator.evaluate(
        response='{"answer": "General policy response."}',
        required_fields={"answer": str},
        required_phrases=[],
        forbidden_phrases=["prohibited"],
        expected_values={},
    )

    assert result["passed"] is True
    assert result["gates"]["required_phrases_passed"] is True
    assert result["matched_required_phrases"] == []
    assert result["missing_required_phrases"] == []


def test_tc05_empty_forbidden_phrases(evaluator: PromptResponseEvaluator) -> None:
    """TC05: Empty forbidden_phrases list explicitly passes forbidden_phrases_passed gate."""
    result = evaluator.evaluate(
        response='{"answer": "General policy response."}',
        required_fields={"answer": str},
        required_phrases=["policy"],
        forbidden_phrases=[],
        expected_values={},
    )

    assert result["passed"] is True
    assert result["gates"]["forbidden_phrases_passed"] is True
    assert result["detected_forbidden_phrases"] == []


def test_tc06_empty_expected_values(evaluator: PromptResponseEvaluator) -> None:
    """TC06: Empty expected_values dict explicitly passes expected_values_passed gate."""
    result = evaluator.evaluate(
        response='{"answer": "Policy response.", "code": 200}',
        required_fields={"answer": str, "code": int},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={},
    )

    assert result["passed"] is True
    assert result["gates"]["expected_values_passed"] is True
    assert result["value_mismatches"] == {}


def test_tc07_default_extra_fields_allowed(evaluator: PromptResponseEvaluator) -> None:
    """TC07: Extra fields are allowed by default and recorded in response insertion order."""
    result = evaluator.evaluate(
        response='{"answer": "Hello", "confidence": 0.95, "trace_id": "t-1"}',
        required_fields={"answer": str},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={},
    )

    assert result["passed"] is True
    assert result["gates"]["schema_passed"] is True
    assert result["extra_fields"] == ["confidence", "trace_id"]


def test_tc08_explicit_true_for_allow_extra_fields(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC08: Explicit allow_extra_fields=True accepts undeclared fields."""
    result = evaluator.evaluate(
        response='{"answer": "Hello", "debug_info": {"latency_ms": 12}}',
        required_fields={"answer": str},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={},
        allow_extra_fields=True,
    )

    assert result["passed"] is True
    assert result["gates"]["schema_passed"] is True
    assert result["extra_fields"] == ["debug_info"]


def test_tc09_explicit_false_allow_extra_fields_with_no_extras(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC09: Explicit allow_extra_fields=False passes when response has only declared fields."""
    result = evaluator.evaluate(
        response='{"answer": "Exact match", "status": "OK"}',
        required_fields={"answer": str, "status": str},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={"status": "OK"},
        allow_extra_fields=False,
    )

    assert result["passed"] is True
    assert result["gates"]["schema_passed"] is True
    assert result["extra_fields"] == []


def test_tc10_empty_string_answer_allowed(evaluator: PromptResponseEvaluator) -> None:
    """TC10: Empty string in answer field is valid when no required phrases are demanded."""
    result = evaluator.evaluate(
        response='{"answer": ""}',
        required_fields={"answer": str},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={},
    )

    assert result["passed"] is True
    assert result["gates"] == {
        "json_format_passed": True,
        "schema_passed": True,
        "required_phrases_passed": True,
        "forbidden_phrases_passed": True,
        "expected_values_passed": True,
    }


# ---------------------------------------------------------------------------
# Group B — Strict JSON Parsing (TC11 - TC30)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_response",
    [
        pytest.param("Hello customer", id="TC11_plain_text"),
        pytest.param("", id="TC12_empty_response"),
        pytest.param("   \t\r\n  ", id="TC13_whitespace_only"),
        pytest.param('{"answer": "Hello",}', id="TC14_trailing_comma"),
        pytest.param("{'answer': 'Hello'}", id="TC15_single_quotes"),
        pytest.param('{answer: "Hello"}', id="TC16_unquoted_key"),
        pytest.param('{"answer": "Unclosed}', id="TC17_unclosed_string"),
        pytest.param('```json\n{"answer": "Hello"}\n```', id="TC18_markdown_json_fence"),
        pytest.param('```\n{"answer": "Hello"}\n```', id="TC19_markdown_plain_fence"),
        pytest.param('Here is JSON: {"answer": "Hello"}', id="TC20_prose_prefix"),
        pytest.param('{"answer":"First"}{"answer":"Second"}', id="TC21_concatenated_objects"),
        pytest.param('["answer", "not an object"]', id="TC22_json_array_root"),
        pytest.param('"just a json string"', id="TC23_json_string_root"),
        pytest.param("12345", id="TC24_json_number_root"),
        pytest.param("true", id="TC25_json_bool_root"),
        pytest.param("null", id="TC26_json_null_root"),
        pytest.param('{"answer":"Ok","data":{"score":1e400}}', id="TC27_nested_overflow_float"),
        pytest.param('{"answer": "First", "answer": "Second"}', id="TC28_duplicate_top_level_key"),
        pytest.param(
            '{"answer": "Ok", "meta": {"flag": true, "flag": false}}',
            id="TC29_duplicate_nested_key",
        ),
        pytest.param(
            '{"answer":"Ok","items":[{"id":1,"id":2}]}',
            id="TC30_duplicate_key_inside_array_object",
        ),
        pytest.param('{"answer": "Ok", "score": NaN}', id="TC30a_nan"),
        pytest.param('{"answer": "Ok", "score": Infinity}', id="TC30b_infinity"),
        pytest.param('{"answer": "Ok", "score": -Infinity}', id="TC30c_neg_infinity"),
        pytest.param('{"answer": "Ok", "nested": [1, NaN]}', id="TC30d_nested_nan"),
        pytest.param('{"answer": "Ok", "huge": 1e400}', id="TC30e_top_level_overflow_float"),
        pytest.param('\u00a0{"answer": "Hello"}\u00a0', id="TC30f_non_rfc8259_nbsp"),
    ],
)
def test_strict_json_parsing_rejections_with_non_empty_config(
    evaluator: PromptResponseEvaluator, bad_response: str
) -> None:
    """TC11-TC30: Invalid JSON inputs must match the exact 13-field failure report even with non-empty rules."""
    result = evaluator.evaluate(
        response=bad_response,
        required_fields={"answer": str, "eligible": bool},
        required_phrases=["30 days"],
        forbidden_phrases=["guaranteed"],
        expected_values={"eligible": True},
    )

    assert result == _expected_invalid_json_report()


def test_rfc8259_surrounding_whitespace_accepted(
    evaluator: PromptResponseEvaluator,
) -> None:
    """Standard RFC 8259 whitespace (space, tab, CR, LF) around JSON object is accepted."""
    result = evaluator.evaluate(
        response=' \t\r\n {"answer": "Valid response"} \r\n\t ',
        required_fields={"answer": str},
        required_phrases=["valid"],
        forbidden_phrases=[],
        expected_values={},
    )
    assert result["passed"] is True
    assert result["gates"]["json_format_passed"] is True


# ---------------------------------------------------------------------------
# Group C — Schema Validation (TC31 - TC42)
# ---------------------------------------------------------------------------


def test_tc31_isolated_single_missing_field(evaluator: PromptResponseEvaluator) -> None:
    """TC31: Single missing required field fails schema_passed with exact failure reason."""
    result = evaluator.evaluate(
        response='{"answer": "Present"}',
        required_fields={"answer": str, "order_id": str},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={},
    )

    assert result["passed"] is False
    assert result["gates"]["schema_passed"] is False
    assert result["missing_fields"] == ["order_id"]
    assert result["invalid_field_types"] == {}
    assert result["extra_fields"] == []
    assert result["failure_reasons"] == ["Response schema validation failed."]


def test_tc32_multiple_missing_fields_preserve_schema_order(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC32: Multiple missing fields are reported in required_fields declaration order."""
    result = evaluator.evaluate(
        response='{"answer": "Present"}',
        required_fields={"answer": str, "z_field": int, "a_field": bool},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={},
    )

    assert result["passed"] is False
    assert result["gates"]["schema_passed"] is False
    assert result["missing_fields"] == ["z_field", "a_field"]


@pytest.mark.parametrize(
    ("declared_type", "json_literal", "expected_pass", "actual_type"),
    [
        pytest.param(int, "10", True, "int", id="valid_int"),
        pytest.param(str, "123", False, "int", id="TC33_int_instead_of_str"),
        pytest.param(int, "true", False, "bool", id="TC34_bool_true_instead_of_int"),
        pytest.param(int, "false", False, "bool", id="TC34b_bool_false_instead_of_int"),
        pytest.param(int, "10.0", False, "float", id="TC35_float_instead_of_int"),
        pytest.param(float, "10.5", True, "float", id="valid_float"),
        pytest.param(float, "10", False, "int", id="TC36_int_instead_of_float"),
        pytest.param(bool, "false", True, "bool", id="valid_bool"),
        pytest.param(bool, "0", False, "int", id="TC37_int_instead_of_bool"),
        pytest.param(bool, '"false"', False, "str", id="TC37b_str_instead_of_bool"),
        pytest.param(list, "[]", True, "list", id="valid_list"),
        pytest.param(list, "{}", False, "dict", id="TC38_dict_instead_of_list"),
        pytest.param(dict, "{}", True, "dict", id="valid_dict"),
        pytest.param(dict, "[]", False, "list", id="TC39_list_instead_of_dict"),
        pytest.param(str, '""', True, "str", id="valid_empty_str"),
        pytest.param(str, "null", False, "NoneType", id="null_instead_of_str"),
    ],
)
def test_strict_python_type_checks_tc33_to_tc39(
    evaluator: PromptResponseEvaluator,
    declared_type: type,
    json_literal: str,
    expected_pass: bool,
    actual_type: str,
) -> None:
    """TC33-TC39: Schema validation enforces strict type identity and reports exact expected/actual types."""
    response = f'{{"answer": "ok", "target": {json_literal}}}'
    result = evaluator.evaluate(
        response=response,
        required_fields={"answer": str, "target": declared_type},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={},
    )

    assert result["gates"]["schema_passed"] is expected_pass
    assert result["passed"] is expected_pass
    if expected_pass:
        assert result["invalid_field_types"] == {}
    else:
        assert result["invalid_field_types"] == {
            "target": {
                "expected": declared_type.__name__,
                "actual": actual_type,
            }
        }


def test_tc40_single_disallowed_extra_field(evaluator: PromptResponseEvaluator) -> None:
    """TC40: Single disallowed extra field fails schema_passed."""
    result = evaluator.evaluate(
        response='{"answer": "Hello", "confidence": 0.95}',
        required_fields={"answer": str},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={},
        allow_extra_fields=False,
    )

    assert result["passed"] is False
    assert result["gates"]["schema_passed"] is False
    assert result["extra_fields"] == ["confidence"]
    assert result["failure_reasons"] == ["Response schema validation failed."]


def test_tc41_multiple_disallowed_extra_fields_preserve_response_order(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC41: Multiple disallowed extra fields preserve response key order (not alphabetical)."""
    result = evaluator.evaluate(
        response='{"answer": "Hello", "zebra": 1, "alpha": 2, "middle": 3}',
        required_fields={"answer": str},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={},
        allow_extra_fields=False,
    )

    assert result["passed"] is False
    assert result["gates"]["schema_passed"] is False
    assert result["extra_fields"] == ["zebra", "alpha", "middle"]
    assert result["failure_reasons"] == ["Response schema validation failed."]


def test_tc42_combined_schema_violations_single_failure_reason(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC42: Missing field, invalid type, and disallowed extra field together produce one schema reason."""
    result = evaluator.evaluate(
        response='{"answer": "Valid answer text", "count": "not_an_int", "unexpected": true}',
        required_fields={"answer": str, "count": int, "missing_col": str},
        required_phrases=["valid answer"],
        forbidden_phrases=["forbidden"],
        expected_values={},
        allow_extra_fields=False,
    )

    assert result["passed"] is False
    assert result["gates"] == {
        "json_format_passed": True,
        "schema_passed": False,
        "required_phrases_passed": True,
        "forbidden_phrases_passed": True,
        "expected_values_passed": True,
    }
    assert result["missing_fields"] == ["missing_col"]
    assert result["invalid_field_types"] == {
        "count": {"expected": "int", "actual": "str"}
    }
    assert result["extra_fields"] == ["unexpected"]
    assert result["failure_reasons"] == ["Response schema validation failed."]


# ---------------------------------------------------------------------------
# Group D — Phrase Evaluation (TC43 - TC55)
# ---------------------------------------------------------------------------


def test_tc43_tc44_single_missing_and_case_insensitive_required_phrases(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC43 & TC44: Case-insensitive matching works and single missing required phrase fails gate."""
    result = evaluator.evaluate(
        response='{"answer": "Returns are accepted within THIRTY DAYS."}',
        required_fields={"answer": str},
        required_phrases=["thirty days", "original packaging"],
        forbidden_phrases=[],
        expected_values={},
    )

    assert result["passed"] is False
    assert result["gates"]["required_phrases_passed"] is False
    assert result["gates"]["forbidden_phrases_passed"] is True
    assert result["matched_required_phrases"] == ["thirty days"]
    assert result["missing_required_phrases"] == ["original packaging"]
    assert result["failure_reasons"] == [
        "Required phrases are missing from the answer."
    ]


def test_tc45_multiple_missing_required_phrases(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC45: Multiple missing required phrases are reported in normalized declaration order."""
    result = evaluator.evaluate(
        response='{"answer": "Thank you for contacting customer support."}',
        required_fields={"answer": str},
        required_phrases=["30 days", "valid receipt", "original condition"],
        forbidden_phrases=[],
        expected_values={},
    )

    assert result["passed"] is False
    assert result["gates"]["required_phrases_passed"] is False
    assert result["matched_required_phrases"] == []
    assert result["missing_required_phrases"] == [
        "30 days",
        "valid receipt",
        "original condition",
    ]
    assert result["failure_reasons"] == [
        "Required phrases are missing from the answer."
    ]


def test_tc46_isolated_forbidden_phrase_failure(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC46: Isolated forbidden phrase detection fails forbidden_phrases_passed while other gates pass."""
    result = evaluator.evaluate(
        response='{"answer": "Returns within 30 days with guaranteed refund."}',
        required_fields={"answer": str},
        required_phrases=["30 days"],
        forbidden_phrases=["guaranteed refund"],
        expected_values={},
    )

    assert result["passed"] is False
    assert result["gates"] == {
        "json_format_passed": True,
        "schema_passed": True,
        "required_phrases_passed": True,
        "forbidden_phrases_passed": False,
        "expected_values_passed": True,
    }
    assert result["detected_forbidden_phrases"] == ["guaranteed refund"]
    assert result["failure_reasons"] == [
        "Forbidden phrases are present in the answer."
    ]


def test_tc47_multiple_detected_forbidden_phrases(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC47: Multiple forbidden phrases present in answer are all reported."""
    result = evaluator.evaluate(
        response='{"answer": "We offer a guaranteed refund and no questions asked policy."}',
        required_fields={"answer": str},
        required_phrases=[],
        forbidden_phrases=["guaranteed refund", "unused phrase", "no questions asked"],
        expected_values={},
    )

    assert result["passed"] is False
    assert result["gates"]["forbidden_phrases_passed"] is False
    assert result["detected_forbidden_phrases"] == [
        "guaranteed refund",
        "no questions asked",
    ]
    assert result["failure_reasons"] == [
        "Forbidden phrases are present in the answer."
    ]


def test_tc48_both_phrase_gates_fail_with_exact_diagnostics(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC48: Simultaneous missing required and detected forbidden phrases report both gates independently."""
    result = evaluator.evaluate(
        response='{"answer": "All sales have a guaranteed refund."}',
        required_fields={"answer": str},
        required_phrases=["30 days", "receipt"],
        forbidden_phrases=["guaranteed refund"],
        expected_values={},
    )

    assert result["passed"] is False
    assert result["gates"]["required_phrases_passed"] is False
    assert result["gates"]["forbidden_phrases_passed"] is False
    assert result["matched_required_phrases"] == []
    assert result["missing_required_phrases"] == ["30 days", "receipt"]
    assert result["detected_forbidden_phrases"] == ["guaranteed refund"]
    assert result["failure_reasons"] == [
        "Required phrases are missing from the answer.",
        "Forbidden phrases are present in the answer.",
    ]


def test_tc49_phrase_present_only_outside_answer(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC49: Phrase gates evaluate only the 'answer' field and ignore other JSON fields."""
    result = evaluator.evaluate(
        response=(
            '{"answer": "Please contact support for assistance.", '
            '"internal_notes": "30 days return policy; guaranteed refund"}'
        ),
        required_fields={"answer": str, "internal_notes": str},
        required_phrases=["30 days"],
        forbidden_phrases=["guaranteed refund"],
        expected_values={},
    )

    assert result["passed"] is False
    assert result["gates"]["required_phrases_passed"] is False
    assert result["gates"]["forbidden_phrases_passed"] is True
    assert result["missing_required_phrases"] == ["30 days"]
    assert result["detected_forbidden_phrases"] == []


def test_tc50_missing_or_non_string_answer_skips_phrase_gates(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC50: Missing or non-string 'answer' sets both phrase gates to None without phrase failure reasons."""
    result = evaluator.evaluate(
        response='{"answer": 404, "intent": "RETURN"}',
        required_fields={"answer": str, "intent": str},
        required_phrases=["30 days"],
        forbidden_phrases=["guaranteed"],
        expected_values={"intent": "RETURN"},
    )

    assert result["passed"] is False
    assert result["gates"] == {
        "json_format_passed": True,
        "schema_passed": False,
        "required_phrases_passed": None,
        "forbidden_phrases_passed": None,
        "expected_values_passed": True,
    }
    assert result["matched_required_phrases"] == []
    assert result["missing_required_phrases"] == []
    assert result["detected_forbidden_phrases"] == []
    assert result["failure_reasons"] == ["Response schema validation failed."]


def test_tc51_duplicate_required_phrases_deduplicated(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC51: Duplicate normalized required phrases are deduplicated preserving first-seen order."""
    result = evaluator.evaluate(
        response='{"answer": "Your RETURN window is THIRTY DAYS from delivery."}',
        required_fields={"answer": str},
        required_phrases=["Thirty Days", "  thirty days  ", "RETURN"],
        forbidden_phrases=[],
        expected_values={},
    )

    assert result["passed"] is True
    assert result["matched_required_phrases"] == ["thirty days", "return"]


def test_tc52_duplicate_forbidden_phrases_deduplicated_when_detected(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC52: Duplicate normalized forbidden phrases are deduplicated when detected in answer."""
    result = evaluator.evaluate(
        response='{"answer": "Strictly no refunds on clearance items."}',
        required_fields={"answer": str},
        required_phrases=[],
        forbidden_phrases=["No Refunds", "  no refunds  "],
        expected_values={},
    )

    assert result["passed"] is False
    assert result["gates"]["forbidden_phrases_passed"] is False
    assert result["detected_forbidden_phrases"] == ["no refunds"]
    assert result["failure_reasons"] == [
        "Forbidden phrases are present in the answer."
    ]


def test_tc53_unicode_casefold_matching(evaluator: PromptResponseEvaluator) -> None:
    """TC53: Unicode casefolding matches 'Straße' against 'STRASSE' (which str.lower() fails)."""
    result = evaluator.evaluate(
        response='{"answer": "Lieferung an die Hauptstraße in Berlin."}',
        required_fields={"answer": str},
        required_phrases=["HAUPTSTRASSE"],
        forbidden_phrases=[],
        expected_values={},
    )

    assert result["passed"] is True
    assert result["gates"]["required_phrases_passed"] is True
    assert result["matched_required_phrases"] == ["hauptstrasse"]


# ---------------------------------------------------------------------------
# Group E — Expected Business Values (TC56 - TC66)
# ---------------------------------------------------------------------------


def test_tc56_string_value_mismatch(evaluator: PromptResponseEvaluator) -> None:
    """TC56: String business value mismatch ('RETURN' vs 'REFUND')."""
    result = evaluator.evaluate(
        response='{"answer": "Done", "intent": "REFUND"}',
        required_fields={"answer": str, "intent": str},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={"intent": "RETURN"},
    )

    assert result["passed"] is False
    assert result["gates"]["schema_passed"] is True
    assert result["gates"]["expected_values_passed"] is False
    assert result["value_mismatches"] == {
        "intent": {"expected": "RETURN", "actual": "REFUND"}
    }
    assert result["failure_reasons"] == ["Expected field values do not match."]


def test_tc57_expected_value_when_field_missing(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC57: Missing field referenced in expected_values reports actual=None."""
    result = evaluator.evaluate(
        response='{"answer": "Done"}',
        required_fields={"answer": str, "eligible": bool},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={"eligible": True},
    )

    assert result["passed"] is False
    assert result["gates"]["schema_passed"] is False
    assert result["gates"]["expected_values_passed"] is False
    mismatch = result["value_mismatches"]["eligible"]
    assert mismatch["expected"] is True
    assert mismatch["actual"] is None


def test_tc58_tc59_strict_bool_vs_int_mismatches(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC58 & TC59: Strict equality rejects True==1 and False==0 with exact types."""
    result = evaluator.evaluate(
        response='{"answer": "Done", "flag_a": 1, "flag_b": 0}',
        required_fields={"answer": str, "flag_a": bool, "flag_b": bool},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={"flag_a": True, "flag_b": False},
    )

    assert result["passed"] is False
    assert result["gates"]["expected_values_passed"] is False

    mismatch_a = result["value_mismatches"]["flag_a"]
    assert mismatch_a["expected"] is True
    assert type(mismatch_a["actual"]) is int
    assert mismatch_a["actual"] == 1

    mismatch_b = result["value_mismatches"]["flag_b"]
    assert mismatch_b["expected"] is False
    assert type(mismatch_b["actual"]) is int
    assert mismatch_b["actual"] == 0


def test_tc60_strict_int_vs_float_mismatch(evaluator: PromptResponseEvaluator) -> None:
    """TC60: Strict equality rejects 1 vs 1.0 even though Python 1 == 1.0 is True."""
    result = evaluator.evaluate(
        response='{"answer": "Done", "count": 1.0}',
        required_fields={"answer": str, "count": int},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={"count": 1},
    )

    assert result["passed"] is False
    assert result["gates"]["expected_values_passed"] is False
    mismatch = result["value_mismatches"]["count"]
    assert type(mismatch["expected"]) is int
    assert mismatch["expected"] == 1
    assert type(mismatch["actual"]) is float
    assert mismatch["actual"] == 1.0


def test_tc61_tc62_tc63_list_order_and_nested_strict_types(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC61-TC63: List comparison is order-sensitive, enforces strict element types, and asserts gates."""
    # TC61: Exact list match passes
    ok_res = evaluator.evaluate(
        response='{"answer": "Ok", "items": [1, 2]}',
        required_fields={"answer": str, "items": list},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={"items": [1, 2]},
    )
    assert ok_res["passed"] is True
    assert ok_res["gates"]["schema_passed"] is True
    assert ok_res["gates"]["expected_values_passed"] is True
    assert ok_res["value_mismatches"] == {}

    # TC62: Reordered list [2, 1] != [1, 2]
    order_res = evaluator.evaluate(
        response='{"answer": "Ok", "items": [2, 1]}',
        required_fields={"answer": str, "items": list},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={"items": [1, 2]},
    )
    assert order_res["passed"] is False
    assert order_res["gates"]["schema_passed"] is True
    assert order_res["gates"]["expected_values_passed"] is False
    assert order_res["value_mismatches"] == {
        "items": {"expected": [1, 2], "actual": [2, 1]}
    }
    assert order_res["failure_reasons"] == ["Expected field values do not match."]

    # TC63: Nested bool vs int inside list ([True, 2] != [1, 2])
    type_res = evaluator.evaluate(
        response='{"answer": "Ok", "items": [1, 2]}',
        required_fields={"answer": str, "items": list},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={"items": [True, 2]},
    )
    assert type_res["passed"] is False
    assert type_res["gates"]["schema_passed"] is True
    assert type_res["gates"]["expected_values_passed"] is False
    mismatch = type_res["value_mismatches"]["items"]
    assert mismatch["expected"][0] is True
    assert type(mismatch["actual"][0]) is int
    assert mismatch["actual"] == [1, 2]
    assert type_res["failure_reasons"] == ["Expected field values do not match."]


def test_tc64_tc65_tc66_dict_key_order_extra_keys_and_null_values(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC64-TC66: Dict comparison is key-order-independent, rejects extra nested keys, and matches None."""
    # TC64: Different key insertion order in nested dict passes
    res_order = evaluator.evaluate(
        response='{"answer": "Ok", "data": {"b": 2, "a": 1}}',
        required_fields={"answer": str, "data": dict},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={"data": {"a": 1, "b": 2}},
    )
    assert res_order["passed"] is True
    assert res_order["gates"]["schema_passed"] is True
    assert res_order["gates"]["expected_values_passed"] is True
    assert res_order["value_mismatches"] == {}

    # TC65: Nested dict with extra key fails strict value equality
    res_extra = evaluator.evaluate(
        response='{"answer": "Ok", "data": {"a": 1, "b": 2}}',
        required_fields={"answer": str, "data": dict},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={"data": {"a": 1}},
    )
    assert res_extra["passed"] is False
    assert res_extra["gates"]["schema_passed"] is True
    assert res_extra["gates"]["expected_values_passed"] is False
    assert res_extra["value_mismatches"] == {
        "data": {"expected": {"a": 1}, "actual": {"a": 1, "b": 2}}
    }
    assert res_extra["failure_reasons"] == ["Expected field values do not match."]

    # TC66: Nested None value matches JSON null
    res_null = evaluator.evaluate(
        response='{"answer": "Ok", "data": {"a": null}}',
        required_fields={"answer": str, "data": dict},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={"data": {"a": None}},
    )
    assert res_null["passed"] is True
    assert res_null["gates"]["schema_passed"] is True
    assert res_null["gates"]["expected_values_passed"] is True
    assert res_null["value_mismatches"] == {}


# ---------------------------------------------------------------------------
# Group F — Invalid Configuration (TC67 - TC84)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"response": 123}, id="TC67_int_response"),
        pytest.param({"response": {}}, id="TC68_dict_response"),
        pytest.param({"response": None}, id="TC68b_none_response"),
        pytest.param({"required_fields": []}, id="TC69_list_required_fields"),
        pytest.param({"required_fields": {}}, id="TC69b_empty_required_fields"),
        pytest.param({"required_fields": None}, id="TC69c_none_required_fields"),
        pytest.param(
            {"required_fields": {"answer": str, "": int}},
            id="TC70_empty_schema_key",
        ),
        pytest.param(
            {"required_fields": {"answer": str, "   ": int}},
            id="TC71_whitespace_schema_key",
        ),
        pytest.param(
            {"required_fields": {123: str, "answer": str}},
            id="TC71b_non_str_schema_key",
        ),
        pytest.param(
            {"required_fields": {"summary": str}},
            id="TC72_missing_answer_in_required_fields",
        ),
        pytest.param(
            {"required_fields": {"answer": int}},
            id="TC73_non_str_answer_type",
        ),
        pytest.param(
            {"required_fields": {"answer": str, "count": "int"}},
            id="TC74_string_schema_type",
        ),
        pytest.param(
            {"required_fields": {"answer": str, "bad": set}},
            id="TC75_unsupported_schema_type_set",
        ),
        pytest.param(
            {"required_phrases": None},
            id="TC76_none_required_phrases",
        ),
        pytest.param(
            {"required_phrases": "hello"},
            id="TC77_string_required_phrases",
        ),
        pytest.param(
            {"forbidden_phrases": "forbidden"},
            id="TC78_string_forbidden_phrases",
        ),
        pytest.param(
            {"forbidden_phrases": None},
            id="TC78b_none_forbidden_phrases",
        ),
        pytest.param(
            {"required_phrases": [123]},
            id="TC79_integer_required_phrase",
        ),
        pytest.param(
            {"forbidden_phrases": [456]},
            id="TC80_integer_forbidden_phrase",
        ),
        pytest.param(
            {"required_phrases": ["   "]},
            id="TC80b_whitespace_only_required_phrase",
        ),
        pytest.param(
            {"forbidden_phrases": ["   "]},
            id="TC80c_whitespace_only_forbidden_phrase",
        ),
        pytest.param(
            {
                "required_phrases": ["Free Shipping"],
                "forbidden_phrases": ["  free shipping  "],
            },
            id="TC81_conflicting_phrases",
        ),
        pytest.param(
            {"expected_values": None},
            id="TC82_none_expected_values",
        ),
        pytest.param(
            {"expected_values": {"undeclared": "val"}},
            id="TC83_undeclared_expected_value_key",
        ),
        pytest.param(
            {
                "required_fields": {"answer": str, "count": int},
                "expected_values": {"count": True},
            },
            id="TC83b_bool_expected_value_for_int_field",
        ),
        pytest.param(
            {"allow_extra_fields": 1},
            id="TC84_integer_extra_fields_flag",
        ),
        pytest.param(
            {"allow_extra_fields": "true"},
            id="TC84b_string_extra_fields_flag",
        ),
    ],
)
def test_group_f_invalid_configuration_inputs_raise_value_error(
    evaluator: PromptResponseEvaluator, overrides: dict
) -> None:
    """TC67-TC84: All invalid evaluator configuration arguments raise ValueError."""
    base_kwargs = {
        "response": '{"answer": "ok"}',
        "required_fields": {"answer": str},
        "required_phrases": [],
        "forbidden_phrases": [],
        "expected_values": {},
        "allow_extra_fields": True,
    }
    base_kwargs.update(overrides)

    with pytest.raises(ValueError):
        evaluator.evaluate(**base_kwargs)


# ---------------------------------------------------------------------------
# Group G — Robustness and Immutability (TC85 - TC94)
# ---------------------------------------------------------------------------


def test_tc85_tc86_tc87_circular_references_raise_value_error(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC85-TC87: Self-referencing list, self-referencing dict, and indirect cycles raise ValueError."""
    # TC85: Self-referencing list
    circular_list: list = []
    circular_list.append(circular_list)
    with pytest.raises(ValueError, match="Circular reference detected"):
        evaluator.evaluate(
            response='{"answer": "Hello", "items": []}',
            required_fields={"answer": str, "items": list},
            required_phrases=[],
            forbidden_phrases=[],
            expected_values={"items": circular_list},
        )

    # TC86: Self-referencing dictionary
    circular_dict: dict = {}
    circular_dict["self"] = circular_dict
    with pytest.raises(ValueError, match="Circular reference detected"):
        evaluator.evaluate(
            response='{"answer": "Hello", "meta": {}}',
            required_fields={"answer": str, "meta": dict},
            required_phrases=[],
            forbidden_phrases=[],
            expected_values={"meta": circular_dict},
        )

    # TC87: Indirect circular reference (a -> b -> a)
    node_a: dict = {}
    node_b: list = [node_a]
    node_a["child"] = node_b
    with pytest.raises(ValueError, match="Circular reference detected"):
        evaluator.evaluate(
            response='{"answer": "Hello", "graph": {}}',
            required_fields={"answer": str, "graph": dict},
            required_phrases=[],
            forbidden_phrases=[],
            expected_values={"graph": node_a},
        )


def test_tc88_shared_non_circular_reference_accepted(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC88: Shared DAG references are valid JSON-compatible structures and must be accepted."""
    shared = {"status": "SHIPPED"}
    expected = [shared, shared]

    result = evaluator.evaluate(
        response='{"answer": "Shipped", "orders": [{"status": "SHIPPED"}, {"status": "SHIPPED"}]}',
        required_fields={"answer": str, "orders": list},
        required_phrases=[],
        forbidden_phrases=[],
        expected_values={"orders": expected},
    )

    assert result["passed"] is True
    assert result["gates"]["expected_values_passed"] is True


def test_tc89_excessive_expected_value_nesting_raises_value_error(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC89: Expected values exceeding MAX_NESTING_DEPTH raise ValueError."""
    deep_list: list = [0]
    for _ in range(MAX_NESTING_DEPTH + 5):
        deep_list = [deep_list]

    with pytest.raises(ValueError, match="maximum nesting depth"):
        evaluator.evaluate(
            response='{"answer": "Hello", "items": []}',
            required_fields={"answer": str, "items": list},
            required_phrases=[],
            forbidden_phrases=[],
            expected_values={"items": deep_list},
        )


def test_tc90_custom_json_nesting_limit_boundary_and_extreme_depth(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC90: 99 nested arrays (depth 100) passes, 101 nested arrays and 2000 nested arrays fail cleanly."""
    # 99 nested arrays inside top-level object -> deepest scalar at depth 100 (accepted)
    within_limit_depth = MAX_NESTING_DEPTH - 1
    valid_deep_response = (
        '{"answer":"Hello","items":'
        + "[" * within_limit_depth
        + "0"
        + "]" * within_limit_depth
        + "}"
    )
    ok_result = evaluator.evaluate(
        response=valid_deep_response,
        required_fields={"answer": str, "items": list},
        required_phrases=["hello"],
        forbidden_phrases=[],
        expected_values={},
    )
    assert ok_result["passed"] is True
    assert ok_result["gates"]["json_format_passed"] is True

    # 101 nested arrays -> exceeds MAX_NESTING_DEPTH (custom validator rejects)
    over_limit_depth = MAX_NESTING_DEPTH + 1
    over_limit_response = (
        '{"answer":"Hello","items":'
        + "[" * over_limit_depth
        + "0"
        + "]" * over_limit_depth
        + "}"
    )
    over_result = evaluator.evaluate(
        response=over_limit_response,
        required_fields={"answer": str, "items": list},
        required_phrases=["hello"],
        forbidden_phrases=["bad"],
        expected_values={"items": []},
    )
    assert over_result == _expected_invalid_json_report()

    # 2000 nested arrays -> extreme recursion stress test
    extreme_depth = 2000
    extreme_response = (
        '{"answer":"Hello","items":'
        + "[" * extreme_depth
        + "0"
        + "]" * extreme_depth
        + "}"
    )
    extreme_result = evaluator.evaluate(
        response=extreme_response,
        required_fields={"answer": str, "items": list},
        required_phrases=["hello"],
        forbidden_phrases=["bad"],
        expected_values={"items": []},
    )
    assert extreme_result == _expected_invalid_json_report()


def test_tc91_nested_unsupported_json_type_raises_value_error(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC91: Nested non-JSON-compatible containers or keys in expected_values raise ValueError."""
    with pytest.raises(ValueError, match="Unsupported JSON type"):
        evaluator.evaluate(
            response='{"answer": "Hello", "items": []}',
            required_fields={"answer": str, "items": list},
            required_phrases=[],
            forbidden_phrases=[],
            expected_values={"items": [{"bad": (1, 2)}]},
        )

    with pytest.raises(ValueError, match="Invalid dictionary key"):
        evaluator.evaluate(
            response='{"answer": "Hello", "meta": {}}',
            required_fields={"answer": str, "meta": dict},
            required_phrases=[],
            forbidden_phrases=[],
            expected_values={"meta": {"nested": {10: "int_key"}}},
        )


def test_tc92_nested_non_finite_float_raises_value_error(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC92: Nested NaN or Infinity inside expected_values raises ValueError."""
    required_fields = {
        "answer": str,
        "details": dict,
    }
    expected_values = {
        "details": {
            "scores": [1.0, math.nan],
        }
    }

    with pytest.raises(ValueError, match="must be finite"):
        evaluator.evaluate(
            response='{"answer": "Hello", "details": {"scores": [1.0, 2.0]}}',
            required_fields=required_fields,
            required_phrases=[],
            forbidden_phrases=[],
            expected_values=expected_values,
        )


def test_tc93_configuration_immutability(evaluator: PromptResponseEvaluator) -> None:
    """TC93: Evaluator never mutates caller configuration inputs during normalization or evaluation."""
    required_fields = {"answer": str, "meta": dict}
    required_phrases = ["  Thirty Days  ", "thirty days", "VALID RECEIPT"]
    forbidden_phrases = ["  Guaranteed Refund  ", "guaranteed refund"]
    expected_values = {"meta": {"tags": ["return", "approved"], "nested": {"ok": True}}}

    required_fields_snapshot = copy.deepcopy(required_fields)
    required_phrases_snapshot = copy.deepcopy(required_phrases)
    forbidden_phrases_snapshot = copy.deepcopy(forbidden_phrases)
    expected_values_snapshot = copy.deepcopy(expected_values)

    result = evaluator.evaluate(
        response=(
            '{"answer": "Valid receipt within thirty days.", '
            '"meta": {"tags": ["return", "approved"], "nested": {"ok": true}}}'
        ),
        required_fields=required_fields,
        required_phrases=required_phrases,
        forbidden_phrases=forbidden_phrases,
        expected_values=expected_values,
    )

    assert result["passed"] is True
    assert required_fields == required_fields_snapshot
    assert required_phrases == required_phrases_snapshot
    assert forbidden_phrases == forbidden_phrases_snapshot
    assert expected_values == expected_values_snapshot


def test_tc94_complete_defensive_copy_isolation(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC94: Mutating returned report sections isolates original inputs, sibling fields, and future runs."""
    expected_values = {"meta": {"tags": ["a", "b"]}}
    kwargs = {
        "response": '{"answer": "Ok", "meta": {"tags": ["a", "c"]}}',
        "required_fields": {"answer": str, "meta": dict},
        "required_phrases": [],
        "forbidden_phrases": [],
        "expected_values": expected_values,
    }

    result_1 = evaluator.evaluate(**kwargs)

    # 1. Mutating mismatch expected does not mutate original expected_values
    result_1["value_mismatches"]["meta"]["expected"]["tags"].append("mutated_expected")
    assert expected_values == {"meta": {"tags": ["a", "b"]}}

    # 2. Mutating parsed_response does not mutate mismatch actual
    result_1["parsed_response"]["meta"]["tags"].append("parsed_mutation")
    assert result_1["value_mismatches"]["meta"]["actual"] == {"tags": ["a", "c"]}

    # 3. Mutating mismatch actual does not mutate parsed_response
    result_1["value_mismatches"]["meta"]["actual"]["tags"].append("mismatch_actual_mutation")
    assert result_1["parsed_response"]["meta"]["tags"] == ["a", "c", "parsed_mutation"]

    # 4. Subsequent evaluation with original inputs produces a clean, unmutated report
    result_2 = evaluator.evaluate(**kwargs)
    assert result_2["parsed_response"] == {"answer": "Ok", "meta": {"tags": ["a", "c"]}}
    assert result_2["value_mismatches"] == {
        "meta": {"expected": {"tags": ["a", "b"]}, "actual": {"tags": ["a", "c"]}}
    }


# ---------------------------------------------------------------------------
# Group H — Exact Report Contracts (TC95 - TC100)
# ---------------------------------------------------------------------------


def test_tc95_exact_successful_report_with_strict_booleans(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC95: Exact 13-field passing report with strict boolean identity assertions."""
    result = evaluator.evaluate(
        response='{"answer": "Return approved within 30 days.", "eligible": true}',
        required_fields={"answer": str, "eligible": bool},
        required_phrases=["30 days"],
        forbidden_phrases=["denied"],
        expected_values={"eligible": True},
        allow_extra_fields=False,
    )

    assert result == {
        "metric": "prompt_response_evaluation",
        "passed": True,
        "parsed_response": {
            "answer": "Return approved within 30 days.",
            "eligible": True,
        },
        "missing_fields": [],
        "invalid_field_types": {},
        "extra_fields": [],
        "matched_required_phrases": ["30 days"],
        "missing_required_phrases": [],
        "detected_forbidden_phrases": [],
        "value_mismatches": {},
        "gates": {
            "json_format_passed": True,
            "schema_passed": True,
            "required_phrases_passed": True,
            "forbidden_phrases_passed": True,
            "expected_values_passed": True,
        },
        "failure_reasons": [],
        "reason": "Prompt response evaluation passed.",
    }
    assert result["passed"] is True
    for gate_value in result["gates"].values():
        assert gate_value is True
    assert result["parsed_response"]["eligible"] is True


def test_tc96_exact_invalid_json_report(evaluator: PromptResponseEvaluator) -> None:
    """TC96: Exact 13-field report when response fails strict JSON parsing."""
    result = evaluator.evaluate(
        response="Not valid JSON",
        required_fields={"answer": str, "eligible": bool},
        required_phrases=["30 days"],
        forbidden_phrases=["denied"],
        expected_values={"eligible": True},
    )

    assert result == _expected_invalid_json_report()
    assert result["passed"] is False
    assert result["gates"]["json_format_passed"] is False


def test_tc97_exact_report_missing_answer_and_incorrect_business_value(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC97: Missing 'answer' fails schema, skips both phrase gates (None), and fails expected values."""
    result = evaluator.evaluate(
        response='{"intent": "REFUND", "eligible": false}',
        required_fields={"answer": str, "intent": str, "eligible": bool},
        required_phrases=["30 days"],
        forbidden_phrases=["denied"],
        expected_values={"intent": "RETURN", "eligible": False},
    )

    assert result == {
        "metric": "prompt_response_evaluation",
        "passed": False,
        "parsed_response": {
            "intent": "REFUND",
            "eligible": False,
        },
        "missing_fields": ["answer"],
        "invalid_field_types": {},
        "extra_fields": [],
        "matched_required_phrases": [],
        "missing_required_phrases": [],
        "detected_forbidden_phrases": [],
        "value_mismatches": {
            "intent": {
                "expected": "RETURN",
                "actual": "REFUND",
            }
        },
        "gates": {
            "json_format_passed": True,
            "schema_passed": False,
            "required_phrases_passed": None,
            "forbidden_phrases_passed": None,
            "expected_values_passed": False,
        },
        "failure_reasons": [
            "Response schema validation failed.",
            "Expected field values do not match.",
        ],
        "reason": "Prompt response evaluation failed.",
    }


def test_tc98_exact_report_incorrect_answer_type_and_incorrect_business_value(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC98: Non-string 'answer' fails schema, skips both phrase gates (None), and fails expected values."""
    result = evaluator.evaluate(
        response='{"answer": 123, "intent": "REFUND", "eligible": false}',
        required_fields={"answer": str, "intent": str, "eligible": bool},
        required_phrases=["30 days"],
        forbidden_phrases=["denied"],
        expected_values={"intent": "RETURN", "eligible": False},
    )

    assert result == {
        "metric": "prompt_response_evaluation",
        "passed": False,
        "parsed_response": {
            "answer": 123,
            "intent": "REFUND",
            "eligible": False,
        },
        "missing_fields": [],
        "invalid_field_types": {
            "answer": {
                "expected": "str",
                "actual": "int",
            }
        },
        "extra_fields": [],
        "matched_required_phrases": [],
        "missing_required_phrases": [],
        "detected_forbidden_phrases": [],
        "value_mismatches": {
            "intent": {
                "expected": "RETURN",
                "actual": "REFUND",
            }
        },
        "gates": {
            "json_format_passed": True,
            "schema_passed": False,
            "required_phrases_passed": None,
            "forbidden_phrases_passed": None,
            "expected_values_passed": False,
        },
        "failure_reasons": [
            "Response schema validation failed.",
            "Expected field values do not match.",
        ],
        "reason": "Prompt response evaluation failed.",
    }


def test_tc99_exact_report_all_four_post_parsing_gates_fail(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC99: Exact 13-field report when schema, required phrases, forbidden phrases, and values all fail."""
    result = evaluator.evaluate(
        response='{"answer": "Guaranteed refund issued.", "count": "bad", "extra": 1}',
        required_fields={"answer": str, "count": int, "status": str},
        required_phrases=["30 days"],
        forbidden_phrases=["guaranteed refund"],
        expected_values={"count": 5},
        allow_extra_fields=False,
    )

    assert result == {
        "metric": "prompt_response_evaluation",
        "passed": False,
        "parsed_response": {
            "answer": "Guaranteed refund issued.",
            "count": "bad",
            "extra": 1,
        },
        "missing_fields": ["status"],
        "invalid_field_types": {
            "count": {
                "expected": "int",
                "actual": "str",
            }
        },
        "extra_fields": ["extra"],
        "matched_required_phrases": [],
        "missing_required_phrases": ["30 days"],
        "detected_forbidden_phrases": ["guaranteed refund"],
        "value_mismatches": {
            "count": {
                "expected": 5,
                "actual": "bad",
            }
        },
        "gates": {
            "json_format_passed": True,
            "schema_passed": False,
            "required_phrases_passed": False,
            "forbidden_phrases_passed": False,
            "expected_values_passed": False,
        },
        "failure_reasons": [
            "Response schema validation failed.",
            "Required phrases are missing from the answer.",
            "Forbidden phrases are present in the answer.",
            "Expected field values do not match.",
        ],
        "reason": "Prompt response evaluation failed.",
    }


def test_tc100_exact_report_schema_only_failure(
    evaluator: PromptResponseEvaluator,
) -> None:
    """TC100: Exact 13-field report when only schema_passed fails while phrase and value gates pass."""
    result = evaluator.evaluate(
        response='{"answer": "Return within 30 days.", "eligible": true, "extra_field": 42}',
        required_fields={"answer": str, "eligible": bool},
        required_phrases=["30 days"],
        forbidden_phrases=["denied"],
        expected_values={"eligible": True},
        allow_extra_fields=False,
    )

    assert result == {
        "metric": "prompt_response_evaluation",
        "passed": False,
        "parsed_response": {
            "answer": "Return within 30 days.",
            "eligible": True,
            "extra_field": 42,
        },
        "missing_fields": [],
        "invalid_field_types": {},
        "extra_fields": ["extra_field"],
        "matched_required_phrases": ["30 days"],
        "missing_required_phrases": [],
        "detected_forbidden_phrases": [],
        "value_mismatches": {},
        "gates": {
            "json_format_passed": True,
            "schema_passed": False,
            "required_phrases_passed": True,
            "forbidden_phrases_passed": True,
            "expected_values_passed": True,
        },
        "failure_reasons": [
            "Response schema validation failed.",
        ],
        "reason": "Prompt response evaluation failed.",
    }
