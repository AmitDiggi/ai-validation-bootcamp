import json
import math
from unittest.mock import MagicMock

import pytest

from evaluators.semantic_evaluator_revision import SemanticEvaluator


EXPECTED_TEXT = "Customers can return products within 30 days."
ACTUAL_TEXT = "Products can be returned within 30 days."


def print_report(report):
    print(json.dumps(report, indent=4))
    return report


@pytest.fixture
def mock_client():
    client = MagicMock()
    client.generate_embeddings.return_value = [
        list((1.0, 0.0)),
        list((0.8, 0.6)),
    ]
    return client


@pytest.fixture
def evaluator(mock_client):
    return SemanticEvaluator(mock_client)


# ============================================================
# Part A: Dependency and input validation (TC01 - TC15)
# ============================================================

def test_tc01_valid_injected_client(mock_client):
    ev = SemanticEvaluator(mock_client)
    assert ev.embedding_client is mock_client


class _MissingMethodClient:
    pass


class _NonCallableMethodClient:
    generate_embeddings = "not_a_function"


@pytest.mark.parametrize(
    "bad_client",
    [
        pytest.param(None, id="TC02_client_is_none"),
        pytest.param(_MissingMethodClient(), id="TC03_missing_embedding_method"),
        pytest.param(_NonCallableMethodClient(), id="TC04_non_callable_embedding_method"),
    ],
)
def test_tc02_tc04_invalid_client_dependency(bad_client):
    with pytest.raises(ValueError):
        SemanticEvaluator(bad_client)


@pytest.mark.parametrize(
    "expected_resp, actual_resp, threshold",
    [
        pytest.param("", ACTUAL_TEXT, 0.80, id="TC05_empty_expected_response"),
        pytest.param("   \t\n  ", ACTUAL_TEXT, 0.80, id="TC06_whitespace_expected_response"),
        pytest.param(None, ACTUAL_TEXT, 0.80, id="TC07a_none_expected_response"),
        pytest.param(123, ACTUAL_TEXT, 0.80, id="TC07b_int_expected_response"),
        pytest.param(EXPECTED_TEXT, "", 0.80, id="TC08_empty_actual_response"),
        pytest.param(EXPECTED_TEXT, "   \n ", 0.80, id="TC09_whitespace_actual_response"),
        pytest.param(EXPECTED_TEXT, None, 0.80, id="TC10a_none_actual_response"),
        pytest.param(EXPECTED_TEXT, ["list"], 0.80, id="TC10b_list_actual_response"),
        pytest.param(EXPECTED_TEXT, ACTUAL_TEXT, True, id="TC11a_bool_threshold"),
        pytest.param(EXPECTED_TEXT, ACTUAL_TEXT, "0.80", id="TC11b_string_threshold"),
        pytest.param(EXPECTED_TEXT, ACTUAL_TEXT, -0.01, id="TC12_negative_threshold"),
        pytest.param(EXPECTED_TEXT, ACTUAL_TEXT, 1.01, id="TC13_threshold_greater_than_1"),
        pytest.param(EXPECTED_TEXT, ACTUAL_TEXT, float("nan"), id="TC14a_nan_threshold"),
        pytest.param(EXPECTED_TEXT, ACTUAL_TEXT, float("inf"), id="TC14b_inf_threshold"),
        pytest.param(EXPECTED_TEXT, ACTUAL_TEXT, 10**400, id="TC15_huge_int_threshold"),
    ],
)
def test_tc05_tc15_invalid_inputs_do_not_call_client(
    evaluator,
    mock_client,
    expected_resp,
    actual_resp,
    threshold,
):
    with pytest.raises(ValueError):
        evaluator.evaluate(expected_resp, actual_resp, threshold=threshold)

    mock_client.generate_embeddings.assert_not_called()


# ============================================================
# Part B: Semantic evaluation (TC16 - TC24)
# ============================================================

@pytest.mark.parametrize(
    "emb_expected, emb_actual, threshold, expected_passed, expected_score",
    [
        pytest.param(list((1, 0)), list((1, 0)), 0.80, True, 1.0, id="TC16_identical_unit_vectors"),
        pytest.param(list((1, 0)), list((0.8, 0.6)), 0.80, True, 0.8, id="TC17_exact_threshold_0_80"),
        pytest.param(list((1, 0)), list((0.6, 0.8)), 0.80, False, 0.6, id="TC18_below_threshold_0_60"),
        pytest.param(list((1, 0)), list((0, 1)), 0.80, False, 0.0, id="TC19_orthogonal_below_0_80"),
        pytest.param(list((1, 0)), list((-1, 0)), 0.00, False, -1.0, id="TC20_opposite_below_0_00"),
        pytest.param(list((1, 0)), list((0, 1)), 0.00, True, 0.0, id="TC21_orthogonal_meets_0_00"),
        pytest.param(list((1, 0)), list((1, 0)), 1.00, True, 1.0, id="TC22_identical_meets_1_00"),
        pytest.param(list((1, 0)), list((0.8, 0.6)), 1.00, False, 0.8, id="TC23_0_80_below_1_00"),
    ],
)
def test_tc16_tc23_semantic_evaluation_outcomes(
    evaluator,
    mock_client,
    emb_expected,
    emb_actual,
    threshold,
    expected_passed,
    expected_score,
):
    mock_client.generate_embeddings.return_value = [emb_expected, emb_actual]

    report = print_report(
        evaluator.evaluate(EXPECTED_TEXT, ACTUAL_TEXT, threshold=threshold)
    )

    assert report["metric"] == "semantic_similarity"
    assert report["passed"] is expected_passed
    assert report["score"] == pytest.approx(expected_score)
    assert report["raw_score"] == pytest.approx(expected_score)
    assert report["threshold"] == pytest.approx(threshold)
    assert report["expected_response"] == EXPECTED_TEXT
    assert report["actual_response"] == ACTUAL_TEXT
    assert report["reason"] == (
        "Semantic evaluation passed."
        if expected_passed
        else "Semantic evaluation failed."
    )


def test_tc24_raw_score_precision_challenge(evaluator, mock_client):
    x = 0.79996
    y = math.sqrt(1.0 - x * x)
    mock_client.generate_embeddings.return_value = [
        list((1.0, 0.0)),
        list((x, y)),
    ]

    report = print_report(
        evaluator.evaluate(EXPECTED_TEXT, ACTUAL_TEXT, threshold=0.80)
    )

    assert report["score"] == 0.8
    assert report["raw_score"] < 0.8
    assert report["passed"] is False
    assert report["reason"] == "Semantic evaluation failed."


# ============================================================
# Part C: Invalid embeddings and exceptions (TC25 - TC32)
# ============================================================

@pytest.mark.parametrize(
    "bad_embeddings",
    [
        pytest.param(None, id="TC25_returns_none"),
        pytest.param([list((1.0, 0.0))], id="TC26_only_one_vector"),
        pytest.param([list((1.0, 0.0)), list((0.8, 0.6)), list((0.0, 1.0))], id="TC27_three_vectors"),
        pytest.param((list((1.0, 0.0)), list((0.8, 0.6))), id="TC28_outer_structure_tuple"),
        pytest.param([list((1.0, 0.0)), list((1.0, 0.0, 0.0))], id="TC29_unequal_dimensions"),
        pytest.param([list((0.0, 0.0)), list((0.8, 0.6))], id="TC30_zero_vector"),
        pytest.param([list((float("nan"), 0.0)), list((0.8, 0.6))], id="TC31a_nan_in_embedding"),
        pytest.param([list((1.0, 0.0)), list((float("inf"), 0.6))], id="TC31b_inf_in_embedding"),
    ],
)
def test_tc25_tc31_invalid_embedding_structures_and_values(
    evaluator,
    mock_client,
    bad_embeddings,
):
    mock_client.generate_embeddings.return_value = bad_embeddings

    with pytest.raises(ValueError):
        evaluator.evaluate(EXPECTED_TEXT, ACTUAL_TEXT)


@pytest.mark.parametrize(
    "raised_exc",
    [
        pytest.param(RuntimeError("Model inference failed"), id="TC32a_runtime_error"),
        pytest.param(TimeoutError("Embedding service timed out"), id="TC32b_timeout_error"),
        pytest.param(ValueError("Invalid embedding request"), id="TC32c_value_error"),
    ],
)
def test_tc32_client_exceptions_propagated_by_identity(
    evaluator,
    mock_client,
    raised_exc,
):
    mock_client.generate_embeddings.side_effect = raised_exc

    with pytest.raises(type(raised_exc)) as exc_info:
        evaluator.evaluate(EXPECTED_TEXT, ACTUAL_TEXT)

    assert exc_info.value is raised_exc


# ============================================================
# Part D: Mock assertions and metamorphic testing (TC33 - TC36)
# ============================================================

def test_tc33_exact_batch_request_arguments(evaluator, mock_client):
    raw_expected = "  Customers can return products within 30 days.  "
    raw_actual = "  Products can be returned within 30 days.  "

    print_report(evaluator.evaluate(raw_expected, raw_actual))

    mock_client.generate_embeddings.assert_called_once_with(
        [raw_expected, raw_actual]
    )


def test_tc34_symmetry_when_swapping_responses_and_embeddings(evaluator, mock_client):
    emb_a = list((0.3, -0.4, 0.8))
    emb_b = list((0.7, 0.2, 0.5))

    mock_client.generate_embeddings.return_value = [emb_a, emb_b]
    report_ab = print_report(evaluator.evaluate(EXPECTED_TEXT, ACTUAL_TEXT))

    mock_client.generate_embeddings.return_value = [emb_b, emb_a]
    report_ba = print_report(evaluator.evaluate(ACTUAL_TEXT, EXPECTED_TEXT))

    assert report_ab["raw_score"] == pytest.approx(report_ba["raw_score"])


def test_tc35_positive_scaling_invariance(evaluator, mock_client):
    emb_a = list((0.3, -0.4, 0.8))
    emb_b = list((0.7, 0.2, 0.5))

    mock_client.generate_embeddings.return_value = [emb_a, emb_b]
    base_report = print_report(evaluator.evaluate(EXPECTED_TEXT, ACTUAL_TEXT))

    scaled_emb_b = [val * 250.0 for val in emb_b]
    mock_client.generate_embeddings.return_value = [emb_a, scaled_emb_b]
    scaled_report = print_report(evaluator.evaluate(EXPECTED_TEXT, ACTUAL_TEXT))

    assert scaled_report["raw_score"] == pytest.approx(base_report["raw_score"])


def test_tc36_direction_reversal_negates_raw_score(evaluator, mock_client):
    emb_a = list((0.3, -0.4, 0.8))
    emb_b = list((0.7, 0.2, 0.5))

    mock_client.generate_embeddings.return_value = [emb_a, emb_b]
    base_report = print_report(evaluator.evaluate(EXPECTED_TEXT, ACTUAL_TEXT))

    reversed_emb_b = [-val for val in emb_b]
    mock_client.generate_embeddings.return_value = [emb_a, reversed_emb_b]
    reversed_report = print_report(evaluator.evaluate(EXPECTED_TEXT, ACTUAL_TEXT))

    assert reversed_report["raw_score"] == pytest.approx(-base_report["raw_score"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))
