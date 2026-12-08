import math
import json
from unittest.mock import MagicMock, patch
from typing import Optional

import pytest

from evaluators.hybrid_evaluator_revision import HybridEvaluator


EXPECTED_RESP = "Customers can return products within 30 days of delivery."
ACTUAL_RESP = "Customers can return products within 30 days of delivery."
REQ_KW = ["return", "30 days", "delivery"]
FORB_KW = ["90 days", "cannot return", "no refunds"]


def print_report(report):
    print(json.dumps(report, indent=4))
    return report


def make_semantic_report(raw_score: float, threshold: float = 0.70) -> dict:
    return {
        "metric": "semantic_similarity",
        "passed": raw_score >= threshold,
        "score": round(raw_score, 4),
        "raw_score": raw_score,
        "threshold": threshold,
        "expected_response": EXPECTED_RESP,
        "actual_response": ACTUAL_RESP,
        "reason": "Semantic evaluation passed." if raw_score >= threshold else "Semantic evaluation failed.",
    }


def make_deterministic_report(
    raw_score: float,
    forbidden_detected: Optional[list[str]] = None,
    threshold: float = 0.80,
) -> dict:
    forbidden = forbidden_detected or []
    passed = (raw_score >= threshold) and (len(forbidden) == 0)
    return {
        "metric": "deterministic_evaluation",
        "passed": passed,
        "score": round(raw_score, 4),
        "raw_score": raw_score,
        "threshold": threshold,
        "matched_keywords": list(REQ_KW) if raw_score == 1.0 else ["return"],
        "missing_keywords": [] if raw_score == 1.0 else ["30 days", "delivery"],
        "detected_forbidden_keywords": forbidden,
        "failure_reasons": [],
        "reason": "Deterministic evaluation passed." if passed else "Deterministic evaluation failed.",
    }


@pytest.fixture
def mock_semantic_evaluator():
    mock_sem = MagicMock()
    mock_sem.evaluate.return_value = make_semantic_report(0.95)
    return mock_sem


@pytest.fixture
def hybrid_evaluator(mock_semantic_evaluator):
    return HybridEvaluator(mock_semantic_evaluator)


# ============================================================
# Part A: Dependency and configuration validation (TC01 - TC20)
# ============================================================

def test_tc01_valid_dependency_and_default_weights(mock_semantic_evaluator):
    ev = HybridEvaluator(mock_semantic_evaluator)
    assert ev.semantic_evaluator is mock_semantic_evaluator
    assert ev.semantic_weight == pytest.approx(0.60)
    assert ev.keyword_weight == pytest.approx(0.40)


class _MissingEvaluate:
    pass


class _NonCallableEvaluate:
    evaluate = "not_callable"


@pytest.mark.parametrize(
    "bad_dep",
    [
        pytest.param(None, id="TC02_none_dependency"),
        pytest.param(_MissingEvaluate(), id="TC03_missing_evaluate_method"),
        pytest.param(_NonCallableEvaluate(), id="TC04_non_callable_evaluate_method"),
    ],
)
def test_tc02_tc04_invalid_dependency(bad_dep):
    with pytest.raises(ValueError):
        HybridEvaluator(bad_dep)


@pytest.mark.parametrize(
    "sem_w, kw_w",
    [
        pytest.param(True, 0.0, id="TC05a_bool_semantic_weight"),
        pytest.param(0.5, False, id="TC05b_bool_keyword_weight"),
        pytest.param("0.6", 0.4, id="TC05c_string_semantic_weight"),
        pytest.param(-0.1, 1.1, id="TC06_negative_weight"),
        pytest.param(1.1, -0.1, id="TC07_weight_above_1"),
        pytest.param(float("nan"), 0.5, id="TC08a_nan_weight"),
        pytest.param(float("inf"), 0.5, id="TC08b_inf_weight"),
        pytest.param(10**400, 0.0, id="TC09_huge_int_weight"),
        pytest.param(0.5, 0.4, id="TC10_weight_sum_below_1"),
        pytest.param(0.7, 0.4, id="TC11_weight_sum_above_1"),
    ],
)
def test_tc05_tc11_invalid_weights(mock_semantic_evaluator, sem_w, kw_w):
    with pytest.raises(ValueError):
        HybridEvaluator(mock_semantic_evaluator, semantic_weight=sem_w, keyword_weight=kw_w)


def test_tc12_weights_zero_and_one(mock_semantic_evaluator):
    ev1 = HybridEvaluator(mock_semantic_evaluator, semantic_weight=0, keyword_weight=1)
    assert ev1.semantic_weight == 0.0
    assert ev1.keyword_weight == 1.0

    ev2 = HybridEvaluator(mock_semantic_evaluator, semantic_weight=1, keyword_weight=0)
    assert ev2.semantic_weight == 1.0
    assert ev2.keyword_weight == 0.0


def test_tc13_weight_sum_within_tolerance_normalized(mock_semantic_evaluator):
    ev = HybridEvaluator(
        mock_semantic_evaluator,
        semantic_weight=0.60,
        keyword_weight=0.4000000005,
    )
    assert math.isclose(ev.semantic_weight + ev.keyword_weight, 1.0, abs_tol=1e-15)
    assert ev.semantic_weight == pytest.approx(0.60 / 1.0000000005)
    assert ev.keyword_weight == pytest.approx(0.4000000005 / 1.0000000005)


@pytest.mark.parametrize(
    "exp_r, act_r, sem_t, kw_t, ov_t",
    [
        pytest.param("", ACTUAL_RESP, 0.7, 0.8, 0.8, id="TC14a_empty_expected"),
        pytest.param(None, ACTUAL_RESP, 0.7, 0.8, 0.8, id="TC14b_none_expected"),
        pytest.param(EXPECTED_RESP, "   ", 0.7, 0.8, 0.8, id="TC15a_whitespace_actual"),
        pytest.param(EXPECTED_RESP, 123, 0.7, 0.8, 0.8, id="TC15b_int_actual"),
        pytest.param(EXPECTED_RESP, ACTUAL_RESP, True, 0.8, 0.8, id="TC16a_bool_sem_thresh"),
        pytest.param(EXPECTED_RESP, ACTUAL_RESP, float("nan"), 0.8, 0.8, id="TC16b_nan_sem_thresh"),
        pytest.param(EXPECTED_RESP, ACTUAL_RESP, 0.7, -0.1, 0.8, id="TC17a_neg_kw_thresh"),
        pytest.param(EXPECTED_RESP, ACTUAL_RESP, 0.7, 10**400, 0.8, id="TC17b_huge_kw_thresh"),
        pytest.param(EXPECTED_RESP, ACTUAL_RESP, 0.7, 0.8, "0.8", id="TC18a_str_ov_thresh"),
        pytest.param(EXPECTED_RESP, ACTUAL_RESP, 0.7, 0.8, 1.01, id="TC18b_high_ov_thresh"),
    ],
)
@patch("evaluators.hybrid_evaluator_revision.evaluate_deterministic_response")
def test_tc14_tc18_invalid_responses_or_thresholds_call_neither_component(
    mock_det,
    hybrid_evaluator,
    mock_semantic_evaluator,
    exp_r,
    act_r,
    sem_t,
    kw_t,
    ov_t,
):
    with pytest.raises(ValueError):
        hybrid_evaluator.evaluate(
            expected_response=exp_r,
            actual_response=act_r,
            required_keywords=REQ_KW,
            forbidden_keywords=FORB_KW,
            semantic_threshold=sem_t,
            keyword_threshold=kw_t,
            overall_threshold=ov_t,
        )

    mock_det.assert_not_called()
    mock_semantic_evaluator.evaluate.assert_not_called()


@pytest.mark.parametrize(
    "req_kw, forb_kw",
    [
        pytest.param([], FORB_KW, id="TC19a_empty_required_keywords"),
        pytest.param(["return", "  "], FORB_KW, id="TC19b_whitespace_required_keyword"),
        pytest.param(["Return", " return "], FORB_KW, id="TC20a_duplicate_required_keywords"),
        pytest.param(REQ_KW, ["return"], id="TC20b_conflicting_keywords"),
    ],
)
def test_tc19_tc20_invalid_keywords_do_not_call_semantic_evaluator(
    hybrid_evaluator,
    mock_semantic_evaluator,
    req_kw,
    forb_kw,
):
    with pytest.raises(ValueError):
        hybrid_evaluator.evaluate(
            expected_response=EXPECTED_RESP,
            actual_response=ACTUAL_RESP,
            required_keywords=req_kw,
            forbidden_keywords=forb_kw,
        )

    mock_semantic_evaluator.evaluate.assert_not_called()


# ============================================================
# Part B: Hybrid scoring and acceptance gates (TC21 - TC29)
# ============================================================

@pytest.mark.parametrize(
    "sem_raw, kw_raw, forbidden, expected_score, expected_passed",
    [
        pytest.param(1.0, 1.0, [], 1.0, True, id="TC21_perfect_scores"),
        pytest.param(0.95, 1.0, [], 0.97, True, id="TC22_high_scores_pass"),
        pytest.param(0.6, 1.0, [], 0.76, False, id="TC23_semantic_and_overall_fail"),
        pytest.param(1.0, 0.5, [], 0.80, False, id="TC24_keyword_gate_fails_despite_0_80_overall"),
        pytest.param(1.0, 1.0, ["cannot return"], 1.0, False, id="TC25_forbidden_gate_overrides_1_0"),
        pytest.param(0.6, 0.5, ["cannot return"], 0.56, False, id="TC26_all_four_gates_fail"),
        pytest.param(-0.5, 1.0, [], 0.40, False, id="TC27_negative_semantic_clipped_to_zero"),
        pytest.param(0.7, 0.8, [], 0.74, False, id="TC28_only_overall_gate_fails"),
        pytest.param(0.8, 0.8, [], 0.80, True, id="TC29_exact_overall_threshold_pass"),
    ],
)
@patch("evaluators.hybrid_evaluator_revision.evaluate_deterministic_response")
def test_tc21_tc29_hybrid_scoring_and_gates(
    mock_det,
    hybrid_evaluator,
    mock_semantic_evaluator,
    sem_raw,
    kw_raw,
    forbidden,
    expected_score,
    expected_passed,
):
    mock_semantic_evaluator.evaluate.return_value = make_semantic_report(sem_raw, threshold=0.70)
    mock_det.return_value = make_deterministic_report(kw_raw, forbidden_detected=forbidden, threshold=0.80)

    report = print_report(
        hybrid_evaluator.evaluate(
            expected_response=EXPECTED_RESP,
            actual_response=ACTUAL_RESP,
            required_keywords=REQ_KW,
            forbidden_keywords=FORB_KW,
            semantic_threshold=0.70,
            keyword_threshold=0.80,
            overall_threshold=0.80,
        )
    )

    assert report["overall_score"] == pytest.approx(expected_score)
    assert report["passed"] is expected_passed


@patch("evaluators.hybrid_evaluator_revision.evaluate_deterministic_response")
def test_tc26_all_four_failure_reasons_in_order(
    mock_det,
    hybrid_evaluator,
    mock_semantic_evaluator,
):
    mock_semantic_evaluator.evaluate.return_value = make_semantic_report(0.6, threshold=0.70)
    mock_det.return_value = make_deterministic_report(0.5, forbidden_detected=["cannot return"], threshold=0.80)

    report = print_report(
        hybrid_evaluator.evaluate(EXPECTED_RESP, ACTUAL_RESP, REQ_KW, FORB_KW)
    )

    assert report["passed"] is False
    assert report["failure_reasons"] == [
        "Overall score is below the acceptance threshold.",
        "Semantic score is below the acceptance threshold.",
        "Keyword score is below the acceptance threshold.",
        "Forbidden keywords detected.",
    ]


@patch("evaluators.hybrid_evaluator_revision.evaluate_deterministic_response")
def test_tc27_original_semantic_report_retains_negative_raw_score(
mock_det,
hybrid_evaluator,
mock_semantic_evaluator,
):

    mock_semantic_evaluator.evaluate.return_value = make_semantic_report(-0.5, threshold=0.70)
    mock_det.return_value = make_deterministic_report(1.0, threshold=0.80)
    report = print_report(
        hybrid_evaluator.evaluate(EXPECTED_RESP, ACTUAL_RESP, REQ_KW, FORB_KW)
    )
    assert report["overall_score"] == pytest.approx(0.40)
    assert report["breakdown"]["semantic"]["raw_score"] == -0.5

@patch("evaluators.hybrid_evaluator_revision.evaluate_deterministic_response")
def test_tc28_only_overall_gate_fails(
mock_det,
hybrid_evaluator,
mock_semantic_evaluator,
):
    mock_semantic_evaluator.evaluate.return_value = make_semantic_report(0.7, threshold=0.70)
    mock_det.return_value = make_deterministic_report(0.8, threshold=0.80)
    report = print_report(
        hybrid_evaluator.evaluate(EXPECTED_RESP, ACTUAL_RESP, REQ_KW, FORB_KW)
    )
    assert report["gates"] == {
        "overall_passed": False,
        "semantic_passed": True,
        "keyword_passed": True,
        "forbidden_passed": True,
    }
    assert report["failure_reasons"] == ["Overall score is below the acceptance threshold."]

# ============================================================
# Part C: Precision and configurable weights (TC30 - TC34)
# ============================================================

@patch("evaluators.hybrid_evaluator_revision.evaluate_deterministic_response")
def test_tc30_raw_score_precision_threshold_boundary(
    mock_det,
    hybrid_evaluator,
    mock_semantic_evaluator,
):
    # 0.60 * 0.7999333333333333 + 0.40 * 0.80 = 0.79996 -> rounds to 0.8000, but raw < 0.80
    mock_semantic_evaluator.evaluate.return_value = make_semantic_report(
        0.7999333333333333,
        threshold=0.70,
    )
    mock_det.return_value = make_deterministic_report(0.80, threshold=0.80)

    report = hybrid_evaluator.evaluate(
        expected_response=EXPECTED_RESP,
        actual_response=ACTUAL_RESP,
        required_keywords=REQ_KW,
        forbidden_keywords=FORB_KW,
        semantic_threshold=0.70,
        keyword_threshold=0.80,
        overall_threshold=0.80,
    )

    assert report["overall_score"] == 0.8
    assert report["raw_overall_score"] < 0.8
    assert report["gates"]["semantic_passed"] is True
    assert report["gates"]["keyword_passed"] is True
    assert report["gates"]["overall_passed"] is False
    assert report["passed"] is False
    assert report["failure_reasons"] == ["Overall score is below the acceptance threshold."]


@patch("evaluators.hybrid_evaluator_revision.evaluate_deterministic_response")
def test_tc31_semantic_weight_one_keyword_weight_zero(
    mock_det,
    mock_semantic_evaluator,
):
    ev = HybridEvaluator(mock_semantic_evaluator, semantic_weight=1.0, keyword_weight=0.0)
    mock_semantic_evaluator.evaluate.return_value = make_semantic_report(0.85, threshold=0.70)
    mock_det.return_value = make_deterministic_report(0.95, threshold=0.80)

    report = ev.evaluate(
        expected_response=EXPECTED_RESP,
        actual_response=ACTUAL_RESP,
        required_keywords=REQ_KW,
        forbidden_keywords=FORB_KW,
        overall_threshold=0.80,
    )

    assert report["raw_overall_score"] == pytest.approx(0.85)
    assert report["overall_score"] == 0.85
    assert report["passed"] is True


@patch("evaluators.hybrid_evaluator_revision.evaluate_deterministic_response")
def test_tc32_semantic_weight_zero_keyword_weight_one(
    mock_det,
    mock_semantic_evaluator,
):
    ev = HybridEvaluator(mock_semantic_evaluator, semantic_weight=0.0, keyword_weight=1.0)
    mock_semantic_evaluator.evaluate.return_value = make_semantic_report(0.75, threshold=0.70)
    mock_det.return_value = make_deterministic_report(0.90, threshold=0.80)

    report = ev.evaluate(
        expected_response=EXPECTED_RESP,
        actual_response=ACTUAL_RESP,
        required_keywords=REQ_KW,
        forbidden_keywords=FORB_KW,
        overall_threshold=0.80,
    )

    assert report["raw_overall_score"] == pytest.approx(0.90)
    assert report["overall_score"] == 0.90
    assert report["passed"] is True


@patch("evaluators.hybrid_evaluator_revision.evaluate_deterministic_response")
def test_tc33_zero_weight_component_fails_gate_causes_overall_fail(
    mock_det,
    mock_semantic_evaluator,
):
    ev = HybridEvaluator(mock_semantic_evaluator, semantic_weight=1.0, keyword_weight=0.0)
    mock_semantic_evaluator.evaluate.return_value = make_semantic_report(0.95, threshold=0.70)
    # Keyword weight is 0.0, but raw keyword score (0.50) fails keyword_threshold (0.80)
    mock_det.return_value = make_deterministic_report(0.50, threshold=0.80)

    report = ev.evaluate(
        expected_response=EXPECTED_RESP,
        actual_response=ACTUAL_RESP,
        required_keywords=REQ_KW,
        forbidden_keywords=FORB_KW,
        semantic_threshold=0.70,
        keyword_threshold=0.80,
        overall_threshold=0.80,
    )

    assert report["overall_score"] == 0.95
    assert report["gates"]["overall_passed"] is True
    assert report["gates"]["keyword_passed"] is False
    assert report["passed"] is False
    assert report["failure_reasons"] == ["Keyword score is below the acceptance threshold."]


@patch("evaluators.hybrid_evaluator_revision.evaluate_deterministic_response")
def test_tc34_overall_threshold_zero_with_component_gates_satisfied(
    mock_det,
    hybrid_evaluator,
    mock_semantic_evaluator,
):
    mock_semantic_evaluator.evaluate.return_value = make_semantic_report(0.10, threshold=0.0)
    mock_det.return_value = make_deterministic_report(0.0, threshold=0.0)

    report = hybrid_evaluator.evaluate(
        expected_response=EXPECTED_RESP,
        actual_response=ACTUAL_RESP,
        required_keywords=REQ_KW,
        forbidden_keywords=FORB_KW,
        semantic_threshold=0.0,
        keyword_threshold=0.0,
        overall_threshold=0.0,
    )

    assert report["gates"]["overall_passed"] is True
    assert report["gates"]["semantic_passed"] is True
    assert report["gates"]["keyword_passed"] is True
    assert report["gates"]["forbidden_passed"] is True
    assert report["passed"] is True


# ============================================================
# Part D: Component orchestration and reporting (TC35 - TC40)
# ============================================================

@patch("evaluators.hybrid_evaluator_revision.evaluate_deterministic_response")
def test_tc35_exact_component_arguments_and_single_invocations(
    mock_det,
    hybrid_evaluator,
    mock_semantic_evaluator,
):
    mock_semantic_evaluator.evaluate.return_value = make_semantic_report(0.95, threshold=0.70)
    mock_det.return_value = make_deterministic_report(1.0, threshold=0.80)

    hybrid_evaluator.evaluate(
        expected_response=EXPECTED_RESP,
        actual_response=ACTUAL_RESP,
        required_keywords=REQ_KW,
        forbidden_keywords=FORB_KW,
        semantic_threshold=0.70,
        keyword_threshold=0.80,
        overall_threshold=0.80,
    )

    mock_det.assert_called_once_with(
        response=ACTUAL_RESP,
        required_keywords=REQ_KW,
        forbidden_keywords=FORB_KW,
        threshold=0.80,
    )
    mock_semantic_evaluator.evaluate.assert_called_once_with(
        expected_response=EXPECTED_RESP,
        actual_response=ACTUAL_RESP,
        threshold=0.70,
    )


def test_tc36_continue_semantic_evaluation_after_deterministic_quality_failure(
    hybrid_evaluator,
    mock_semantic_evaluator,
):
    mock_semantic_evaluator.evaluate.return_value = make_semantic_report(0.95, threshold=0.70)

    # Real deterministic evaluator runs and fails on missing keywords + forbidden phrase
    report = hybrid_evaluator.evaluate(
        expected_response=EXPECTED_RESP,
        actual_response="Customers cannot return products.",
        required_keywords=REQ_KW,
        forbidden_keywords=FORB_KW,
        semantic_threshold=0.70,
        keyword_threshold=0.80,
        overall_threshold=0.80,
    )

    # Semantic evaluation must still be called once even though deterministic failed
    mock_semantic_evaluator.evaluate.assert_called_once_with(
        expected_response=EXPECTED_RESP,
        actual_response="Customers cannot return products.",
        threshold=0.70,
    )
    assert report["gates"]["keyword_passed"] is False
    assert report["gates"]["forbidden_passed"] is False
    assert report["gates"]["semantic_passed"] is True
    assert report["passed"] is False


@patch("evaluators.hybrid_evaluator_revision.evaluate_deterministic_response")
def test_tc37_deterministic_exception_propagated_by_identity(
    mock_det,
    hybrid_evaluator,
    mock_semantic_evaluator,
):
    expected_exc = ValueError("Invalid keyword configuration")
    mock_det.side_effect = expected_exc

    with pytest.raises(ValueError) as exc_info:
        hybrid_evaluator.evaluate(
            expected_response=EXPECTED_RESP,
            actual_response=ACTUAL_RESP,
            required_keywords=REQ_KW,
            forbidden_keywords=FORB_KW,
        )

    assert exc_info.value is expected_exc
    mock_semantic_evaluator.evaluate.assert_not_called()


@pytest.mark.parametrize(
    "expected_exc",
    [
        pytest.param(TimeoutError("Embedding service timeout"), id="TC38a_timeout_error"),
        pytest.param(RuntimeError("Model runtime error"), id="TC38b_runtime_error"),
    ],
)
@patch("evaluators.hybrid_evaluator_revision.evaluate_deterministic_response")
def test_tc38_semantic_exception_propagated_by_identity(
    mock_det,
    hybrid_evaluator,
    mock_semantic_evaluator,
    expected_exc,
):
    mock_det.return_value = make_deterministic_report(1.0, threshold=0.80)
    mock_semantic_evaluator.evaluate.side_effect = expected_exc

    with pytest.raises(type(expected_exc)) as exc_info:
        hybrid_evaluator.evaluate(
            expected_response=EXPECTED_RESP,
            actual_response=ACTUAL_RESP,
            required_keywords=REQ_KW,
            forbidden_keywords=FORB_KW,
        )

    assert exc_info.value is expected_exc


@patch("evaluators.hybrid_evaluator_revision.evaluate_deterministic_response")
def test_tc39_complete_consolidated_report_contract(
    mock_det,
    hybrid_evaluator,
    mock_semantic_evaluator,
):
    sem_rep = make_semantic_report(0.95, threshold=0.70)
    det_rep = make_deterministic_report(1.0, threshold=0.80)
    mock_semantic_evaluator.evaluate.return_value = sem_rep
    mock_det.return_value = det_rep

    report = hybrid_evaluator.evaluate(
        expected_response=EXPECTED_RESP,
        actual_response=ACTUAL_RESP,
        required_keywords=REQ_KW,
        forbidden_keywords=FORB_KW,
        semantic_threshold=0.70,
        keyword_threshold=0.80,
        overall_threshold=0.80,
    )

    assert report == {
        "metric": "hybrid_evaluation",
        "passed": True,
        "overall_score": 0.97,
        "raw_overall_score": pytest.approx(0.97),
        "overall_threshold": 0.80,
        "weights": {
            "semantic": 0.60,
            "keyword": 0.40,
        },
        "thresholds": {
            "semantic": 0.70,
            "keyword": 0.80,
"overall": 0.80,
},
"gates": {
"overall_passed": True,
"semantic_passed": True,
"keyword_passed": True,
"forbidden_passed": True,
},
"failure_reasons": [],
"reason": "Hybrid evaluation passed.",
"breakdown": {
"semantic": sem_rep,
"deterministic": det_rep,
},
}
@patch("evaluators.hybrid_evaluator_revision.evaluate_deterministic_response")
def test_tc40_preserve_original_response_strings_unmodified(
mock_det,
hybrid_evaluator,
mock_semantic_evaluator,
):
    untrimmed_expected = "  Customers can return products within 30 days.  \n"
    untrimmed_actual = "\t  Products can be returned within 30 days.   "
    mock_semantic_evaluator.evaluate.return_value = make_semantic_report(0.95, threshold=0.70)
    mock_det.return_value = make_deterministic_report(1.0, threshold=0.80)
    hybrid_evaluator.evaluate(
    expected_response=untrimmed_expected,
    actual_response=untrimmed_actual,
    required_keywords=REQ_KW,
    forbidden_keywords=FORB_KW,
    )
    assert mock_det.call_args.kwargs["response"] == untrimmed_actual
    assert mock_semantic_evaluator.evaluate.call_args.kwargs["expected_response"] == untrimmed_expected
    assert mock_semantic_evaluator.evaluate.call_args.kwargs["actual_response"] == untrimmed_actual

@patch("evaluators.hybrid_evaluator_revision.evaluate_deterministic_response")
def test_tc13_weight_sum_within_tolerance_normalized(
    mock_det,
    mock_semantic_evaluator,
):
    raw_sem_w = 0.60
    raw_kw_w = 0.4000000005
    total = raw_sem_w + raw_kw_w

    ev = HybridEvaluator(
        mock_semantic_evaluator,
        semantic_weight=raw_sem_w,
        keyword_weight=raw_kw_w,
    )

    # 1. Verify stored weights sum to 1.0 and match exact normalized ratios
    assert math.isclose(ev.semantic_weight + ev.keyword_weight, 1.0, rel_tol=0.0, abs_tol=1e-15)
    assert ev.semantic_weight == pytest.approx(raw_sem_w / total, rel=0.0, abs=1e-15)
    assert ev.keyword_weight == pytest.approx(raw_kw_w / total, rel=0.0, abs=1e-15)

    # 2. Verify evaluation uses normalized weights (prevents score inflation above 1.0)
    mock_semantic_evaluator.evaluate.return_value = make_semantic_report(1.0, threshold=0.70)
    mock_det.return_value = make_deterministic_report(1.0, threshold=0.80)

    report = ev.evaluate(
        expected_response=EXPECTED_RESP,
        actual_response=ACTUAL_RESP,
        required_keywords=REQ_KW,
        forbidden_keywords=FORB_KW,
        overall_threshold=1.0,
    )

    assert report["weights"] == {
        "semantic": pytest.approx(raw_sem_w / total, rel=0.0, abs=1e-15),
        "keyword": pytest.approx(raw_kw_w / total, rel=0.0, abs=1e-15),
    }
    assert report["raw_overall_score"] == pytest.approx(1.0, rel=0.0, abs=1e-15)
    assert report["overall_score"] == 1.0
    assert report["passed"] is True

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))