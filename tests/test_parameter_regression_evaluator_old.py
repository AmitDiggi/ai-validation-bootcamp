import copy
from unittest.mock import Mock

import pytest

from evaluators.parameter_regression_evaluator import ParameterRegressionEvaluator
from evaluators.response_consistency_evaluator import ResponseConsistencyEvaluator


@pytest.fixture
def base_config():
    return {
        "temperature": 0.2,
        "top_p": 0.9,
        "top_k": 40,
        "max_tokens": 256,
        "seed": 42,
    }


@pytest.fixture
def candidate_config(base_config):
    return {
        **base_config,
        "temperature": 0.5,
    }


@pytest.fixture
def sample_responses():
    return [
        "Customers can return products within 30 days.",
        "Products may be returned within 30 days.",
        "You have 30 days to return items.",
    ]


@pytest.fixture
def mock_consistency_evaluator():
    return Mock(spec=["evaluate"])


@pytest.fixture
def evaluator(mock_consistency_evaluator):
    return ParameterRegressionEvaluator(mock_consistency_evaluator)


def make_consistency_report(
    avg: float,
    minimum: float,
    pass_rate: float,
    passed: bool = True,
    include_raw: bool = True,
) -> dict:
    report = {
        "metric": "response_consistency",
        "passed": passed,
        "response_count": 3,
        "pair_count": 3,
        "passed_pair_count": 3 if passed else 1,
        "failed_pair_count": 0 if passed else 2,
        "average_similarity": round(avg, 4),
        "minimum_similarity": round(minimum, 4),
        "maximum_similarity": 1.0,
        "pairwise_pass_rate": round(pass_rate, 4),
        "thresholds": {
            "pair_threshold": 0.8,
            "average_threshold": 0.8,
            "minimum_threshold": 0.6,
            "pass_rate_threshold": 0.8,
        },
        "gates": {
            "average_similarity_passed": passed,
            "minimum_similarity_passed": passed,
            "pairwise_pass_rate_passed": passed,
        },
        "pairwise_results": [],
        "failure_reasons": (
            [] if passed else ["Average similarity is below the threshold."]
        ),
        "reason": (
            "Response consistency validation passed."
            if passed
            else "Response consistency validation failed."
        ),
    }
    if include_raw:
        report["raw_metrics"] = {
            "average_similarity": avg,
            "minimum_similarity": minimum,
            "maximum_similarity": 1.0,
            "pairwise_pass_rate": pass_rate,
        }
    return report


# =========================================================================
# Part A — Core Regression Scenarios (TC01 - TC15)
# =========================================================================


def test_tc01_identical_perfect_consistency(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(1.0, 1.0, 1.0, passed=True),
        make_consistency_report(1.0, 1.0, 1.0, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert "tolerances" not in result
    assert result["passed"] is True
    assert result["experiment_type"] == "single_parameter"
    assert result["changed_parameter_count"] == 1
    assert result["changed_parameters"] == {
        "temperature": {"baseline": 0.2, "candidate": 0.5}
    }
    assert result["regression_metrics"]["average_similarity"] == {
        "baseline": 1.0,
        "candidate": 1.0,
        "delta": 0.0,
        "drop": 0.0,
        "max_allowed_drop": 0.05,
        "passed": True,
    }
    assert result["failure_reasons"] == []
    assert result["reason"] == "Parameter regression validation passed."


def test_tc02_candidate_improves(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.85, 0.70, 0.80, passed=True),
        make_consistency_report(0.95, 0.85, 1.00, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["passed"] is True
    assert result["regression_metrics"]["average_similarity"]["delta"] == 0.1
    assert result["regression_metrics"]["average_similarity"]["drop"] == 0.0
    assert result["regression_metrics"]["minimum_similarity"]["delta"] == 0.15
    assert result["regression_metrics"]["minimum_similarity"]["drop"] == 0.0
    assert result["regression_metrics"]["pairwise_pass_rate"]["delta"] == 0.2
    assert result["regression_metrics"]["pairwise_pass_rate"]["drop"] == 0.0


def test_tc03_degradation_within_tolerance(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.95, 0.85, 1.00, passed=True),
        make_consistency_report(0.91, 0.78, 0.92, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["passed"] is True
    assert result["regression_metrics"]["average_similarity"]["drop"] == 0.04
    assert result["regression_metrics"]["minimum_similarity"]["drop"] == 0.07
    assert result["regression_metrics"]["pairwise_pass_rate"]["drop"] == 0.08


def test_tc04_degradation_beyond_tolerance(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.95, 0.85, 1.00, passed=True),
        make_consistency_report(0.87, 0.65, 0.80, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["passed"] is False
    assert result["gates"]["average_regression_passed"] is False
    assert result["gates"]["minimum_regression_passed"] is False
    assert result["gates"]["pass_rate_regression_passed"] is False
    assert result["failure_reasons"] == [
        "Average similarity regression exceeded tolerance.",
        "Minimum similarity regression exceeded tolerance.",
        "Pairwise pass rate regression exceeded tolerance.",
    ]
    assert result["reason"] == "Parameter regression validation failed."


def test_tc05_absolute_gates_pass_regression_fails(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.98, 0.90, 1.00, passed=True),
        make_consistency_report(0.90, 0.85, 0.95, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["gates"]["candidate_consistency_passed"] is True
    assert result["gates"]["average_regression_passed"] is False
    assert result["passed"] is False
    assert result["failure_reasons"] == [
        "Average similarity regression exceeded tolerance."
    ]


def test_tc06_regression_passes_candidate_consistency_fails(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.82, 0.65, 0.82, passed=True),
        make_consistency_report(0.79, 0.62, 0.78, passed=False),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["gates"]["average_regression_passed"] is True
    assert result["gates"]["candidate_consistency_passed"] is False
    assert result["passed"] is False
    assert result["failure_reasons"] == [
        "Candidate response consistency validation failed."
    ]


def test_tc07_baseline_consistency_fails_candidate_still_evaluated(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.70, 0.50, 0.60, passed=False),
        make_consistency_report(0.95, 0.85, 1.00, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert mock_consistency_evaluator.evaluate.call_count == 2
    assert result["gates"]["baseline_consistency_passed"] is False
    assert result["gates"]["candidate_consistency_passed"] is True
    assert result["passed"] is False
    assert result["failure_reasons"] == [
        "Baseline response consistency validation failed."
    ]


def test_tc08_invalid_baseline_configuration_short_circuits(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
):
    bad_base = {**base_config, "temperature": 2.5}

    result = evaluator.evaluate(
        bad_base, candidate_config, sample_responses, sample_responses
    )

    mock_consistency_evaluator.evaluate.assert_not_called()
    assert "tolerances" not in result
    assert result["passed"] is False
    assert result["regression_metrics"] == {}
    assert result["gates"] == {
        "baseline_config_passed": False,
        "candidate_config_passed": True,
        "baseline_consistency_passed": None,
        "candidate_consistency_passed": None,
        "average_regression_passed": None,
        "minimum_regression_passed": None,
        "pass_rate_regression_passed": None,
    }
    assert result["failure_reasons"] == [
        "Baseline generation configuration validation failed."
    ]
    assert result["reason"] == "Parameter regression validation failed."


def test_tc09_invalid_candidate_configuration_short_circuits(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
):
    bad_cand = {**candidate_config, "top_k": 500}
    result = evaluator.evaluate(
        base_config, bad_cand, sample_responses, sample_responses
    )
    mock_consistency_evaluator.evaluate.assert_not_called()
    assert "tolerances" not in result
    assert result["passed"] is False
    assert result["regression_metrics"] == {}
    assert result["gates"] == {
        "baseline_config_passed": True,
        "candidate_config_passed": False,
        "baseline_consistency_passed": None,
        "candidate_consistency_passed": None,
        "average_regression_passed": None,
        "minimum_regression_passed": None,
        "pass_rate_regression_passed": None,
    }
    assert result["failure_reasons"] == [
        "Candidate generation configuration validation failed."
    ]


def test_tc10_multiple_parameters_changed(
    evaluator, mock_consistency_evaluator, base_config, sample_responses
):
    multi_cand = {
        **base_config,
        "temperature": 0.7,
        "top_p": 0.8,
        "seed": 99,
    }
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.95, 0.85, 1.0, passed=True),
        make_consistency_report(0.95, 0.85, 1.0, passed=True),
    ]
    result = evaluator.evaluate(
        base_config, multi_cand, sample_responses, sample_responses
    )
    assert result["experiment_type"] == "multi_parameter"
    assert result["changed_parameter_count"] == 3
    assert list(result["changed_parameters"].keys()) == ["temperature", "top_p", "seed"]


def test_tc11_no_parameter_changes(
    evaluator, mock_consistency_evaluator, base_config, sample_responses
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.95, 0.85, 1.0, passed=True),
        make_consistency_report(0.95, 0.85, 1.0, passed=True),
    ]
    result = evaluator.evaluate(
        base_config, copy.deepcopy(base_config), sample_responses, sample_responses
    )
    assert result["experiment_type"] == "no_change"
    assert result["changed_parameter_count"] == 0
    assert result["changed_parameters"] == {}


def test_tc12_negative_tolerance_raises_value_error(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
):
    with pytest.raises(ValueError):
        evaluator.evaluate(
            base_config,
            candidate_config,
            sample_responses,
            sample_responses,
            max_average_drop=-0.01,
        )
    mock_consistency_evaluator.evaluate.assert_not_called()


def test_tc13_unequal_response_counts_raises_value_error(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
):
    with pytest.raises(ValueError, match="equal lengths"):
        evaluator.evaluate(
            base_config,
            candidate_config,
            sample_responses,
            sample_responses[:2],
        )
    mock_consistency_evaluator.evaluate.assert_not_called()


def test_tc14_exact_tolerance_boundary_passes(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
):
    # 0.90 - 0.85 = 0.05 exact decimal boundary
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.90, 0.80, 1.00, passed=True),
        make_consistency_report(0.85, 0.70, 0.90, passed=True),
    ]
    result = evaluator.evaluate(
        base_config,
        candidate_config,
        sample_responses,
        sample_responses,
        max_average_drop=0.05,
        max_minimum_drop=0.10,
        max_pass_rate_drop=0.10,
    )
    assert result["passed"] is True
    assert result["gates"]["average_regression_passed"] is True
    assert result["gates"]["minimum_regression_passed"] is True
    assert result["gates"]["pass_rate_regression_passed"] is True


def test_tc15_raw_drop_exceeds_tolerance_despite_rounded_equality(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
):
    # Raw drop = 0.90004 - 0.84996 = 0.05008 (> 0.05), even though rounded values are 0.9000 and 0.8500
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.90004, 0.80, 1.00, passed=True),
        make_consistency_report(0.84996, 0.80, 1.00, passed=True),
    ]
    result = evaluator.evaluate(
        base_config,
        candidate_config,
        sample_responses,
        sample_responses,
        max_average_drop=0.05,
    )
    assert result["regression_metrics"]["average_similarity"]["baseline"] == 0.9
    assert result["regression_metrics"]["average_similarity"]["candidate"] == 0.85
    assert result["regression_metrics"]["average_similarity"]["drop"] == 0.0501
    assert result["regression_metrics"]["average_similarity"]["passed"] is False
    assert result["gates"]["average_regression_passed"] is False
    assert result["passed"] is False


# =========================================================================


# Part B — Additional Edge Cases (Section 6)


# =========================================================================


def test_both_configurations_invalid_reports_both_failures(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
):
    bad_base = {**base_config, "temperature": -0.5}
    bad_cand = {**candidate_config, "max_tokens": 9999}
    result = evaluator.evaluate(bad_base, bad_cand, sample_responses, sample_responses)
    mock_consistency_evaluator.evaluate.assert_not_called()
    assert result["gates"]["baseline_config_passed"] is False
    assert result["gates"]["candidate_config_passed"] is False
    assert result["gates"]["baseline_consistency_passed"] is None
    assert result["failure_reasons"] == [
        "Baseline generation configuration validation failed.",
        "Candidate generation configuration validation failed.",
    ]


@pytest.mark.parametrize(
    "bad_report",
    [
        pytest.param(
            make_consistency_report(0.9, 0.8, 1.0, include_raw=False),
            id="missing_raw_metrics",
        ),
        pytest.param(
            {
                **make_consistency_report(0.9, 0.8, 1.0),
                "raw_metrics": {
                    "average_similarity": "0.95",
                    "minimum_similarity": 0.8,
                    "pairwise_pass_rate": 1.0,
                },
            },
            id="raw_metric_numeric_string",
        ),
        pytest.param(
            {
                **make_consistency_report(0.9, 0.8, 1.0),
                "raw_metrics": {
                    "average_similarity": True,
                    "minimum_similarity": 0.8,
                    "pairwise_pass_rate": 1.0,
                },
            },
            id="raw_metric_boolean",
        ),
        pytest.param(
            {
                **make_consistency_report(0.9, 0.8, 1.0),
                "raw_metrics": {
                    "average_similarity": float("nan"),
                    "minimum_similarity": 0.8,
                    "pairwise_pass_rate": 1.0,
                },
            },
            id="raw_metric_nan",
        ),
        pytest.param(
            {
                **make_consistency_report(0.9, 0.8, 1.0),
                "raw_metrics": {
                    "average_similarity": 1.05,
                    "minimum_similarity": 0.8,
                    "pairwise_pass_rate": 1.0,
                },
            },
            id="raw_similarity_above_1",
        ),
        pytest.param(
            {
                **make_consistency_report(0.9, 0.8, 1.0),
                "raw_metrics": {
                    "average_similarity": -1.05,
                    "minimum_similarity": 0.8,
                    "pairwise_pass_rate": 1.0,
                },
            },
            id="raw_similarity_below_neg_1",
        ),
        pytest.param(
            {
                **make_consistency_report(0.9, 0.8, 1.0),
                "raw_metrics": {
                    "average_similarity": 0.9,
                    "minimum_similarity": 0.8,
                    "pairwise_pass_rate": 1.2,
                },
            },
            id="raw_pass_rate_outside_0_1",
        ),
        pytest.param(
            {
                **make_consistency_report(0.9, 0.8, 1.0),
                "passed": "True",
            },
            id="non_boolean_passed_field",
        ),
    ],
)
def test_malformed_consistency_reports_raise_value_error(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
    bad_report,
):
    mock_consistency_evaluator.evaluate.side_effect = [
        bad_report,
        make_consistency_report(0.9, 0.8, 1.0),
    ]
    with pytest.raises(ValueError):
        evaluator.evaluate(
            base_config, candidate_config, sample_responses, sample_responses
        )


def test_baseline_timeout_error_propagates_by_identity(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
):
    timeout_err = TimeoutError("Baseline embedding call timed out")
    mock_consistency_evaluator.evaluate.side_effect = timeout_err
    with pytest.raises(TimeoutError) as exc_info:
        evaluator.evaluate(
            base_config, candidate_config, sample_responses, sample_responses
        )
    assert exc_info.value is timeout_err


def test_candidate_connection_error_propagates_by_identity(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
):
    conn_err = ConnectionError("Candidate embedding service unreachable")
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.95, 0.85, 1.0, passed=True),
        conn_err,
    ]
    with pytest.raises(ConnectionError) as exc_info:
        evaluator.evaluate(
            base_config, candidate_config, sample_responses, sample_responses
        )
    assert exc_info.value is conn_err


def test_default_consistency_evaluator_preserves_original_contract():
    mock_emb = Mock(spec=["generate_embeddings"])
    mock_emb.generate_embeddings.return_value = [
        list((1.0, 0.0)),
        list((1.0, 0.0)),
    ]
    real_consistency_ev = ResponseConsistencyEvaluator(mock_emb)
    default_report = real_consistency_ev.evaluate(["Resp A", "Resp B"])
    assert "raw_metrics" not in default_report
    raw_report = real_consistency_ev.evaluate(
        ["Resp A", "Resp B"], include_raw_metrics=True
    )
    assert "raw_metrics" in raw_report


def test_dependency_mutates_response_lists_original_inputs_unchanged(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
):
    base_list = copy.deepcopy(sample_responses)
    cand_list = copy.deepcopy(sample_responses)
    base_snapshot = copy.deepcopy(base_list)
    cand_snapshot = copy.deepcopy(cand_list)

    def mutating_evaluate(responses, **kwargs):
        responses.clear()
        responses.append("CORRUPTED")
        return make_consistency_report(0.95, 0.85, 1.0, passed=True)

    mock_consistency_evaluator.evaluate.side_effect = mutating_evaluate
    evaluator.evaluate(base_config, candidate_config, base_list, cand_list)
    assert base_list == base_snapshot
    assert cand_list == cand_snapshot


def test_zero_and_negative_baseline_similarity_handled_without_error(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.0, -0.5, 0.0, passed=False),
        make_consistency_report(0.0, -0.7, 0.0, passed=False),
    ]
    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )
    assert result["regression_metrics"]["average_similarity"]["delta"] == 0.0
    assert result["regression_metrics"]["average_similarity"]["drop"] == 0.0
    assert result["regression_metrics"]["minimum_similarity"]["baseline"] == -0.5
    assert result["regression_metrics"]["minimum_similarity"]["candidate"] == -0.7
    assert result["regression_metrics"]["minimum_similarity"]["delta"] == -0.2
    assert result["regression_metrics"]["minimum_similarity"]["drop"] == 0.2
    assert result["regression_metrics"]["minimum_similarity"]["passed"] is False
