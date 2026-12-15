from __future__ import annotations

import copy
from unittest.mock import Mock, call

import pytest

from evaluators.parameter_regression_evaluator import (
    ParameterRegressionEvaluator,
)
from evaluators.response_consistency_evaluator import (
    ResponseConsistencyEvaluator,
)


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


def make_expected_config_report(
    passed: bool = True,
    failed_gates: dict | None = None,
    failure_reasons: list[str] | None = None,
) -> dict:
    gates = {
        "temperature_passed": True,
        "top_p_passed": True,
        "top_k_passed": True,
        "max_tokens_passed": True,
        "seed_passed": True,
    }
    if failed_gates:
        gates.update(failed_gates)
    return {
        "metric": "generation_config_validation",
        "passed": passed,
        "gates": gates,
        "failure_reasons": failure_reasons or [],
        "reason": (
            "Generation configuration validation passed."
            if passed
            else "Generation configuration validation failed."
        ),
    }


def make_consistency_report(
    avg: float = 0.95,
    minimum: float = 0.85,
    pass_rate: float = 1.0,
    maximum: float = 1.0,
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
        "maximum_similarity": round(maximum, 4),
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
            []
            if passed
            else ["Average similarity is below the threshold."]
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
            "maximum_similarity": maximum,
            "pairwise_pass_rate": pass_rate,
        }
    return report


# =========================================================================
# Group A — TC01–TC12: Core Regression & Experiment Classification
# =========================================================================


def test_tc01_identical_perfect_consistency(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(1.0, 1.0, 1.0, passed=True),
        make_consistency_report(1.0, 1.0, 1.0, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["passed"] is True
    assert result["experiment_type"] == "single_parameter"
    assert result["changed_parameter_count"] == 1
    assert result["changed_parameters"] == {
        "temperature": {"baseline": 0.2, "candidate": 0.5}
    }
    assert result["regression_metrics"]["average_similarity"]["delta"] == 0.0
    assert result["regression_metrics"]["average_similarity"]["drop"] == 0.0
    assert result["failure_reasons"] == []
    assert result["reason"] == "Parameter regression validation passed."


def test_tc02_candidate_improves_no_regression_recorded(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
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


def test_tc03_degradation_within_tolerance_passes(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.95, 0.85, 1.00, passed=True),
        make_consistency_report(0.91, 0.78, 0.92, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["passed"] is True
    assert result["regression_metrics"]["average_similarity"]["delta"] == -0.04
    assert result["regression_metrics"]["average_similarity"]["drop"] == 0.04
    assert result["regression_metrics"]["minimum_similarity"]["delta"] == -0.07
    assert result["regression_metrics"]["minimum_similarity"]["drop"] == 0.07
    assert result["regression_metrics"]["pairwise_pass_rate"]["delta"] == -0.08
    assert result["regression_metrics"]["pairwise_pass_rate"]["drop"] == 0.08


def test_tc04_all_three_regressions_exceed_tolerance(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.95, 0.85, 1.00, passed=True),
        make_consistency_report(0.87, 0.65, 0.80, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["passed"] is False
    assert result["gates"] == {
        "baseline_config_passed": True,
        "candidate_config_passed": True,
        "baseline_consistency_passed": True,
        "candidate_consistency_passed": True,
        "average_regression_passed": False,
        "minimum_regression_passed": False,
        "pass_rate_regression_passed": False,
    }
    assert result["failure_reasons"] == [
        "Average similarity regression exceeded tolerance.",
        "Minimum similarity regression exceeded tolerance.",
        "Pairwise pass rate regression exceeded tolerance.",
    ]
    assert result["reason"] == "Parameter regression validation failed."


def test_tc05_only_average_regression_fails(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.98, 0.90, 1.00, passed=True),
        make_consistency_report(0.90, 0.85, 0.95, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["passed"] is False
    assert result["gates"] == {
        "baseline_config_passed": True,
        "candidate_config_passed": True,
        "baseline_consistency_passed": True,
        "candidate_consistency_passed": True,
        "average_regression_passed": False,
        "minimum_regression_passed": True,
        "pass_rate_regression_passed": True,
    }
    assert result["failure_reasons"] == [
        "Average similarity regression exceeded tolerance."
    ]


def test_tc06_only_minimum_regression_fails(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.95, 0.90, 1.00, passed=True),
        make_consistency_report(0.93, 0.75, 0.95, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["passed"] is False
    assert result["gates"] == {
        "baseline_config_passed": True,
        "candidate_config_passed": True,
        "baseline_consistency_passed": True,
        "candidate_consistency_passed": True,
        "average_regression_passed": True,
        "minimum_regression_passed": False,
        "pass_rate_regression_passed": True,
    }
    assert result["failure_reasons"] == [
        "Minimum similarity regression exceeded tolerance."
    ]


def test_tc07_only_pass_rate_regression_fails(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.95, 0.85, 1.00, passed=True),
        make_consistency_report(0.93, 0.80, 0.85, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["passed"] is False
    assert result["gates"] == {
        "baseline_config_passed": True,
        "candidate_config_passed": True,
        "baseline_consistency_passed": True,
        "candidate_consistency_passed": True,
        "average_regression_passed": True,
        "minimum_regression_passed": True,
        "pass_rate_regression_passed": False,
    }
    assert result["failure_reasons"] == [
        "Pairwise pass rate regression exceeded tolerance."
    ]


def test_tc08_regression_passes_but_candidate_consistency_fails(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.82, 0.65, 0.82, passed=True),
        make_consistency_report(0.79, 0.62, 0.78, passed=False),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["passed"] is False
    assert result["gates"] == {
        "baseline_config_passed": True,
        "candidate_config_passed": True,
        "baseline_consistency_passed": True,
        "candidate_consistency_passed": False,
        "average_regression_passed": True,
        "minimum_regression_passed": True,
        "pass_rate_regression_passed": True,
    }
    assert result["failure_reasons"] == [
        "Candidate response consistency validation failed."
    ]


def test_tc09_baseline_consistency_fails_candidate_still_evaluated(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.70, 0.50, 0.60, passed=False),
        make_consistency_report(0.95, 0.85, 1.00, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert mock_consistency_evaluator.evaluate.call_count == 2
    assert result["passed"] is False
    assert result["gates"] == {
        "baseline_config_passed": True,
        "candidate_config_passed": True,
        "baseline_consistency_passed": False,
        "candidate_consistency_passed": True,
        "average_regression_passed": True,
        "minimum_regression_passed": True,
        "pass_rate_regression_passed": True,
    }
    assert result["failure_reasons"] == [
        "Baseline response consistency validation failed."
    ]


def test_tc09b_both_consistency_gates_fail_while_regression_passes(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.75, 0.55, 0.70, passed=False),
        make_consistency_report(0.74, 0.54, 0.69, passed=False),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["passed"] is False
    assert result["gates"] == {
        "baseline_config_passed": True,
        "candidate_config_passed": True,
        "baseline_consistency_passed": False,
        "candidate_consistency_passed": False,
        "average_regression_passed": True,
        "minimum_regression_passed": True,
        "pass_rate_regression_passed": True,
    }
    assert result["failure_reasons"] == [
        "Baseline response consistency validation failed.",
        "Candidate response consistency validation failed.",
    ]


def test_tc10_no_parameter_changes_classified_as_no_change(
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


def test_tc11_multiple_parameters_changed_in_canonical_order(
    evaluator, mock_consistency_evaluator, base_config, sample_responses
):
    multi_cand = {
        "seed": 99,
        "max_tokens": 512,
        "top_k": 50,
        "top_p": 0.8,
        "temperature": 0.7,
    }
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.95, 0.85, 1.0, passed=True),
        make_consistency_report(0.95, 0.85, 1.0, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, multi_cand, sample_responses, sample_responses
    )

    assert result["experiment_type"] == "multi_parameter"
    assert result["changed_parameter_count"] == 5
    assert list(result["changed_parameters"].keys()) == [
        "temperature",
        "top_p",
        "top_k",
        "max_tokens",
        "seed",
    ]


def test_tc11b_two_tracked_parameters_changed_successful_experiment(
    evaluator, mock_consistency_evaluator, base_config, sample_responses
):
    candidate = {
        **base_config,
        "temperature": 0.5,
        "top_p": 0.8,
    }
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.95, 0.85, 1.0, passed=True),
        make_consistency_report(0.95, 0.85, 1.0, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate, sample_responses, sample_responses
    )

    assert result["passed"] is True
    assert result["experiment_type"] == "multi_parameter"
    assert result["changed_parameter_count"] == 2
    assert result["changed_parameters"] == {
        "temperature": {"baseline": 0.2, "candidate": 0.5},
        "top_p": {"baseline": 0.9, "candidate": 0.8},
    }


def test_tc12_seed_none_to_integer_change_detected(
    evaluator, mock_consistency_evaluator, base_config, sample_responses
):
    base_with_none = {**base_config, "seed": None}
    cand_with_int = {**base_config, "seed": 42}
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.95, 0.85, 1.0, passed=True),
        make_consistency_report(0.95, 0.85, 1.0, passed=True),
    ]

    result = evaluator.evaluate(
        base_with_none, cand_with_int, sample_responses, sample_responses
    )

    assert result["experiment_type"] == "single_parameter"
    assert result["changed_parameter_count"] == 1
    assert result["changed_parameters"] == {
        "seed": {"baseline": None, "candidate": 42}
    }


# =========================================================================
# Group B — TC13–TC20: Configuration Range Failures & Malformed Inputs
# =========================================================================


def test_tc13_invalid_baseline_config_range_short_circuits(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    bad_base = {**base_config, "temperature": 2.5}

    result = evaluator.evaluate(
        bad_base, candidate_config, sample_responses, sample_responses
    )

    mock_consistency_evaluator.evaluate.assert_not_called()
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


@pytest.mark.parametrize(
    "bad_overrides",
    [
        pytest.param({"top_k": 500}, id="TC14a_candidate_top_k_out_of_range"),
        pytest.param({"top_p": 0.0}, id="TC14b_candidate_top_p_zero_out_of_range"),
    ],
)
def test_tc14_invalid_candidate_config_range_short_circuits(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
    bad_overrides,
):
    bad_cand = {**candidate_config, **bad_overrides}

    result = evaluator.evaluate(
        base_config, bad_cand, sample_responses, sample_responses
    )

    mock_consistency_evaluator.evaluate.assert_not_called()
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


def test_tc15_both_configs_invalid_range_reports_both_failures(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    bad_base = {**base_config, "temperature": -0.1}
    bad_cand = {**candidate_config, "max_tokens": 9999}

    result = evaluator.evaluate(
        bad_base, bad_cand, sample_responses, sample_responses
    )

    mock_consistency_evaluator.evaluate.assert_not_called()
    assert result["passed"] is False
    assert result["regression_metrics"] == {}
    assert result["gates"] == {
        "baseline_config_passed": False,
        "candidate_config_passed": False,
        "baseline_consistency_passed": None,
        "candidate_consistency_passed": None,
        "average_regression_passed": None,
        "minimum_regression_passed": None,
        "pass_rate_regression_passed": None,
    }
    assert result["failure_reasons"] == [
        "Baseline generation configuration validation failed.",
        "Candidate generation configuration validation failed.",
    ]


def test_tc16_short_circuit_preserves_changed_parameters_and_breakdown(
    evaluator, mock_consistency_evaluator, base_config, sample_responses
):
    bad_cand = {**base_config, "temperature": 2.1, "top_p": 0.5}

    result = evaluator.evaluate(
        base_config, bad_cand, sample_responses, sample_responses
    )

    assert result["experiment_type"] == "multi_parameter"
    assert result["changed_parameter_count"] == 2
    assert result["breakdown"]["baseline_config"]["passed"] is True
    assert result["breakdown"]["candidate_config"]["passed"] is False
    assert result["breakdown"]["baseline_consistency"] is None
    assert result["breakdown"]["candidate_consistency"] is None


@pytest.mark.parametrize(
    "config_position",
    ["baseline", "candidate"],
)
@pytest.mark.parametrize(
    "config_mutator",
    [
        pytest.param(lambda c: ["not", "a", "dict"], id="TC17_config_not_dict"),
        pytest.param(lambda c: {k: v for k, v in c.items() if k != "seed"}, id="TC18_missing_field"),
        pytest.param(lambda c: {**c, "temperature": True}, id="TC19_bool_temperature"),
        pytest.param(lambda c: {**c, "top_k": 40.5}, id="TC20a_float_top_k"),
        pytest.param(lambda c: {**c, "top_k": "40"}, id="TC20b_string_top_k"),
    ],
)
def test_tc17_tc20_malformed_configs_raise_value_error(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
    config_position,
    config_mutator,
):
    if config_position == "baseline":
        b_cfg = config_mutator(base_config)
        c_cfg = candidate_config
    else:
        b_cfg = base_config
        c_cfg = config_mutator(candidate_config)

    with pytest.raises(ValueError):
        evaluator.evaluate(b_cfg, c_cfg, sample_responses, sample_responses)

    mock_consistency_evaluator.evaluate.assert_not_called()


# =========================================================================
# Group C — TC21–TC30: Dependency, Response & Tolerance Validation
# =========================================================================


class _MissingEvaluate:
    pass


class _NonCallableEvaluate:
    evaluate = "not_a_callable"


@pytest.mark.parametrize(
    "bad_dep",
    [
        pytest.param(None, id="TC21_dependency_none"),
        pytest.param(_MissingEvaluate(), id="TC22_dependency_missing_evaluate"),
        pytest.param(_NonCallableEvaluate(), id="TC23_dependency_non_callable_evaluate"),
    ],
)
def test_tc21_tc23_invalid_consistency_evaluator_dependency(bad_dep):
    with pytest.raises(ValueError):
        ParameterRegressionEvaluator(bad_dep)


@pytest.mark.parametrize(
    "base_resps, cand_resps",
    [
        pytest.param(("A", "B"), ["A", "B"], id="TC24a_baseline_responses_tuple"),
        pytest.param(["A", "B"], ("A", "B"), id="TC24b_candidate_responses_tuple"),
        pytest.param(["Only one"], ["Valid A", "Valid B"], id="TC25a_baseline_fewer_than_two_responses"),
        pytest.param(["Valid A", "Valid B"], ["Only one"], id="TC25b_candidate_fewer_than_two_responses"),
        pytest.param(["Valid", "   "], ["Valid", "Valid"], id="TC26a_baseline_whitespace_response"),
        pytest.param(["Valid", "Valid"], ["Valid", "   "], id="TC26b_candidate_whitespace_response"),
        pytest.param(["Valid", 123], ["Valid", "Valid"], id="TC27a_baseline_non_string_response"),
        pytest.param(["Valid A", "Valid B"], ["Valid A", 123], id="TC27b_candidate_non_string_response"),
        pytest.param(["A", "B", "C"], ["A", "B"], id="TC28_unequal_response_counts"),
    ],
)
def test_tc24_tc28_invalid_response_lists_raise_value_error(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, base_resps, cand_resps
):
    with pytest.raises(ValueError):
        evaluator.evaluate(base_config, candidate_config, base_resps, cand_resps)
    mock_consistency_evaluator.evaluate.assert_not_called()


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"max_average_drop": -0.01}, id="TC29a_negative_max_average_drop"),
        pytest.param({"max_minimum_drop": 1.01}, id="TC29b_max_minimum_drop_above_1"),
        pytest.param({"max_pass_rate_drop": True}, id="TC29c_boolean_drop_tolerance"),
        pytest.param({"max_average_drop": float("nan")}, id="TC29d_nan_drop_tolerance"),
        pytest.param({"max_average_drop": 10**400}, id="TC29e_huge_int_drop_tolerance"),
        pytest.param({"pair_threshold": -0.1}, id="TC30a_negative_pair_threshold"),
        pytest.param({"average_threshold": 1.5}, id="TC30b_average_threshold_above_1"),
        pytest.param({"minimum_threshold": False}, id="TC30c_boolean_minimum_threshold"),
        pytest.param({"pass_rate_threshold": float("inf")}, id="TC30d_inf_pass_rate_threshold"),
        pytest.param({"pair_threshold": "0.80"}, id="TC30e_string_pair_threshold"),
    ],
)
def test_tc29_tc30_invalid_tolerances_and_thresholds_raise_value_error(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses, kwargs
):
    with pytest.raises(ValueError):
        evaluator.evaluate(
            base_config, candidate_config, sample_responses, sample_responses, **kwargs
        )
    mock_consistency_evaluator.evaluate.assert_not_called()


# =========================================================================
# Group D — TC31–TC39: Dependency Report & Raw Metrics Validation (Both Positions)
# =========================================================================


@pytest.mark.parametrize("report_position", ["baseline", "candidate"])
@pytest.mark.parametrize(
    "report_builder, expected_msg_match",
    [
        pytest.param(
            lambda: "not_a_dict",
            r"must be a dictionary|dict",
            id="TC31_report_not_dict",
        ),
        pytest.param(
            lambda: {**make_consistency_report(), "passed": "true"},
            r"passed.*bool",
            id="TC32_passed_not_bool",
        ),
        pytest.param(
            lambda: make_consistency_report(include_raw=False),
            r"raw_metrics",
            id="TC33_missing_raw_metrics",
        ),
        pytest.param(
            lambda: {**make_consistency_report(), "raw_metrics": "invalid"},
            r"raw_metrics.*dict",
            id="TC34_raw_metrics_not_dict",
        ),
        pytest.param(
            lambda: {
                **make_consistency_report(),
                "raw_metrics": {
                    "average_similarity": 0.95,
                    "minimum_similarity": 0.85,
                },
            },
            r"pairwise_pass_rate",
            id="TC35_raw_metrics_missing_pairwise_pass_rate",
        ),
        pytest.param(
            lambda: {
                **make_consistency_report(),
                "raw_metrics": {
                    "average_similarity": True,
                    "minimum_similarity": 0.85,
                    "pairwise_pass_rate": 1.0,
                },
            },
            r"average_similarity",
            id="TC36_raw_metrics_boolean_metric",
        ),
        pytest.param(
            lambda: {
                **make_consistency_report(),
                "raw_metrics": {
                    "average_similarity": 0.95,
                    "minimum_similarity": float("nan"),
                    "pairwise_pass_rate": 1.0,
                },
            },
            r"minimum_similarity",
            id="TC37_raw_metrics_nan_metric",
        ),
        pytest.param(
            lambda: {
                **make_consistency_report(),
                "raw_metrics": {
                    "average_similarity": 0.95,
                    "minimum_similarity": 0.85,
                    "pairwise_pass_rate": float("inf"),
                },
            },
            r"pairwise_pass_rate",
            id="TC38_raw_metrics_inf_metric",
        ),
        pytest.param(
            lambda: {
                **make_consistency_report(),
                "raw_metrics": {
                    "average_similarity": 0.95,
                    "minimum_similarity": 0.85,
                    "pairwise_pass_rate": "1.0",
                },
            },
            r"pairwise_pass_rate",
            id="TC39_raw_metrics_string_metric",
        ),
    ],
)
def test_tc31_tc39_malformed_dependency_report_and_raw_metrics_both_positions(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
    report_position,
    report_builder,
    expected_msg_match,
):
    valid_rep = make_consistency_report()
    bad_rep = report_builder()

    if report_position == "baseline":
        mock_consistency_evaluator.evaluate.side_effect = [bad_rep, valid_rep]
    else:
        mock_consistency_evaluator.evaluate.side_effect = [valid_rep, bad_rep]

    with pytest.raises(ValueError, match=expected_msg_match):
        evaluator.evaluate(
            base_config, candidate_config, sample_responses, sample_responses
        )


# =========================================================================
# Group E — TC40–TC49: Precision Boundaries (Average, Minimum & Pass Rate)
# =========================================================================


def test_tc40_average_raw_precision_boundary_passes_at_exact_tolerance(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.95004, 0.85, 1.0, passed=True),
        make_consistency_report(0.90004, 0.85, 1.0, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["passed"] is True
    assert result["gates"]["average_regression_passed"] is True
    assert result["regression_metrics"]["average_similarity"]["drop"] == 0.05


def test_tc41_average_raw_precision_boundary_fails_above_tolerance(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.95004, 0.85, 1.0, passed=True),
        make_consistency_report(0.90003, 0.85, 1.0, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["passed"] is False
    assert result["gates"]["average_regression_passed"] is False
    assert result["failure_reasons"] == [
        "Average similarity regression exceeded tolerance."
    ]


def test_tc42_minimum_raw_precision_boundary_passes_at_exact_tolerance(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.95, 0.85004, 1.0, passed=True),
        make_consistency_report(0.95, 0.75004, 1.0, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["passed"] is True
    assert result["gates"]["minimum_regression_passed"] is True
    assert result["regression_metrics"]["minimum_similarity"]["drop"] == 0.1


def test_tc43_minimum_raw_precision_boundary_fails_above_tolerance(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.95, 0.85004, 1.0, passed=True),
        make_consistency_report(0.95, 0.75003, 1.0, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["passed"] is False
    assert result["gates"]["minimum_regression_passed"] is False
    assert result["failure_reasons"] == [
        "Minimum similarity regression exceeded tolerance."
    ]


def test_tc44_pass_rate_raw_precision_boundary_passes_at_exact_tolerance(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.95, 0.85, 0.90004, passed=True),
        make_consistency_report(0.95, 0.85, 0.80004, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["passed"] is True
    assert result["gates"]["pass_rate_regression_passed"] is True
    assert result["regression_metrics"]["pairwise_pass_rate"]["drop"] == 0.1


def test_tc45_pass_rate_raw_precision_boundary_fails_above_tolerance(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.95, 0.85, 0.90004, passed=True),
        make_consistency_report(0.95, 0.85, 0.80003, passed=True),
    ]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    assert result["passed"] is False
    assert result["gates"]["pass_rate_regression_passed"] is False
    assert result["failure_reasons"] == [
        "Pairwise pass rate regression exceeded tolerance."
    ]


def test_tc46_nested_breakdown_reports_are_deep_copied(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    base_rep = make_consistency_report()
    cand_rep = make_consistency_report()
    mock_consistency_evaluator.evaluate.side_effect = [base_rep, cand_rep]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    result["breakdown"]["baseline_consistency"]["gates"]["average_similarity_passed"] = False
    result["breakdown"]["candidate_consistency"]["gates"]["minimum_similarity_passed"] = False

    assert base_rep["gates"]["average_similarity_passed"] is True
    assert cand_rep["gates"]["minimum_similarity_passed"] is True


def test_tc47_forwards_thresholds_and_responses_to_consistency_evaluator(
    evaluator, mock_consistency_evaluator, base_config, candidate_config
):
    b_resp = ["Base 1", "Base 2", "Base 3"]
    c_resp = ["Cand 1", "Cand 2", "Cand 3"]
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(),
        make_consistency_report(),
    ]

    evaluator.evaluate(
        base_config,
        candidate_config,
        b_resp,
        c_resp,
        pair_threshold=0.75,
        average_threshold=0.82,
        minimum_threshold=0.65,
        pass_rate_threshold=0.85,
    )

    assert mock_consistency_evaluator.evaluate.call_args_list == [
        call(
            b_resp,
            pair_threshold=0.75,
            average_threshold=0.82,
            minimum_threshold=0.65,
            pass_rate_threshold=0.85,
            include_raw_metrics=True,
        ),
        call(
            c_resp,
            pair_threshold=0.75,
            average_threshold=0.82,
            minimum_threshold=0.65,
            pass_rate_threshold=0.85,
            include_raw_metrics=True,
        ),
    ]


def test_tc48_input_configs_and_response_lists_are_not_mutated(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    base_cfg_copy = copy.deepcopy(base_config)
    cand_cfg_copy = copy.deepcopy(candidate_config)
    b_resp = list(sample_responses)
    c_resp = list(sample_responses)
    b_resp_copy = list(b_resp)
    c_resp_copy = list(c_resp)

    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(),
        make_consistency_report(),
    ]

    evaluator.evaluate(base_config, candidate_config, b_resp, c_resp)

    assert base_config == base_cfg_copy
    assert candidate_config == cand_cfg_copy
    assert b_resp == b_resp_copy
    assert c_resp == c_resp_copy


def test_tc49_dependency_exception_propagates_cleanly(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    mock_consistency_evaluator.evaluate.side_effect = RuntimeError("Embedding backend timeout")

    with pytest.raises(RuntimeError, match="Embedding backend timeout"):
        evaluator.evaluate(
            base_config, candidate_config, sample_responses, sample_responses
        )


# =========================================================================
# Group F — TC50–TC52: Exact Dictionary Equality for All Three Report Modes
# =========================================================================


def test_tc50_exact_dictionary_equality_passing_report(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    base_rep = make_consistency_report(0.95, 0.85, 1.0, passed=True)
    cand_rep = make_consistency_report(0.92, 0.82, 0.95, passed=True)
    mock_consistency_evaluator.evaluate.side_effect = [base_rep, cand_rep]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    expected = {
        "metric": "parameter_regression",
        "passed": True,
        "experiment_type": "single_parameter",
        "changed_parameter_count": 1,
        "changed_parameters": {
            "temperature": {"baseline": 0.2, "candidate": 0.5}
        },
        "regression_metrics": {
            "average_similarity": {
                "baseline": 0.95,
                "candidate": 0.92,
                "delta": -0.03,
                "drop": 0.03,
                "max_allowed_drop": 0.05,
                "passed": True,
            },
            "minimum_similarity": {
                "baseline": 0.85,
                "candidate": 0.82,
                "delta": -0.03,
                "drop": 0.03,
                "max_allowed_drop": 0.1,
                "passed": True,
            },
            "pairwise_pass_rate": {
                "baseline": 1.0,
                "candidate": 0.95,
                "delta": -0.05,
                "drop": 0.05,
                "max_allowed_drop": 0.1,
                "passed": True,
            },
        },
        "gates": {
            "baseline_config_passed": True,
            "candidate_config_passed": True,
            "baseline_consistency_passed": True,
            "candidate_consistency_passed": True,
            "average_regression_passed": True,
            "minimum_regression_passed": True,
            "pass_rate_regression_passed": True,
        },
        "breakdown": {
            "baseline_config": make_expected_config_report(passed=True),
            "candidate_config": make_expected_config_report(passed=True),
            "baseline_consistency": base_rep,
            "candidate_consistency": cand_rep,
        },
        "failure_reasons": [],
        "reason": "Parameter regression validation passed.",
    }
    assert result == expected


def test_tc51_exact_dictionary_equality_regression_failure_report(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    base_rep = make_consistency_report(0.95, 0.85, 1.0, passed=True)
    cand_rep = make_consistency_report(0.88, 0.82, 0.95, passed=True)
    mock_consistency_evaluator.evaluate.side_effect = [base_rep, cand_rep]

    result = evaluator.evaluate(
        base_config, candidate_config, sample_responses, sample_responses
    )

    expected = {
        "metric": "parameter_regression",
        "passed": False,
        "experiment_type": "single_parameter",
        "changed_parameter_count": 1,
        "changed_parameters": {
            "temperature": {"baseline": 0.2, "candidate": 0.5}
        },
        "regression_metrics": {
            "average_similarity": {
                "baseline": 0.95,
                "candidate": 0.88,
                "delta": -0.07,
                "drop": 0.07,
                "max_allowed_drop": 0.05,
                "passed": False,
            },
            "minimum_similarity": {
                "baseline": 0.85,
                "candidate": 0.82,
                "delta": -0.03,
                "drop": 0.03,
                "max_allowed_drop": 0.1,
                "passed": True,
            },
            "pairwise_pass_rate": {
                "baseline": 1.0,
                "candidate": 0.95,
                "delta": -0.05,
                "drop": 0.05,
                "max_allowed_drop": 0.1,
                "passed": True,
            },
        },
        "gates": {
            "baseline_config_passed": True,
            "candidate_config_passed": True,
            "baseline_consistency_passed": True,
            "candidate_consistency_passed": True,
            "average_regression_passed": False,
            "minimum_regression_passed": True,
            "pass_rate_regression_passed": True,
        },
        "breakdown": {
            "baseline_config": make_expected_config_report(passed=True),
            "candidate_config": make_expected_config_report(passed=True),
            "baseline_consistency": base_rep,
            "candidate_consistency": cand_rep,
        },
        "failure_reasons": [
            "Average similarity regression exceeded tolerance."
        ],
        "reason": "Parameter regression validation failed.",
    }
    assert result == expected


def test_tc52_exact_dictionary_equality_config_short_circuit_report(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    bad_cand = {**candidate_config, "temperature": 2.5}

    result = evaluator.evaluate(
        base_config, bad_cand, sample_responses, sample_responses
    )

    mock_consistency_evaluator.evaluate.assert_not_called()
    expected = {
        "metric": "parameter_regression",
        "passed": False,
        "experiment_type": "single_parameter",
        "changed_parameter_count": 1,
        "changed_parameters": {
            "temperature": {"baseline": 0.2, "candidate": 2.5}
        },
        "regression_metrics": {},
        "gates": {
            "baseline_config_passed": True,
            "candidate_config_passed": False,
            "baseline_consistency_passed": None,
            "candidate_consistency_passed": None,
            "average_regression_passed": None,
            "minimum_regression_passed": None,
            "pass_rate_regression_passed": None,
        },
        "breakdown": {
            "baseline_config": make_expected_config_report(passed=True),
            "candidate_config": make_expected_config_report(
                passed=False,
                failed_gates={"temperature_passed": False},
                failure_reasons=[
                    "Temperature is outside the supported range."
                ],
            ),
            "baseline_consistency": None,
            "candidate_consistency": None,
        },
        "failure_reasons": [
            "Candidate generation configuration validation failed."
        ],
        "reason": "Parameter regression validation failed.",
    }
    assert result == expected


# =========================================================================
# Group G — TC53–TC60: Eight Integration & Backward Compatibility Scenarios
# =========================================================================


def _make_batch_embedding_client(
    base_vectors: list[list[float]], cand_vectors: list[list[float]]
) -> Mock:
    client = Mock()
    client.generate_embeddings.side_effect = [base_vectors, cand_vectors]
    return client


def test_tc53_integration_passing_experiment_with_real_consistency_evaluator(
    base_config, candidate_config
):
    client = _make_batch_embedding_client(
        [[1.0, 0.0], [0.98, 0.20], [0.99, 0.14]],
        [[1.0, 0.0], [0.97, 0.24], [0.98, 0.20]],
    )
    reg_eval = ParameterRegressionEvaluator(ResponseConsistencyEvaluator(client))

    result = reg_eval.evaluate(
        base_config,
        candidate_config,
        ["Base 1", "Base 2", "Base 3"],
        ["Cand 1", "Cand 2", "Cand 3"],
    )

    assert result["passed"] is True
    assert result["gates"]["baseline_consistency_passed"] is True
    assert result["gates"]["candidate_consistency_passed"] is True
    assert result["gates"]["average_regression_passed"] is True
    assert "raw_metrics" in result["breakdown"]["baseline_consistency"]
    assert "raw_metrics" in result["breakdown"]["candidate_consistency"]


def test_tc54_integration_regression_failure_with_real_consistency_evaluator(
    base_config, candidate_config
):
    client = _make_batch_embedding_client(
        [[1.0, 0.0], [0.99, 0.14], [0.98, 0.20]],
        [[1.0, 0.0], [0.95, 0.31], [0.95, -0.31]],
    )
    reg_eval = ParameterRegressionEvaluator(ResponseConsistencyEvaluator(client))

    result = reg_eval.evaluate(
        base_config,
        candidate_config,
        ["Base 1", "Base 2", "Base 3"],
        ["Cand 1", "Cand 2", "Cand 3"],
    )

    assert result["passed"] is False
    assert result["gates"]["baseline_consistency_passed"] is True
    assert result["gates"]["candidate_consistency_passed"] is True
    assert result["gates"]["average_regression_passed"] is False


def test_tc55_integration_candidate_consistency_failure_with_real_consistency_evaluator(
    base_config, candidate_config
):
    client = _make_batch_embedding_client(
        [[1.0, 0.0], [0.98, 0.20], [0.99, 0.14]],
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]],
    )
    reg_eval = ParameterRegressionEvaluator(ResponseConsistencyEvaluator(client))

    result = reg_eval.evaluate(
        base_config,
        candidate_config,
        ["Base 1", "Base 2", "Base 3"],
        ["Cand 1", "Cand 2", "Cand 3"],
    )

    assert result["passed"] is False
    assert result["gates"]["baseline_consistency_passed"] is True
    assert result["gates"]["candidate_consistency_passed"] is False
    assert "Candidate response consistency validation failed." in result["failure_reasons"]


def test_tc56_integration_baseline_consistency_failure_still_evaluates_candidate(
    base_config, candidate_config
):
    client = _make_batch_embedding_client(
        [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]],
        [[1.0, 0.0], [0.98, 0.20], [0.99, 0.14]],
    )
    reg_eval = ParameterRegressionEvaluator(ResponseConsistencyEvaluator(client))

    result = reg_eval.evaluate(
        base_config,
        candidate_config,
        ["Base 1", "Base 2", "Base 3"],
        ["Cand 1", "Cand 2", "Cand 3"],
    )

    assert client.generate_embeddings.call_count == 2
    assert result["passed"] is False
    assert result["gates"]["baseline_consistency_passed"] is False
    assert result["gates"]["candidate_consistency_passed"] is True


def test_tc57_integration_custom_thresholds_and_tolerances_with_real_evaluator(
    base_config, candidate_config
):
    client = _make_batch_embedding_client(
        [[1.0, 0.0], [0.95, 0.3122], [0.96, 0.28]],
        [[1.0, 0.0], [0.82, 0.5724], [0.85, 0.5268]],
    )
    reg_eval = ParameterRegressionEvaluator(ResponseConsistencyEvaluator(client))

    result = reg_eval.evaluate(
        base_config,
        candidate_config,
        ["Base 1", "Base 2", "Base 3"],
        ["Cand 1", "Cand 2", "Cand 3"],
        pair_threshold=0.70,
        average_threshold=0.75,
        minimum_threshold=0.60,
        pass_rate_threshold=0.75,
        max_average_drop=0.15,
        max_minimum_drop=0.20,
        max_pass_rate_drop=0.20,
    )

    assert result["passed"] is True
    assert result["breakdown"]["baseline_consistency"]["thresholds"]["pair_threshold"] == 0.70
    assert result["breakdown"]["candidate_consistency"]["thresholds"]["average_threshold"] == 0.75


def test_tc58_integration_config_validation_short_circuits_before_embeddings(
    base_config, candidate_config
):
    client = Mock()
    reg_eval = ParameterRegressionEvaluator(ResponseConsistencyEvaluator(client))
    bad_cand = {**candidate_config, "top_p": 1.5}

    result = reg_eval.evaluate(
        base_config,
        bad_cand,
        ["Base 1", "Base 2", "Base 3"],
        ["Cand 1", "Cand 2", "Cand 3"],
    )

    client.generate_embeddings.assert_not_called()
    assert result["passed"] is False
    assert result["gates"]["candidate_config_passed"] is False


def test_tc59_backward_compatibility_with_legacy_positional_signature(
    base_config, candidate_config
):
    class LegacyConsistencyEvaluator:
        def evaluate(
            self,
            responses,
            pair_threshold=0.80,
            average_threshold=0.80,
            minimum_threshold=0.60,
            pass_rate_threshold=0.80,
            **kwargs,
        ):
            return make_consistency_report(0.95, 0.85, 1.0, passed=True, include_raw=True)

    reg_eval = ParameterRegressionEvaluator(LegacyConsistencyEvaluator())

    result = reg_eval.evaluate(
        base_config,
        candidate_config,
        ["Base 1", "Base 2", "Base 3"],
        ["Cand 1", "Cand 2", "Cand 3"],
    )

    assert result["passed"] is True


def test_tc60_backward_compatibility_direct_response_consistency_evaluator_default_call():
    client = Mock()
    client.generate_embeddings.return_value = [
        [1.0, 0.0],
        [0.98, 0.20],
        [0.99, 0.14],
    ]
    consistency_eval = ResponseConsistencyEvaluator(client)

    default_report = consistency_eval.evaluate(["A", "B", "C"])
    assert "raw_metrics" not in default_report

    raw_report = consistency_eval.evaluate(["A", "B", "C"], include_raw_metrics=True)
    assert "raw_metrics" in raw_report
# =========================================================================
# Part B — Additional & Modified Test Functions
# =========================================================================

# 1. Integer passed=1 & Raw Metric Range Violations in Both Report Positions
@pytest.mark.parametrize("report_position", ["baseline", "candidate"])
@pytest.mark.parametrize(
    "report_builder, expected_msg_match",
    [
        pytest.param(
            lambda: {**make_consistency_report(), "passed": 1},
            r"passed.*bool",
            id="TC32b_passed_int_one",
        ),
        pytest.param(
            lambda: {**make_consistency_report(), "raw_metrics": "invalid"},
            r"raw_metrics",
            id="TC34_raw_metrics_not_dict",
        ),
        pytest.param(
            lambda: {
                **make_consistency_report(),
                "raw_metrics": {
                    "average_similarity": -1.01,
                    "minimum_similarity": 0.85,
                    "pairwise_pass_rate": 1.0,
                },
            },
            r"average_similarity",
            id="TC39b_raw_average_below_negative_one",
        ),
        pytest.param(
            lambda: {
                **make_consistency_report(),
                "raw_metrics": {
                    "average_similarity": 1.01,
                    "minimum_similarity": 0.85,
                    "pairwise_pass_rate": 1.0,
                },
            },
            r"average_similarity",
            id="TC39c_raw_average_above_one",
        ),
        pytest.param(
            lambda: {
                **make_consistency_report(),
                "raw_metrics": {
                    "average_similarity": 0.95,
                    "minimum_similarity": -1.01,
                    "pairwise_pass_rate": 1.0,
                },
            },
            r"minimum_similarity",
            id="TC39d_raw_minimum_below_negative_one",
        ),
        pytest.param(
            lambda: {
                **make_consistency_report(),
                "raw_metrics": {
                    "average_similarity": 0.95,
                    "minimum_similarity": 1.01,
                    "pairwise_pass_rate": 1.0,
                },
            },
            r"minimum_similarity",
            id="TC39e_raw_minimum_above_one",
        ),
        pytest.param(
            lambda: {
                **make_consistency_report(),
                "raw_metrics": {
                    "average_similarity": 0.95,
                    "minimum_similarity": 0.85,
                    "pairwise_pass_rate": -0.01,
                },
            },
            r"pairwise_pass_rate",
            id="TC39f_raw_pass_rate_below_zero",
        ),
        pytest.param(
            lambda: {
                **make_consistency_report(),
                "raw_metrics": {
                    "average_similarity": 0.95,
                    "minimum_similarity": 0.85,
                    "pairwise_pass_rate": 1.01,
                },
            },
            r"pairwise_pass_rate",
            id="TC39g_raw_pass_rate_above_one",
        ),
    ],
)
def test_tc32b_tc39g_additional_raw_metric_range_and_int_passed_both_positions(
    evaluator,
    mock_consistency_evaluator,
    base_config,
    candidate_config,
    sample_responses,
    report_position,
    report_builder,
    expected_msg_match,
):
    valid_rep = make_consistency_report()
    bad_rep = report_builder()

    if report_position == "baseline":
        mock_consistency_evaluator.evaluate.side_effect = [bad_rep, valid_rep]
    else:
        mock_consistency_evaluator.evaluate.side_effect = [valid_rep, bad_rep]

    with pytest.raises(ValueError, match=expected_msg_match):
        evaluator.evaluate(
            base_config, candidate_config, sample_responses, sample_responses
        )


# 2. Negative Cosine Similarity, Zero Tolerance & Exact Exception Identity
def test_tc49b_negative_cosine_similarity_and_zero_tolerance_boundaries(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    # Negative raw cosine values (-0.20 -> -0.35): delta = -0.15, drop = 0.15
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(-0.20, -0.40, 0.0, passed=True),
        make_consistency_report(-0.35, -0.50, 0.0, passed=True),
    ]

    result = evaluator.evaluate(
        base_config,
        candidate_config,
        sample_responses,
        sample_responses,
        max_average_drop=0.15,
        max_minimum_drop=0.10,
        max_pass_rate_drop=0.0,
    )

    assert result["passed"] is True
    assert result["regression_metrics"]["average_similarity"]["delta"] == -0.15
    assert result["regression_metrics"]["average_similarity"]["drop"] == 0.15
    assert result["regression_metrics"]["minimum_similarity"]["delta"] == -0.10
    assert result["regression_metrics"]["minimum_similarity"]["drop"] == 0.10
    assert result["regression_metrics"]["pairwise_pass_rate"]["delta"] == 0.0
    assert result["regression_metrics"]["pairwise_pass_rate"]["drop"] == 0.0


def test_tc49c_zero_tolerance_fails_on_smallest_positive_drop(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    mock_consistency_evaluator.evaluate.side_effect = [
        make_consistency_report(0.9500, 0.8500, 1.0000, passed=True),
        make_consistency_report(0.9499, 0.8500, 1.0000, passed=True),
    ]

    result = evaluator.evaluate(
        base_config,
        candidate_config,
        sample_responses,
        sample_responses,
        max_average_drop=0.0,
        max_minimum_drop=0.0,
        max_pass_rate_drop=0.0,
    )

    assert result["passed"] is False
    assert result["gates"]["average_regression_passed"] is False
    assert result["gates"]["minimum_regression_passed"] is True
    assert result["gates"]["pass_rate_regression_passed"] is True


def test_tc49d_dependency_exception_preserves_exact_instance_identity(
    evaluator, mock_consistency_evaluator, base_config, candidate_config, sample_responses
):
    sentinel_exc = RuntimeError("Exact backend failure instance")
    mock_consistency_evaluator.evaluate.side_effect = sentinel_exc

    with pytest.raises(RuntimeError) as exc_info:
        evaluator.evaluate(
            base_config, candidate_config, sample_responses, sample_responses
        )

    assert exc_info.value is sentinel_exc


# 3. Real Candidate Improvement Integration with Exact Embedding Calls
def test_tc54b_integration_real_candidate_improvement_with_exact_embedding_calls(
    base_config, candidate_config
):
    # Baseline has lower consistency (~0.84 avg); Candidate improves (~0.99 avg)
    base_resps = ["Base 1", "Base 2", "Base 3"]
    cand_resps = ["Cand 1", "Cand 2", "Cand 3"]

    client = Mock()
    client.generate_embeddings.side_effect = [
        [[1.0, 0.0], [0.85, 0.5268], [0.82, 0.5724]],
        [[1.0, 0.0], [0.99, 0.1411], [0.98, 0.1990]],
    ]
    reg_eval = ParameterRegressionEvaluator(ResponseConsistencyEvaluator(client))

    result = reg_eval.evaluate(
        base_config, candidate_config, base_resps, cand_resps
    )

    assert client.generate_embeddings.call_args_list == [
        call(base_resps),
        call(cand_resps),
    ]
    assert result["passed"] is True
    assert result["gates"]["baseline_consistency_passed"] is True
    assert result["gates"]["candidate_consistency_passed"] is True
    assert result["gates"]["average_regression_passed"] is True
    assert result["regression_metrics"]["average_similarity"]["delta"] > 0.0
    assert result["regression_metrics"]["average_similarity"]["drop"] == 0.0
    assert result["regression_metrics"]["minimum_similarity"]["delta"] > 0.0
    assert result["regression_metrics"]["minimum_similarity"]["drop"] == 0.0


# 4. TC60 — Default, Explicit False, Enabled Report Compatibility & Invalid Flag Validation
def test_tc60_default_explicit_false_and_enabled_raw_metrics_compatibility():
    client = Mock()
    client.generate_embeddings.return_value = [
        [1.0, 0.0],
        [0.99, 0.14],
        [0.98, 0.20],
    ]
    consistency_eval = ResponseConsistencyEvaluator(client)
    responses = ["A", "B", "C"]

    default_report = consistency_eval.evaluate(responses)
    explicit_false_report = consistency_eval.evaluate(responses, include_raw_metrics=False)
    enabled_report = consistency_eval.evaluate(responses, include_raw_metrics=True)

    assert "raw_metrics" not in default_report
    assert "raw_metrics" not in explicit_false_report
    assert default_report == explicit_false_report
    assert "raw_metrics" in enabled_report
    assert set(enabled_report["raw_metrics"].keys()) == {
        "average_similarity",
        "minimum_similarity",
        "maximum_similarity",
        "pairwise_pass_rate",
    }


@pytest.mark.parametrize(
    "invalid_flag",
    [1, 0, "true", "false", None, [], {}],
)
def test_tc60b_invalid_include_raw_metrics_flag_raises_value_error(invalid_flag):
    client = Mock()
    consistency_eval = ResponseConsistencyEvaluator(client)

    with pytest.raises(ValueError, match="include_raw_metrics"):
        consistency_eval.evaluate(["A", "B", "C"], include_raw_metrics=invalid_flag)

    client.generate_embeddings.assert_not_called()
