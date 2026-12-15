"""Comprehensive pytest suite for PromptRegressionEvaluator (Part B)."""

from __future__ import annotations

import copy
import json
import math
from unittest.mock import MagicMock, Mock, call

import pytest

from evaluators.prompt_regression_evaluator import PromptRegressionEvaluator
from evaluators.prompt_response_evaluator import PromptResponseEvaluator


def make_case(
    test_id: str = "TC001",
    critical: bool = False,
    baseline_response: str = '{"answer":"Hello"}',
    candidate_response: str = '{"answer":"Hello"}',
) -> dict:
    """Build a valid dataset entry with default configuration."""
    return {
        "test_id": test_id,
        "critical": critical,
        "baseline_response": baseline_response,
        "candidate_response": candidate_response,
        "required_fields": {"answer": str},
        "required_phrases": [],
        "forbidden_phrases": [],
        "expected_values": {},
        "allow_extra_fields": True,
    }


def _make_dataset(count: int, critical_indices: set[int] | None = None) -> list[dict]:
    """Generate a list of valid dataset cases TC001..TC{count:03d}."""
    critical_indices = critical_indices or set()
    return [
        make_case(
            test_id=f"TC{idx + 1:03d}",
            critical=(idx in critical_indices),
        )
        for idx in range(count)
    ]


@pytest.fixture
def response_evaluator() -> Mock:
    """Mocked PromptResponseEvaluator dependency."""
    return Mock(spec=PromptResponseEvaluator)


@pytest.fixture
def regression_evaluator(response_evaluator: Mock) -> PromptRegressionEvaluator:
    """PromptRegressionEvaluator initialized with a mocked dependency."""
    return PromptRegressionEvaluator(response_evaluator)


# ---------------------------------------------------------------------------
# Group A — Classification and Aggregation (TC01 - TC12)
# ---------------------------------------------------------------------------


def test_tc01_single_stable_pass(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC01: Single case passing in both versions is classified as stable_pass."""
    response_evaluator.evaluate.side_effect = [{"passed": True}, {"passed": True}]
    report = regression_evaluator.evaluate([make_case("TC001")], "v1", "v2")

    assert report["passed"] is True
    assert report["total_cases"] == 1
    assert report["stable_pass_count"] == 1
    assert report["regression_count"] == 0
    assert report["recovery_count"] == 0
    assert report["stable_fail_count"] == 0
    assert report["results"][0]["classification"] == "stable_pass"


def test_tc02_single_regression(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC02: Single case passing baseline and failing candidate is classified as regression."""
    response_evaluator.evaluate.side_effect = [{"passed": True}, {"passed": False}]
    report = regression_evaluator.evaluate([make_case("TC001")], "v1", "v2")

    assert report["passed"] is False
    assert report["regression_count"] == 1
    assert report["regression_ids"] == ["TC001"]
    assert report["results"][0]["classification"] == "regression"


def test_tc03_single_recovery(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC03: Single case failing baseline and passing candidate is classified as recovery."""
    response_evaluator.evaluate.side_effect = [{"passed": False}, {"passed": True}]
    report = regression_evaluator.evaluate([make_case("TC001")], "v1", "v2")

    assert report["passed"] is True
    assert report["recovery_count"] == 1
    assert report["recovery_ids"] == ["TC001"]
    assert report["results"][0]["classification"] == "recovery"


def test_tc04_single_stable_failure(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC04: Single case failing in both versions is classified as stable_fail."""
    response_evaluator.evaluate.side_effect = [{"passed": False}, {"passed": False}]
    report = regression_evaluator.evaluate([make_case("TC001")], "v1", "v2", min_candidate_pass_rate=0.0)

    assert report["passed"] is True
    assert report["stable_fail_count"] == 1
    assert report["regression_count"] == 0
    assert report["results"][0]["classification"] == "stable_fail"


def test_tc05_all_four_classifications_in_one_dataset(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC05: Dataset with one stable_pass, one regression, one recovery, and one stable_fail."""
    dataset = _make_dataset(4)
    response_evaluator.evaluate.side_effect = [
        {"passed": True}, {"passed": True},    # TC001: stable_pass
        {"passed": True}, {"passed": False},   # TC002: regression
        {"passed": False}, {"passed": True},   # TC003: recovery
        {"passed": False}, {"passed": False},  # TC004: stable_fail
    ]
    report = regression_evaluator.evaluate(dataset, "v1", "v2")

    assert report["total_cases"] == 4
    assert report["stable_pass_count"] == 1
    assert report["regression_count"] == 1
    assert report["recovery_count"] == 1
    assert report["stable_fail_count"] == 1
    assert [r["classification"] for r in report["results"]] == [
        "stable_pass",
        "regression",
        "recovery",
        "stable_fail",
    ]


def test_tc06_all_cases_stable_pass(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC06: All cases passing in both versions yield 1.0 pass rates and 0.0 delta/drop."""
    dataset = _make_dataset(3)
    response_evaluator.evaluate.side_effect = [{"passed": True}] * 6
    report = regression_evaluator.evaluate(dataset, "v1", "v2")

    assert report["passed"] is True
    assert report["baseline_pass_rate"] == 1.0
    assert report["candidate_pass_rate"] == 1.0
    assert report["pass_rate_delta"] == 0.0
    assert report["pass_rate_drop"] == 0.0


def test_tc07_all_cases_stable_fail(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC07: All cases failing in both versions yield 0.0 pass rates and 0.0 delta/drop."""
    dataset = _make_dataset(3)
    response_evaluator.evaluate.side_effect = [{"passed": False}] * 6
    report = regression_evaluator.evaluate(dataset, "v1", "v2")

    assert report["passed"] is False
    assert report["baseline_pass_rate"] == 0.0
    assert report["candidate_pass_rate"] == 0.0
    assert report["pass_rate_delta"] == 0.0
    assert report["pass_rate_drop"] == 0.0
    assert report["gates"]["candidate_pass_rate_passed"] is False
    assert report["gates"]["pass_rate_regression_passed"] is True


def test_tc08_all_baseline_failures_recovered(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC08: Full recovery from 0.0 to 1.0 produces delta=1.0 and drop=0.0."""
    dataset = _make_dataset(3)
    response_evaluator.evaluate.side_effect = [
        {"passed": False}, {"passed": True},
        {"passed": False}, {"passed": True},
        {"passed": False}, {"passed": True},
    ]
    report = regression_evaluator.evaluate(dataset, "v1", "v2")

    assert report["passed"] is True
    assert report["baseline_pass_rate"] == 0.0
    assert report["candidate_pass_rate"] == 1.0
    assert report["pass_rate_delta"] == 1.0
    assert report["pass_rate_drop"] == 0.0
    assert report["recovery_count"] == 3
    assert report["recovery_ids"] == ["TC001", "TC002", "TC003"]


def test_tc09_all_baseline_passes_regress(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC09: Total regression from 1.0 to 0.0 produces delta=-1.0 and drop=1.0."""
    dataset = _make_dataset(2)
    response_evaluator.evaluate.side_effect = [
        {"passed": True}, {"passed": False},
        {"passed": True}, {"passed": False},
    ]
    report = regression_evaluator.evaluate(dataset, "v1", "v2")

    assert report["passed"] is False
    assert report["baseline_pass_rate"] == 1.0
    assert report["candidate_pass_rate"] == 0.0
    assert report["pass_rate_delta"] == -1.0
    assert report["pass_rate_drop"] == 1.0
    assert report["regression_count"] == 2
    assert report["regression_ids"] == ["TC001", "TC002"]


def test_tc10_multiple_regression_ids_preserve_dataset_order(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC10: regression_ids preserves exact dataset order regardless of ID sorting."""
    dataset = [
        make_case("TC_Z"),
        make_case("TC_A"),
        make_case("TC_M"),
    ]
    response_evaluator.evaluate.side_effect = [
        {"passed": True}, {"passed": False},  # TC_Z regresses
        {"passed": True}, {"passed": True},   # TC_A stable_pass
        {"passed": True}, {"passed": False},  # TC_M regresses
    ]
    report = regression_evaluator.evaluate(dataset, "v1", "v2")

    assert report["regression_ids"] == ["TC_Z", "TC_M"]


def test_tc11_multiple_recovery_ids_preserve_dataset_order(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC11: recovery_ids preserves exact dataset order regardless of ID sorting."""
    dataset = [
        make_case("CASE_9"),
        make_case("CASE_1"),
        make_case("CASE_5"),
    ]
    response_evaluator.evaluate.side_effect = [
        {"passed": False}, {"passed": True},   # CASE_9 recovers
        {"passed": False}, {"passed": False},  # CASE_1 stable_fail
        {"passed": False}, {"passed": True},   # CASE_5 recovers
    ]
    report = regression_evaluator.evaluate(dataset, "v1", "v2")

    assert report["recovery_ids"] == ["CASE_9", "CASE_5"]


def test_tc12_mixed_dataset_aggregation(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC12: 4 stable_pass, 2 regression, 3 recovery, 1 stable_fail -> 60% baseline, 70% candidate, +10pp delta."""
    dataset = _make_dataset(10)
    outcomes = (
        [({"passed": True}, {"passed": True})] * 4
        + [({"passed": True}, {"passed": False})] * 2
        + [({"passed": False}, {"passed": True})] * 3
        + [({"passed": False}, {"passed": False})] * 1
    )
    response_evaluator.evaluate.side_effect = [item for pair in outcomes for item in pair]

    report = regression_evaluator.evaluate(dataset, "v1", "v2")

    assert report["total_cases"] == 10
    assert report["baseline_passed_count"] == 6
    assert report["baseline_failed_count"] == 4
    assert report["candidate_passed_count"] == 7
    assert report["candidate_failed_count"] == 3
    assert report["stable_pass_count"] == 4
    assert report["regression_count"] == 2
    assert report["recovery_count"] == 3
    assert report["stable_fail_count"] == 1
    assert report["baseline_pass_rate"] == 0.6
    assert report["candidate_pass_rate"] == 0.7
    assert report["pass_rate_delta"] == 0.1
    assert report["pass_rate_drop"] == 0.0
    assert report["regression_ids"] == ["TC005", "TC006"]
    assert report["recovery_ids"] == ["TC007", "TC008", "TC009"]


# ---------------------------------------------------------------------------
# Group B — Independent Quality Gates (TC13 - TC26)
# ---------------------------------------------------------------------------


def test_tc13_all_four_gates_pass(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC13: All four quality gates pass -> overall True and empty failure_reasons."""
    dataset = _make_dataset(10)
    outcomes = (
        [({"passed": True}, {"passed": True})] * 7
        + [({"passed": True}, {"passed": False})] * 1
        + [({"passed": False}, {"passed": True})] * 1
        + [({"passed": False}, {"passed": False})] * 1
    )
    response_evaluator.evaluate.side_effect = [item for pair in outcomes for item in pair]

    report = regression_evaluator.evaluate(dataset, "v1", "v2", min_candidate_pass_rate=0.80, max_pass_rate_drop=0.10, max_regressions=1)

    assert report["passed"] is True
    assert report["gates"] == {
        "candidate_pass_rate_passed": True,
        "pass_rate_regression_passed": True,
        "regression_count_passed": True,
        "critical_regression_passed": True,
    }
    assert report["failure_reasons"] == []
    assert report["reason"] == "Prompt regression evaluation passed."


def test_tc14_only_candidate_pass_rate_gate_fails(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC14: Only candidate_pass_rate_passed fails while other three gates pass."""
    dataset = _make_dataset(2)
    response_evaluator.evaluate.side_effect = [
        {"passed": True}, {"passed": True},
        {"passed": False}, {"passed": False},
    ]
    report = regression_evaluator.evaluate(dataset, "v1", "v2", min_candidate_pass_rate=0.80, max_pass_rate_drop=0.10, max_regressions=0)

    assert report["passed"] is False
    assert report["gates"] == {
        "candidate_pass_rate_passed": False,
        "pass_rate_regression_passed": True,
        "regression_count_passed": True,
        "critical_regression_passed": True,
    }
    assert report["failure_reasons"] == ["Candidate pass rate is below the threshold."]


def test_tc15_only_pass_rate_regression_gate_fails(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC15: Only pass_rate_regression_passed fails while other three gates pass."""
    dataset = _make_dataset(10)
    outcomes = (
        [({"passed": True}, {"passed": True})] * 8
        + [({"passed": True}, {"passed": False})] * 2
    )
    response_evaluator.evaluate.side_effect = [item for pair in outcomes for item in pair]

    report = regression_evaluator.evaluate(dataset, "v1", "v2", min_candidate_pass_rate=0.80, max_pass_rate_drop=0.10, max_regressions=2)

    assert report["passed"] is False
    assert report["gates"] == {
        "candidate_pass_rate_passed": True,
        "pass_rate_regression_passed": False,
        "regression_count_passed": True,
        "critical_regression_passed": True,
    }
    assert report["failure_reasons"] == ["Pass rate drop exceeded the allowed tolerance."]


def test_tc16_only_regression_count_gate_fails(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC16: Only regression_count_passed fails while other three gates pass."""
    dataset = _make_dataset(10)
    outcomes = (
        [({"passed": True}, {"passed": True})] * 8
        + [({"passed": True}, {"passed": False})] * 1
        + [({"passed": False}, {"passed": True})] * 1
    )
    response_evaluator.evaluate.side_effect = [item for pair in outcomes for item in pair]

    report = regression_evaluator.evaluate(dataset, "v1", "v2", min_candidate_pass_rate=0.80, max_pass_rate_drop=0.10, max_regressions=0)

    assert report["passed"] is False
    assert report["gates"] == {
        "candidate_pass_rate_passed": True,
        "pass_rate_regression_passed": True,
        "regression_count_passed": False,
        "critical_regression_passed": True,
    }
    assert report["failure_reasons"] == ["Regression count exceeded the allowed limit."]


def test_tc17_only_critical_regression_gate_fails(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC17: Only critical_regression_passed fails while other three gates pass."""
    dataset = _make_dataset(10, critical_indices={8})
    outcomes = (
        [({"passed": True}, {"passed": True})] * 8
        + [({"passed": True}, {"passed": False})] * 1
        + [({"passed": False}, {"passed": True})] * 1
    )
    response_evaluator.evaluate.side_effect = [item for pair in outcomes for item in pair]

    report = regression_evaluator.evaluate(dataset, "v1", "v2", min_candidate_pass_rate=0.80, max_pass_rate_drop=0.10, max_regressions=1)

    assert report["passed"] is False
    assert report["gates"] == {
        "candidate_pass_rate_passed": True,
        "pass_rate_regression_passed": True,
        "regression_count_passed": True,
        "critical_regression_passed": False,
    }
    assert report["failure_reasons"] == ["Critical prompt regressions detected."]


def test_tc18_all_four_gates_fail_ordered_reasons(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC18: All four gates fail and report exact failure messages in mandatory order."""
    dataset = _make_dataset(2, critical_indices={0})
    response_evaluator.evaluate.side_effect = [
        {"passed": True}, {"passed": False},
        {"passed": True}, {"passed": False},
    ]

    report = regression_evaluator.evaluate(dataset, "v1", "v2", min_candidate_pass_rate=0.80, max_pass_rate_drop=0.10, max_regressions=0)

    assert report["passed"] is False
    assert report["gates"] == {
        "candidate_pass_rate_passed": False,
        "pass_rate_regression_passed": False,
        "regression_count_passed": False,
        "critical_regression_passed": False,
    }
    assert report["failure_reasons"] == [
        "Candidate pass rate is below the threshold.",
        "Pass rate drop exceeded the allowed tolerance.",
        "Regression count exceeded the allowed limit.",
        "Critical prompt regressions detected.",
    ]
    assert report["reason"] == "Prompt regression evaluation failed."


def test_tc19_tc20_candidate_pass_rate_boundary(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC19 & TC20: Candidate pass rate equal to min passes; strictly below fails."""
    dataset = _make_dataset(5)
    outcomes = (
        [({"passed": True}, {"passed": True})] * 4
        + [({"passed": False}, {"passed": False})] * 1
    )
    response_evaluator.evaluate.side_effect = [item for pair in outcomes for item in pair]
    pass_report = regression_evaluator.evaluate(dataset, "v1", "v2", min_candidate_pass_rate=0.80)
    assert pass_report["gates"]["candidate_pass_rate_passed"] is True

    response_evaluator.evaluate.side_effect = [item for pair in outcomes for item in pair]
    fail_report = regression_evaluator.evaluate(dataset, "v1", "v2", min_candidate_pass_rate=0.81)
    assert fail_report["gates"]["candidate_pass_rate_passed"] is False


def test_tc21_tc22_pass_rate_drop_tolerance_boundary(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC21 & TC22: Pass rate drop equal to tolerance passes; exceeding tolerance fails."""
    dataset = _make_dataset(10)
    outcomes = (
        [({"passed": True}, {"passed": True})] * 8
        + [({"passed": True}, {"passed": False})] * 2
    )
    response_evaluator.evaluate.side_effect = [item for pair in outcomes for item in pair]
    pass_report = regression_evaluator.evaluate(dataset, "v1", "v2", max_pass_rate_drop=0.20, max_regressions=2)
    assert pass_report["gates"]["pass_rate_regression_passed"] is True

    response_evaluator.evaluate.side_effect = [item for pair in outcomes for item in pair]
    fail_report = regression_evaluator.evaluate(dataset, "v1", "v2", max_pass_rate_drop=0.19, max_regressions=2)
    assert fail_report["gates"]["pass_rate_regression_passed"] is False


def test_tc23_tc24_regression_count_boundary(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC23 & TC24: Regression count equal to max_regressions passes; exceeding fails."""
    dataset = _make_dataset(10)
    outcomes = (
        [({"passed": True}, {"passed": True})] * 8
        + [({"passed": True}, {"passed": False})] * 1
        + [({"passed": False}, {"passed": True})] * 1
    )
    response_evaluator.evaluate.side_effect = [item for pair in outcomes for item in pair]
    pass_report = regression_evaluator.evaluate(dataset, "v1", "v2", max_regressions=1)
    assert pass_report["gates"]["regression_count_passed"] is True

    response_evaluator.evaluate.side_effect = [item for pair in outcomes for item in pair]
    fail_report = regression_evaluator.evaluate(dataset, "v1", "v2", max_regressions=0)
    assert fail_report["gates"]["regression_count_passed"] is False


def test_tc25_tc26_default_thresholds_drop_010_and_zero_regressions(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC25 & TC26: Default max_pass_rate_drop is 0.05 and max_regressions is 0."""
    dataset = _make_dataset(10)
    outcomes = (
        [({"passed": True}, {"passed": True})] * 8
        + [({"passed": True}, {"passed": False})] * 1
        + [({"passed": False}, {"passed": False})] * 1
    )
    response_evaluator.evaluate.side_effect = [item for pair in outcomes for item in pair]

    report = regression_evaluator.evaluate(dataset, "v1", "v2")

    assert report["thresholds"]["max_pass_rate_drop"] == 0.05
    assert report["thresholds"]["max_regressions"] == 0
    assert report["pass_rate_drop"] == 0.1
    assert report["gates"]["pass_rate_regression_passed"] is False
    assert report["gates"]["regression_count_passed"] is False
    assert report["passed"] is False


# ---------------------------------------------------------------------------
# Group C — Critical Regressions and Recovery (TC27 - TC34)
# ---------------------------------------------------------------------------


def test_tc27_tc28_tc29_critical_non_regressions_do_not_trigger_critical_gate(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC27-TC29: Critical stable_pass, stable_fail, and recovery do not count as critical regressions."""
    dataset = _make_dataset(3, critical_indices={0, 1, 2})
    response_evaluator.evaluate.side_effect = [
        {"passed": True}, {"passed": True},    # TC001: critical stable_pass
        {"passed": False}, {"passed": False},  # TC002: critical stable_fail
        {"passed": False}, {"passed": True},   # TC003: critical recovery
    ]
    report = regression_evaluator.evaluate(dataset, "v1", "v2", min_candidate_pass_rate=0.5)

    assert report["critical_regression_count"] == 0
    assert report["critical_regression_ids"] == []
    assert report["gates"]["critical_regression_passed"] is True
    assert report["passed"] is True


def test_tc30_tc31_critical_vs_non_critical_regression(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC30 & TC31: Critical regression fails critical gate; non-critical regression passes critical gate."""
    # TC30: Critical regression
    response_evaluator.evaluate.side_effect = [{"passed": True}, {"passed": False}]
    crit_report = regression_evaluator.evaluate([make_case("TC001", critical=True)], "v1", "v2", min_candidate_pass_rate=0.0, max_pass_rate_drop=1.0, max_regressions=1)
    assert crit_report["critical_regression_count"] == 1
    assert crit_report["critical_regression_ids"] == ["TC001"]
    assert crit_report["gates"]["critical_regression_passed"] is False

    # TC31: Non-critical regression
    response_evaluator.evaluate.side_effect = [{"passed": True}, {"passed": False}]
    non_crit_report = regression_evaluator.evaluate([make_case("TC001", critical=False)], "v1", "v2", min_candidate_pass_rate=0.0, max_pass_rate_drop=1.0, max_regressions=1)
    assert non_crit_report["critical_regression_count"] == 0
    assert non_crit_report["critical_regression_ids"] == []
    assert non_crit_report["gates"]["critical_regression_passed"] is True


def test_tc32_multiple_critical_regressions_ordered_ids(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC32: Multiple critical regressions track exact count and dataset-ordered IDs."""
    dataset = [
        make_case("CRIT_B", critical=True),
        make_case("NON_CRIT", critical=False),
        make_case("CRIT_A", critical=True),
    ]
    response_evaluator.evaluate.side_effect = [
        {"passed": True}, {"passed": False},
        {"passed": True}, {"passed": False},
        {"passed": True}, {"passed": False},
    ]
    report = regression_evaluator.evaluate(dataset, "v1", "v2")

    assert report["regression_count"] == 3
    assert report["regression_ids"] == ["CRIT_B", "NON_CRIT", "CRIT_A"]
    assert report["critical_regression_count"] == 2
    assert report["critical_regression_ids"] == ["CRIT_B", "CRIT_A"]


def test_tc33_critical_regression_despite_improved_overall_rate(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC33: Overall evaluation still fails if a critical case regresses even when pass rate increases."""
    dataset = _make_dataset(5, critical_indices={0})
    response_evaluator.evaluate.side_effect = [
        {"passed": True}, {"passed": False},   # TC001: critical regression
        {"passed": False}, {"passed": True},   # TC002: recovery
        {"passed": False}, {"passed": True},   # TC003: recovery
        {"passed": False}, {"passed": True},   # TC004: recovery
        {"passed": True}, {"passed": True},    # TC005: stable_pass
    ]
    report = regression_evaluator.evaluate(dataset, "v1", "v2", max_regressions=1)

    assert report["baseline_pass_rate"] == 0.4
    assert report["candidate_pass_rate"] == 0.8
    assert report["pass_rate_delta"] == 0.4
    assert report["pass_rate_drop"] == 0.0
    assert report["gates"]["candidate_pass_rate_passed"] is True
    assert report["gates"]["pass_rate_regression_passed"] is True
    assert report["gates"]["regression_count_passed"] is True
    assert report["gates"]["critical_regression_passed"] is False
    assert report["passed"] is False


def test_tc34_regression_and_recovery_cancel_out(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC34: Equal regressions and recoveries result in drop=0.0 while regression_count remains positive."""
    dataset = _make_dataset(2)
    response_evaluator.evaluate.side_effect = [
        {"passed": True}, {"passed": False},   # TC001: regression
        {"passed": False}, {"passed": True},   # TC002: recovery
    ]
    report = regression_evaluator.evaluate(dataset, "v1", "v2", min_candidate_pass_rate=0.5)

    assert report["baseline_pass_rate"] == 0.5
    assert report["candidate_pass_rate"] == 0.5
    assert report["pass_rate_delta"] == 0.0
    assert report["pass_rate_drop"] == 0.0
    assert report["regression_count"] == 1
    assert report["recovery_count"] == 1
    assert report["gates"]["pass_rate_regression_passed"] is True
    assert report["gates"]["regression_count_passed"] is False
    assert report["passed"] is False


# ---------------------------------------------------------------------------
# Group D — Input and Configuration Validation (TC35 - TC59)
# ---------------------------------------------------------------------------


def test_tc35_tc36_tc37_invalid_dependency_raises_value_error() -> None:
    """TC35-TC37: None dependency, missing evaluate, or non-callable evaluate raise ValueError."""
    with pytest.raises(ValueError):
        PromptRegressionEvaluator(None)

    class NoEvaluate:
        pass

    with pytest.raises(ValueError):
        PromptRegressionEvaluator(NoEvaluate())

    class NonCallableEvaluate:
        evaluate = "not_a_function"

    with pytest.raises(ValueError):
        PromptRegressionEvaluator(NonCallableEvaluate())


@pytest.mark.parametrize(
    ("baseline_ver", "candidate_ver"),
    [
        pytest.param(None, "v2", id="TC38_baseline_version_none"),
        pytest.param("   \t\n ", "v2", id="TC39_baseline_version_whitespace"),
        pytest.param("v1", 123, id="TC40_candidate_version_int"),
        pytest.param("v1", "", id="TC41_candidate_version_empty"),
    ],
)
def test_tc38_to_tc41_invalid_prompt_versions_raise_value_error(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: Mock,
    baseline_ver: object,
    candidate_ver: object,
) -> None:
    """TC38-TC41: Invalid prompt versions raise ValueError before calling dependency."""
    with pytest.raises(ValueError):
        regression_evaluator.evaluate([make_case()], baseline_ver, candidate_ver)  # type: ignore[arg-type]
    response_evaluator.evaluate.assert_not_called()


@pytest.mark.parametrize(
    "bad_dataset",
    [
        pytest.param(None, id="TC42_dataset_none"),
        pytest.param((make_case(),), id="TC43_dataset_tuple"),
        pytest.param([], id="TC44_dataset_empty"),
        pytest.param(["not_a_dict"], id="TC45_dataset_entry_not_dict"),
    ],
)
def test_tc42_to_tc45_invalid_dataset_container_or_entry_raises_value_error(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: Mock,
    bad_dataset: object,
) -> None:
    """TC42-TC45: Invalid dataset container or non-dict entry raises ValueError."""
    with pytest.raises(ValueError):
        regression_evaluator.evaluate(bad_dataset, "v1", "v2")  # type: ignore[arg-type]
    response_evaluator.evaluate.assert_not_called()


@pytest.mark.parametrize(
    "missing_field",
    [
        "test_id",
        "critical",
        "baseline_response",
        "candidate_response",
        "required_fields",
        "required_phrases",
        "forbidden_phrases",
        "expected_values",
        "allow_extra_fields",
    ],
)
def test_tc46_missing_mandatory_dataset_field_raises_value_error(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: Mock,
    missing_field: str,
) -> None:
    """TC46: Missing any of the nine mandatory dataset fields raises ValueError."""
    case = make_case()
    del case[missing_field]
    with pytest.raises(ValueError):
        regression_evaluator.evaluate([case], "v1", "v2")
    response_evaluator.evaluate.assert_not_called()


@pytest.mark.parametrize(
    "dataset_factory",
    [
        pytest.param(lambda: [make_case(test_id=123)], id="TC47_test_id_not_str"),  # type: ignore[arg-type]
        pytest.param(lambda: [make_case(test_id="   ")], id="TC48_test_id_whitespace"),
        pytest.param(
            lambda: [make_case(test_id="TC001"), make_case(test_id="TC001")],
            id="TC49_duplicate_test_ids",
        ),
        pytest.param(
            lambda: [make_case(test_id="TC001"), make_case(test_id="  TC001  ")],
            id="TC50_duplicate_test_ids_after_trimming",
        ),
        pytest.param(lambda: [make_case(critical=1)], id="TC51_critical_int_1"),  # type: ignore[arg-type]
        pytest.param(
            lambda: [{**make_case(), "allow_extra_fields": 0}],
            id="TC52_allow_extra_fields_int_0",
        ),
        pytest.param(
            lambda: [make_case(baseline_response=None)],  # type: ignore[arg-type]
            id="TC53_baseline_response_not_str",
        ),
        pytest.param(
            lambda: [make_case(candidate_response=["json"])],  # type: ignore[arg-type]
            id="TC54_candidate_response_not_str",
        ),
        pytest.param(
            lambda: [{**make_case(), "required_fields": ["answer"]}],
            id="TC55_required_fields_not_dict",
        ),
        pytest.param(
            lambda: [{**make_case(), "expected_values": []}],
            id="TC56_expected_values_not_dict",
        ),
        pytest.param(
            lambda: [{**make_case(), "required_phrases": "hello"}],
            id="TC57_required_phrases_not_list",
        ),
        pytest.param(
            lambda: [{**make_case(), "forbidden_phrases": {"bad"}}],
            id="TC58_forbidden_phrases_not_list",
        ),
    ],
)
def test_tc47_to_tc58_invalid_dataset_field_types_and_duplicates(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: Mock,
    dataset_factory: object,
) -> None:
    """TC47-TC58: Invalid dataset field types and duplicate test IDs raise ValueError."""
    dataset = dataset_factory()  # type: ignore[operator]
    with pytest.raises(ValueError):
        regression_evaluator.evaluate(dataset, "v1", "v2")
    response_evaluator.evaluate.assert_not_called()


def test_tc59_last_dataset_entry_structurally_invalid_before_any_dependency_call(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC59: Validation scans the entire dataset before making the first dependency call."""
    dataset = [
        make_case("TC001"),
        make_case("TC002"),
        {**make_case("TC003"), "critical": "not_a_bool"},
    ]
    with pytest.raises(ValueError):
        regression_evaluator.evaluate(dataset, "v1", "v2")
    response_evaluator.evaluate.assert_not_called()


# ---------------------------------------------------------------------------
# Group E — Threshold Validation and Precision (TC60 - TC72)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "threshold_overrides",
    [
        pytest.param({"min_candidate_pass_rate": True}, id="TC60_min_rate_bool"),
        pytest.param({"min_candidate_pass_rate": "0.8"}, id="TC61_min_rate_str"),
        pytest.param({"min_candidate_pass_rate": -0.01}, id="TC62a_min_rate_negative"),
        pytest.param({"min_candidate_pass_rate": 1.01}, id="TC62b_min_rate_above_one"),
        pytest.param({"min_candidate_pass_rate": math.nan}, id="TC63a_min_rate_nan"),
        pytest.param({"min_candidate_pass_rate": math.inf}, id="TC63b_min_rate_inf"),
        pytest.param({"max_pass_rate_drop": False}, id="TC64a_max_drop_bool"),
        pytest.param({"max_pass_rate_drop": "0.1"}, id="TC64b_max_drop_str"),
        pytest.param({"max_pass_rate_drop": -0.1}, id="TC65a_max_drop_negative"),
        pytest.param({"max_pass_rate_drop": 1.5}, id="TC65b_max_drop_above_one"),
        pytest.param({"max_pass_rate_drop": math.nan}, id="TC66a_max_drop_nan"),
        pytest.param({"max_pass_rate_drop": -math.inf}, id="TC66b_max_drop_neg_inf"),
        pytest.param({"max_regressions": True}, id="TC67_max_regressions_bool"),
        pytest.param({"max_regressions": 1.5}, id="TC68_max_regressions_float"),
        pytest.param({"max_regressions": -1}, id="TC69_max_regressions_negative"),
    ],
)
def test_tc60_to_tc69_invalid_thresholds_raise_value_error(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: Mock,
    threshold_overrides: dict,
) -> None:
    """TC60-TC69: Malformed, boolean, non-finite, or out-of-range thresholds raise ValueError."""
    with pytest.raises(ValueError):
        regression_evaluator.evaluate([make_case()], "v1", "v2", **threshold_overrides)
    response_evaluator.evaluate.assert_not_called()


def test_tc70_threshold_boundaries_zero_and_one_accepted(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC70: Exact boundary values 0, 0.0, 1, and 1.0 are accepted for thresholds."""
    response_evaluator.evaluate.side_effect = [{"passed": False}, {"passed": False}]
    report_zero = regression_evaluator.evaluate([make_case()], "v1", "v2", min_candidate_pass_rate=0, max_pass_rate_drop=0.0, max_regressions=0)
    assert report_zero["passed"] is True

    response_evaluator.evaluate.side_effect = [{"passed": True}, {"passed": True}]
    report_one = regression_evaluator.evaluate([make_case()], "v1", "v2", min_candidate_pass_rate=1, max_pass_rate_drop=1.0, max_regressions=1)
    assert report_one["passed"] is True


def test_tc71_exact_fraction_based_drop_boundary(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC71: 8/10 -> 7/10 drop (0.10) passes max_pass_rate_drop=0.10 without float rounding error."""
    dataset = _make_dataset(10)
    outcomes = (
        [({"passed": True}, {"passed": True})] * 7
        + [({"passed": True}, {"passed": False})] * 1
        + [({"passed": False}, {"passed": False})] * 2
    )
    response_evaluator.evaluate.side_effect = [item for pair in outcomes for item in pair]

    report = regression_evaluator.evaluate(dataset, "v1", "v2", min_candidate_pass_rate=0.70, max_pass_rate_drop=0.10, max_regressions=1)

    assert report["baseline_pass_rate"] == 0.8
    assert report["candidate_pass_rate"] == 0.7
    assert report["pass_rate_drop"] == 0.1
    assert report["gates"]["pass_rate_regression_passed"] is True
    assert report["passed"] is True


@pytest.mark.parametrize(
    ("outcomes", "thresholds", "expected_gate", "expected_value"),
    [
        pytest.param(
            [({"passed": True}, {"passed": True})] * 2 + [({"passed": False}, {"passed": False})],
            {"min_candidate_pass_rate": 0.6667, "max_pass_rate_drop": 1.0, "max_regressions": 0},
            "candidate_pass_rate_passed",
            0.6667,
            id="TC72a_raw_2_thirds_vs_0_6667_threshold",
        ),
        pytest.param(
            [({"passed": True}, {"passed": True})] * 2 + [({"passed": True}, {"passed": False})],
            {"min_candidate_pass_rate": 0.0, "max_pass_rate_drop": 0.3333, "max_regressions": 1},
            "pass_rate_regression_passed",
            0.3333,
            id="TC72b_raw_1_third_drop_vs_0_3333_threshold",
        ),
    ],
)
def test_tc72_raw_metric_controls_gate_and_report_precision(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: Mock,
    outcomes: list,
    thresholds: dict,
    expected_gate: str,
    expected_value: float,
) -> None:
    """TC72: Unrounded Fraction metrics control gates while reported metrics use four decimals."""
    dataset = _make_dataset(len(outcomes))
    response_evaluator.evaluate.side_effect = [item for pair in outcomes for item in pair]

    report = regression_evaluator.evaluate(dataset, "v1", "v2", **thresholds)

    assert report["gates"][expected_gate] is False
    if expected_gate == "candidate_pass_rate_passed":
        assert report["candidate_pass_rate"] == expected_value
    else:
        assert report["pass_rate_drop"] == expected_value

    # Gate decisions use the configured threshold before the report rounds it.
    response_evaluator.evaluate.side_effect = [{"passed": True}, {"passed": True}]
    precision_report = regression_evaluator.evaluate([make_case()], "v1", "v2", min_candidate_pass_rate=0.80004)
    assert precision_report["thresholds"]["min_candidate_pass_rate"] == 0.8
    assert precision_report["gates"]["candidate_pass_rate_passed"] is True


# ---------------------------------------------------------------------------
# Group F — Dependency Orchestration and Report Validation (TC73 - TC84)
# ---------------------------------------------------------------------------


def test_tc73_tc74_tc75_tc76_call_count_order_forwarded_args_and_continuation(
    regression_evaluator: PromptRegressionEvaluator, response_evaluator: Mock
) -> None:
    """TC73-TC76: Exactly 2*N calls, baseline before candidate, exact args forwarded, continues on failure."""
    case_1 = {
        "test_id": "  TC001  ",
        "critical": True,
        "baseline_response": '{"answer":"Base 1"}',
        "candidate_response": '{"answer":"Cand 1"}',
        "required_fields": {"answer": str},
        "required_phrases": ["base"],
        "forbidden_phrases": ["error"],
        "expected_values": {"answer": "Base 1"},
        "allow_extra_fields": False,
        "extra_ignored_metadata": {"ignored": True},
    }
    case_2 = make_case(
        "TC002",
        baseline_response='{"answer":"Base 2"}',
        candidate_response='{"answer":"Cand 2"}',
    )

    response_evaluator.evaluate.side_effect = [
        {"passed": False, "metric": "m"},  # Case 1 baseline fails -> candidate must still run
        {"passed": True, "metric": "m"},   # Case 1 candidate
        {"passed": True, "metric": "m"},   # Case 2 baseline
        {"passed": True, "metric": "m"},   # Case 2 candidate
    ]

    report = regression_evaluator.evaluate([case_1, case_2], "  v1  ", "  v2  ")

    assert report["baseline_prompt_version"] == "v1"
    assert report["candidate_prompt_version"] == "v2"
    assert response_evaluator.evaluate.call_count == 4
    assert response_evaluator.evaluate.call_args_list == [
        call(
            response='{"answer":"Base 1"}',
            required_fields={"answer": str},
            required_phrases=["base"],
            forbidden_phrases=["error"],
            expected_values={"answer": "Base 1"},
            allow_extra_fields=False,
        ),
        call(
            response='{"answer":"Cand 1"}',
            required_fields={"answer": str},
            required_phrases=["base"],
            forbidden_phrases=["error"],
            expected_values={"answer": "Base 1"},
            allow_extra_fields=False,
        ),
        call(
            response='{"answer":"Base 2"}',
            required_fields={"answer": str},
            required_phrases=[],
            forbidden_phrases=[],
            expected_values={},
            allow_extra_fields=True,
        ),
        call(
            response='{"answer":"Cand 2"}',
            required_fields={"answer": str},
            required_phrases=[],
            forbidden_phrases=[],
            expected_values={},
            allow_extra_fields=True,
        ),
    ]


@pytest.mark.parametrize(
    "bad_report",
    [
        pytest.param(None, id="TC77_none_report"),
        pytest.param([], id="TC77b_list_report"),
        pytest.param({}, id="TC79_missing_passed_key"),
        pytest.param({"passed": 1}, id="TC80_int_passed"),
        pytest.param({"passed": "True"}, id="TC81_str_passed"),
        pytest.param({"passed": None}, id="TC82_none_passed"),
    ],
)
def test_tc77_to_tc82_malformed_baseline_and_candidate_reports_raise_value_error(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: Mock,
    bad_report: object,
) -> None:
    """TC77-TC82: Malformed baseline report stops before candidate call; malformed candidate raises ValueError."""
    # Malformed baseline report -> candidate must not be called
    response_evaluator.evaluate.side_effect = [bad_report, {"passed": True}]
    with pytest.raises(ValueError):
        regression_evaluator.evaluate([make_case()], "v1", "v2")
    assert response_evaluator.evaluate.call_count == 1

    # Valid baseline report followed by malformed candidate report -> raises ValueError
    response_evaluator.evaluate.reset_mock()
    response_evaluator.evaluate.side_effect = [{"passed": True}, bad_report]
    with pytest.raises(ValueError):
        regression_evaluator.evaluate([make_case()], "v1", "v2")
    assert response_evaluator.evaluate.call_count == 2


def make_case(
    test_id: str = "TC001",
    critical: bool = False,
    baseline_response: str = '{"answer": "ok"}',
    candidate_response: str = '{"answer": "ok"}',
    **extra,
) -> dict:
    """Plain helper function compatible with direct module-level and parameterized calls."""
    case = {
        "test_id": test_id,
        "critical": critical,
        "baseline_response": baseline_response,
        "candidate_response": candidate_response,
        "required_fields": {"answer": str},
        "required_phrases": [],
        "forbidden_phrases": [],
        "expected_values": {},
        "allow_extra_fields": True,
    }
    case.update(extra)
    return case


def make_outcomes(*pairs: tuple[bool, bool]) -> list[dict]:
    return [
        {"passed": status}
        for pair in pairs
        for status in pair
    ]


def assert_strict_booleans(report: dict) -> None:
    assert type(report["passed"]) is bool
    for gate_value in report["gates"].values():
        assert type(gate_value) is bool
    for case_result in report["results"]:
        assert type(case_result["critical"]) is bool
        assert type(case_result["baseline_passed"]) is bool
        assert type(case_result["candidate_passed"]) is bool


@pytest.fixture
def response_evaluator() -> MagicMock:
    return MagicMock(spec=PromptResponseEvaluator)


@pytest.fixture
def evaluator_factory(response_evaluator: MagicMock):
    def _factory(**kwargs) -> PromptRegressionEvaluator:
        return PromptRegressionEvaluator(response_evaluator=response_evaluator, **kwargs)

    return _factory


@pytest.fixture
def regression_evaluator(evaluator_factory) -> PromptRegressionEvaluator:
    return evaluator_factory()


@pytest.fixture
def real_regression_evaluator() -> PromptRegressionEvaluator:
    return PromptRegressionEvaluator(response_evaluator=PromptResponseEvaluator())


# ==============================================================================
# Group F — Dependency Orchestration (TC81–TC84)
# ==============================================================================

INVALID_PASSED_VALUES = [0, 1, "True", "False", None, [], {}]


@pytest.mark.parametrize("invalid_passed", INVALID_PASSED_VALUES)
@pytest.mark.parametrize("position", ["baseline", "candidate"])
def test_tc81_tc82_invalid_passed_values_strict_boolean(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: MagicMock,
    invalid_passed,
    position: str,
) -> None:
    if position == "baseline":
        response_evaluator.evaluate.side_effect = [
            {"passed": invalid_passed},
            {"passed": True},
        ]
    else:
        response_evaluator.evaluate.side_effect = [
            {"passed": True},
            {"passed": invalid_passed},
        ]

    with pytest.raises(ValueError):
        regression_evaluator.evaluate(
            [make_case()], baseline_prompt_version="v1", candidate_prompt_version="v2"
        )

    expected_calls = 1 if position == "baseline" else 2
    assert response_evaluator.evaluate.call_count == expected_calls


def test_tc83_baseline_exception_identity_and_call_count(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: MagicMock,
) -> None:
    original_exception = RuntimeError("Dependency failure")
    response_evaluator.evaluate.side_effect = original_exception

    with pytest.raises(RuntimeError) as exc_info:
        regression_evaluator.evaluate(
            [make_case()], baseline_prompt_version="v1", candidate_prompt_version="v2"
        )

    assert exc_info.value is original_exception
    assert response_evaluator.evaluate.call_count == 1


def test_tc84_candidate_exception_identity_and_call_count(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: MagicMock,
) -> None:
    original_exception = RuntimeError("Candidate dependency failure")
    response_evaluator.evaluate.side_effect = [
        {"passed": True},
        original_exception,
    ]

    with pytest.raises(RuntimeError) as exc_info:
        regression_evaluator.evaluate(
            [make_case()], baseline_prompt_version="v1", candidate_prompt_version="v2"
        )

    assert exc_info.value is original_exception
    assert response_evaluator.evaluate.call_count == 2


# ==============================================================================
# Group G — Immutability & Robustness (TC86–TC88, TC91–TC92)
# ==============================================================================

def test_tc86_dataset_unchanged_after_failed_gates(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: MagicMock,
) -> None:
    dataset = [
        make_case(
            test_id="TC86_CASE",
            required_fields={"status": str},
            required_phrases=["must_exist"],
            expected_values={"status": "ok"},
            metadata={"nested": [1, 2, 3]},
        )
    ]
    dataset_snapshot = copy.deepcopy(dataset)

    response_evaluator.evaluate.side_effect = make_outcomes((True, False))

    report = regression_evaluator.evaluate(
        dataset, baseline_prompt_version="v1", candidate_prompt_version="v2"
    )

    assert report["passed"] is False
    assert dataset == dataset_snapshot


def test_tc87_nested_configuration_mutation_isolation(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: MagicMock,
) -> None:
    case = make_case(test_id="TC87_CASE")
    case["required_fields"] = {
        "answer": str,
        "order": dict,
    }
    case["expected_values"] = {
        "order": {
            "items": [
                {"quantity": 2}
            ]
        }
    }
    dataset = [case]
    seen_candidate_quantity = None

    def side_effect(*args, **kwargs):
        nonlocal seen_candidate_quantity
        if response_evaluator.evaluate.call_count == 1:
            kwargs["expected_values"]["order"]["items"][0]["quantity"] = 999
            return {"passed": True}
        seen_candidate_quantity = kwargs["expected_values"]["order"]["items"][0]["quantity"]
        return {"passed": True}

    response_evaluator.evaluate.side_effect = side_effect

    regression_evaluator.evaluate(
        dataset, baseline_prompt_version="v1", candidate_prompt_version="v2"
    )

    assert seen_candidate_quantity == 2
    assert dataset[0]["expected_values"]["order"]["items"][0]["quantity"] == 2


def test_tc88_reused_mutable_dependency_report(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: MagicMock,
) -> None:
    shared_report = {"passed": True, "details": ["baseline"]}

    def side_effect(*args, **kwargs):
        if response_evaluator.evaluate.call_count == 1:
            shared_report["passed"] = True
            shared_report["details"] = ["baseline"]
            return shared_report
        shared_report["passed"] = False
        shared_report["details"] = ["candidate"]
        return shared_report

    response_evaluator.evaluate.side_effect = side_effect

    report = regression_evaluator.evaluate(
        [make_case()], baseline_prompt_version="v1", candidate_prompt_version="v2"
    )
    result = report["results"][0]

    assert result["baseline_passed"] is True
    assert result["candidate_passed"] is False
    assert result["classification"] == "regression"
    assert result["baseline_report"]["passed"] is True
    assert result["candidate_report"]["passed"] is False
    assert result["baseline_report"]["details"] == ["baseline"]
    assert result["candidate_report"]["details"] == ["candidate"]

def test_tc85_tc89_tc90_defensive_copy_and_immutability_isolation(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: Mock,
) -> None:
    """TC85, TC89, TC90: Dependency mutation, caller mutation, and future evaluation isolation."""
    original_dataset = [
        make_case(
            test_id="TC001",
            required_phrases=["hello"],
            expected_values={"answer": "Hello"},
        )
    ]
    dataset_snapshot = copy.deepcopy(original_dataset)

    stored_raw_report = {
        "passed": True,
        "details": ["original_detail"],
        "nested": {"flag": True},
    }

    def side_effect(*args, **kwargs):
        # Mutate inputs passed into the dependency (verifies TC85)
        kwargs["required_phrases"].append("mutated_by_dependency")
        kwargs["expected_values"]["injected"] = True
        return stored_raw_report

    response_evaluator.evaluate.side_effect = side_effect

    first_report = regression_evaluator.evaluate(original_dataset, "v1", "v2")

    # TC85: Original dataset remains completely unchanged after dependency mutation
    assert original_dataset == dataset_snapshot

    # Mutate the returned report as a caller (verifies TC89 & TC90)
    first_report["results"][0]["baseline_report"]["details"].append("mutated_by_caller")
    first_report["results"][0]["baseline_report"]["nested"]["flag"] = False
    first_report["regression_ids"].append("INJECTED_ID")

    # TC89: Caller mutation on returned report does not mutate the dependency's underlying report
    assert stored_raw_report["details"] == ["original_detail"]
    assert stored_raw_report["nested"]["flag"] is True

    # TC90: Future evaluations are unaffected by caller mutations to earlier reports
    second_report = regression_evaluator.evaluate(original_dataset, "v1", "v2")
    assert second_report["regression_ids"] == []
    assert second_report["results"][0]["baseline_report"]["details"] == ["original_detail"]
    assert second_report["results"][0]["baseline_report"]["nested"]["flag"] is True



def test_tc91_normalized_test_ids_in_report(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: MagicMock,
) -> None:
    case = make_case(test_id="  TC001  ")
    response_evaluator.evaluate.side_effect = make_outcomes((True, False))

    report = regression_evaluator.evaluate(
        [case], baseline_prompt_version="  v1  ", candidate_prompt_version="  v2  "
    )

    assert report["baseline_prompt_version"] == "v1"
    assert report["candidate_prompt_version"] == "v2"
    assert report["results"][0]["test_id"] == "TC001"
    assert report["regression_ids"] == ["TC001"]


def test_tc92_repeated_evaluation_state_isolation(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: MagicMock,
) -> None:
    response_evaluator.evaluate.side_effect = make_outcomes((True, False))
    first_report = regression_evaluator.evaluate(
        [make_case(test_id="FIRST")],
        baseline_prompt_version="v1",
        candidate_prompt_version="v2",
    )
    first_report_snapshot = copy.deepcopy(first_report)

    assert first_report["results"][0]["classification"] == "regression"
    assert first_report["regression_count"] == 1
    assert first_report["regression_ids"] == ["FIRST"]
    assert first_report["stable_pass_count"] == 0
    assert first_report["passed"] is False

    response_evaluator.evaluate.side_effect = make_outcomes((True, True))
    second_report = regression_evaluator.evaluate(
        [make_case(test_id="SECOND")],
        baseline_prompt_version="v1",
        candidate_prompt_version="v2",
    )

    assert second_report["results"][0]["classification"] == "stable_pass"
    assert second_report["regression_count"] == 0
    assert second_report["regression_ids"] == []
    assert second_report["stable_pass_count"] == 1
    assert second_report["passed"] is True
    assert first_report == first_report_snapshot


# ==============================================================================
# Group H — Exact Report Contract (TC93–TC96)
# ==============================================================================

def test_tc93_exact_report_contract_single_stable_pass(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: MagicMock,
) -> None:
    response_evaluator.evaluate.side_effect = make_outcomes((True, True))

    actual_report = regression_evaluator.evaluate(
        [make_case(test_id="TC001", critical=False)],
        baseline_prompt_version="v1",
        candidate_prompt_version="v2",
    )

    expected_report = {
        "metric": "prompt_regression",
        "passed": True,
        "baseline_prompt_version": "v1",
        "candidate_prompt_version": "v2",
        "total_cases": 1,
        "baseline_passed_count": 1,
        "baseline_failed_count": 0,
        "candidate_passed_count": 1,
        "candidate_failed_count": 0,
        "baseline_pass_rate": 1.0,
        "candidate_pass_rate": 1.0,
        "pass_rate_delta": 0.0,
        "pass_rate_drop": 0.0,
        "stable_pass_count": 1,
        "regression_count": 0,
        "recovery_count": 0,
        "stable_fail_count": 0,
        "critical_regression_count": 0,
        "regression_ids": [],
        "recovery_ids": [],
        "critical_regression_ids": [],
        "thresholds": {
            "min_candidate_pass_rate": 0.80,
            "max_pass_rate_drop": 0.05,
            "max_regressions": 0,
        },
        "gates": {
            "candidate_pass_rate_passed": True,
            "pass_rate_regression_passed": True,
            "regression_count_passed": True,
            "critical_regression_passed": True,
        },
        "failure_reasons": [],
        "reason": "Prompt regression evaluation passed.",
        "results": [
            {
                "test_id": "TC001",
                "critical": False,
                "baseline_passed": True,
                "candidate_passed": True,
                "classification": "stable_pass",
                "baseline_report": {"passed": True},
                "candidate_report": {"passed": True},
            }
        ],
    }

    assert actual_report == expected_report
    assert_strict_booleans(actual_report)


def test_tc94_exact_report_contract_all_four_gates_fail(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: MagicMock,
) -> None:
    response_evaluator.evaluate.side_effect = make_outcomes((True, False))

    actual_report = regression_evaluator.evaluate(
        [make_case(test_id="TC001", critical=True)],
        baseline_prompt_version="v1",
        candidate_prompt_version="v2",
    )

    expected_report = {
        "metric": "prompt_regression",
        "passed": False,
        "baseline_prompt_version": "v1",
        "candidate_prompt_version": "v2",
        "total_cases": 1,
        "baseline_passed_count": 1,
        "baseline_failed_count": 0,
        "candidate_passed_count": 0,
        "candidate_failed_count": 1,
        "baseline_pass_rate": 1.0,
        "candidate_pass_rate": 0.0,
        "pass_rate_delta": -1.0,
        "pass_rate_drop": 1.0,
        "stable_pass_count": 0,
        "regression_count": 1,
        "recovery_count": 0,
        "stable_fail_count": 0,
        "critical_regression_count": 1,
        "regression_ids": ["TC001"],
        "recovery_ids": [],
        "critical_regression_ids": ["TC001"],
        "thresholds": {
            "min_candidate_pass_rate": 0.80,
            "max_pass_rate_drop": 0.05,
            "max_regressions": 0,
        },
        "gates": {
            "candidate_pass_rate_passed": False,
            "pass_rate_regression_passed": False,
            "regression_count_passed": False,
            "critical_regression_passed": False,
        },
        "failure_reasons": [
            "Candidate pass rate is below the threshold.",
            "Pass rate drop exceeded the allowed tolerance.",
            "Regression count exceeded the allowed limit.",
            "Critical prompt regressions detected.",
        ],
        "reason": "Prompt regression evaluation failed.",
        "results": [
            {
                "test_id": "TC001",
                "critical": True,
                "baseline_passed": True,
                "candidate_passed": False,
                "classification": "regression",
                "baseline_report": {"passed": True},
                "candidate_report": {"passed": False},
            }
        ],
    }

    assert actual_report == expected_report
    assert_strict_booleans(actual_report)


def test_tc95_exact_report_contract_mixed_classifications(
    regression_evaluator: PromptRegressionEvaluator,
    response_evaluator: MagicMock,
) -> None:
    dataset = [
        make_case(test_id="TC001", critical=False),
        make_case(test_id="TC002", critical=False),
        make_case(test_id="TC003", critical=False),
        make_case(test_id="TC004", critical=False),
    ]
    response_evaluator.evaluate.side_effect = make_outcomes(
        (True, True),
        (True, False),
        (False, True),
        (False, False),
    )

    actual_report = regression_evaluator.evaluate(
        dataset, baseline_prompt_version="v1", candidate_prompt_version="v2"
    )

    expected_report = {
        "metric": "prompt_regression",
        "passed": False,
        "baseline_prompt_version": "v1",
        "candidate_prompt_version": "v2",
        "total_cases": 4,
        "baseline_passed_count": 2,
        "baseline_failed_count": 2,
        "candidate_passed_count": 2,
        "candidate_failed_count": 2,
        "baseline_pass_rate": 0.5,
        "candidate_pass_rate": 0.5,
        "pass_rate_delta": 0.0,
        "pass_rate_drop": 0.0,
        "stable_pass_count": 1,
        "regression_count": 1,
        "recovery_count": 1,
        "stable_fail_count": 1,
        "critical_regression_count": 0,
        "regression_ids": ["TC002"],
        "recovery_ids": ["TC003"],
        "critical_regression_ids": [],
        "thresholds": {
            "min_candidate_pass_rate": 0.80,
            "max_pass_rate_drop": 0.05,
            "max_regressions": 0,
        },
        "gates": {
            "candidate_pass_rate_passed": False,
            "pass_rate_regression_passed": True,
            "regression_count_passed": False,
            "critical_regression_passed": True,
        },
        "failure_reasons": [
            "Candidate pass rate is below the threshold.",
            "Regression count exceeded the allowed limit.",
        ],
        "reason": "Prompt regression evaluation failed.",
        "results": [
            {
                "test_id": "TC001",
                "critical": False,
                "baseline_passed": True,
                "candidate_passed": True,
                "classification": "stable_pass",
                "baseline_report": {"passed": True},
                "candidate_report": {"passed": True},
            },
            {
                "test_id": "TC002",
                "critical": False,
                "baseline_passed": True,
                "candidate_passed": False,
                "classification": "regression",
                "baseline_report": {"passed": True},
                "candidate_report": {"passed": False},
            },
            {
                "test_id": "TC003",
                "critical": False,
                "baseline_passed": False,
                "candidate_passed": True,
                "classification": "recovery",
                "baseline_report": {"passed": False},
                "candidate_report": {"passed": True},
            },
            {
                "test_id": "TC004",
                "critical": False,
                "baseline_passed": False,
                "candidate_passed": False,
                "classification": "stable_fail",
                "baseline_report": {"passed": False},
                "candidate_report": {"passed": False},
            },
        ],
    }

    assert actual_report == expected_report
    assert_strict_booleans(actual_report)


def test_tc96_exact_report_contract_normalized_ids_and_precision(
    evaluator_factory,
    response_evaluator: MagicMock,
) -> None:
    custom_evaluator = evaluator_factory()
    dataset = [
        make_case(test_id="  TC001  ", critical=False),
        make_case(test_id="  TC002  ", critical=False),
        make_case(test_id="  TC003  ", critical=False),
    ]
    response_evaluator.evaluate.side_effect = make_outcomes(
        (True, True),
        (True, True),
        (True, False),
    )

    actual_report = custom_evaluator.evaluate(
        dataset,
        baseline_prompt_version="  v1.0  ",
        candidate_prompt_version="  v2.0  ",
        min_candidate_pass_rate=0.6666,
        max_pass_rate_drop=0.3334,
        max_regressions=1,
    )

    expected_report = {
        "metric": "prompt_regression",
        "passed": True,
        "baseline_prompt_version": "v1.0",
        "candidate_prompt_version": "v2.0",
        "total_cases": 3,
        "baseline_passed_count": 3,
        "baseline_failed_count": 0,
        "candidate_passed_count": 2,
        "candidate_failed_count": 1,
        "baseline_pass_rate": 1.0,
        "candidate_pass_rate": round(2 / 3, 4),
        "pass_rate_delta": round((2 / 3) - 1.0, 4),
        "pass_rate_drop": round(1.0 - (2 / 3), 4),
        "stable_pass_count": 2,
        "regression_count": 1,
        "recovery_count": 0,
        "stable_fail_count": 0,
        "critical_regression_count": 0,
        "regression_ids": ["TC003"],
        "recovery_ids": [],
        "critical_regression_ids": [],
        "thresholds": {
            "min_candidate_pass_rate": 0.6666,
            "max_pass_rate_drop": 0.3334,
            "max_regressions": 1,
        },
        "gates": {
            "candidate_pass_rate_passed": True,
            "pass_rate_regression_passed": True,
            "regression_count_passed": True,
            "critical_regression_passed": True,
        },
        "failure_reasons": [],
        "reason": "Prompt regression evaluation passed.",
        "results": [
            {
                "test_id": "TC001",
                "critical": False,
                "baseline_passed": True,
                "candidate_passed": True,
                "classification": "stable_pass",
                "baseline_report": {"passed": True},
                "candidate_report": {"passed": True},
            },
            {
                "test_id": "TC002",
                "critical": False,
                "baseline_passed": True,
                "candidate_passed": True,
                "classification": "stable_pass",
                "baseline_report": {"passed": True},
                "candidate_report": {"passed": True},
            },
            {
                "test_id": "TC003",
                "critical": False,
                "baseline_passed": True,
                "candidate_passed": False,
                "classification": "regression",
                "baseline_report": {"passed": True},
                "candidate_report": {"passed": False},
            },
        ],
    }

    assert actual_report == expected_report
    assert_strict_booleans(actual_report)


# ==============================================================================
# Group I — Real Evaluator Integration (TC98, TC100)
# ==============================================================================

def test_tc98_real_evaluator_candidate_phrase_and_business_violation(
    real_regression_evaluator: PromptRegressionEvaluator,
) -> None:
    case = {
        "test_id": "POLICY_001",
        "critical": False,
        "baseline_response": json.dumps(
            {
                "answer": "Returns are allowed within 30 days.",
                "eligible": True,
            }
        ),
        "candidate_response": json.dumps(
            {
                "answer": "Returns are allowed within 90 days.",
                "eligible": False,
            }
        ),
        "required_fields": {"answer": str, "eligible": bool},
        "required_phrases": ["30 days"],
        "forbidden_phrases": ["90 days"],
        "expected_values": {"eligible": True},
        "allow_extra_fields": True,
    }

    report = real_regression_evaluator.evaluate(
        [case], baseline_prompt_version="v1", candidate_prompt_version="v2"
    )
    case_res = report["results"][0]

    assert report["passed"] is False
    assert report["baseline_passed_count"] == 1
    assert report["candidate_passed_count"] == 0
    assert report["regression_count"] == 1
    assert report["regression_ids"] == ["POLICY_001"]

    assert case_res["classification"] == "regression"
    assert case_res["baseline_passed"] is True
    assert case_res["candidate_passed"] is False
    assert case_res["baseline_report"]["passed"] is True
    assert case_res["candidate_report"]["passed"] is False
    assert case_res["candidate_report"]["gates"]["required_phrases_passed"] is False
    assert case_res["candidate_report"]["gates"]["forbidden_phrases_passed"] is False
    assert case_res["candidate_report"]["gates"]["expected_values_passed"] is False
    assert_strict_booleans(report)

def test_tc97_tc99_real_evaluator_success_and_json_recovery(
    real_regression_evaluator: PromptRegressionEvaluator,
) -> None:
    """TC97 & TC99: Real evaluator stable pass and recovery from invalid JSON baseline."""
    dataset = [
        # TC97: Valid baseline and candidate -> stable_pass
        {
            "test_id": "TC001",
            "critical": False,
            "baseline_response": json.dumps({"answer": "Order confirmed", "status": "ok"}),
            "candidate_response": json.dumps({"answer": "Order confirmed", "status": "ok"}),
            "required_fields": {"answer": str, "status": str},
            "required_phrases": ["Order confirmed"],
            "forbidden_phrases": ["error"],
            "expected_values": {"status": "ok"},
            "allow_extra_fields": True,
        },
        # TC99: Invalid JSON baseline -> valid JSON candidate -> recovery
        {
            "test_id": "TC002",
            "critical": False,
            "baseline_response": "not valid json {",
            "candidate_response": json.dumps({"answer": "Order confirmed", "status": "ok"}),
            "required_fields": {"answer": str, "status": str},
            "required_phrases": ["Order confirmed"],
            "forbidden_phrases": ["error"],
            "expected_values": {"status": "ok"},
            "allow_extra_fields": True,
        },
    ]

    report = real_regression_evaluator.evaluate(dataset, "v1", "v2")

    assert report["passed"] is True
    assert report["total_cases"] == 2
    assert report["baseline_passed_count"] == 1
    assert report["candidate_passed_count"] == 2
    assert report["baseline_pass_rate"] == 0.5
    assert report["candidate_pass_rate"] == 1.0
    assert report["pass_rate_delta"] == 0.5
    assert report["pass_rate_drop"] == 0.0
    assert report["stable_pass_count"] == 1
    assert report["recovery_count"] == 1
    assert report["regression_count"] == 0
    assert report["stable_fail_count"] == 0
    assert report["recovery_ids"] == ["TC002"]

    by_id = {c["test_id"]: c for c in report["results"]}
    assert by_id["TC001"]["classification"] == "stable_pass"
    assert by_id["TC001"]["baseline_passed"] is True
    assert by_id["TC001"]["candidate_passed"] is True

    assert by_id["TC002"]["classification"] == "recovery"
    assert by_id["TC002"]["baseline_passed"] is False
    assert by_id["TC002"]["baseline_report"]["gates"]["json_format_passed"] is False
    assert by_id["TC002"]["candidate_passed"] is True



def test_tc100_real_evaluator_mixed_four_classifications(
    real_regression_evaluator: PromptRegressionEvaluator,
) -> None:
    dataset = [
        {
            "test_id": "RETURN_001",
            "critical": False,
            "baseline_response": json.dumps(
                {"answer": "approved for 30 days", "status": "approved", "days": 30}
            ),
            "candidate_response": json.dumps(
                {"answer": "approved for 30 days", "status": "approved", "days": 30}
            ),
            "required_fields": {"answer": str, "status": str, "days": int},
            "expected_values": {"status": "approved", "days": 30},
            "required_phrases": [],
            "forbidden_phrases": [],
            "allow_extra_fields": True,
        },
        {
            "test_id": "RETURN_002",
            "critical": True,
            "baseline_response": json.dumps(
                {"answer": "approved for 30 days", "status": "approved", "days": 30}
            ),
            "candidate_response": json.dumps(
                {"answer": "denied for 90 days", "status": "denied", "days": 90}
            ),
            "required_fields": {"answer": str, "status": str, "days": int},
            "expected_values": {"status": "approved", "days": 30},
            "required_phrases": [],
            "forbidden_phrases": [],
            "allow_extra_fields": True,
        },
        {
            "test_id": "ORDER_001",
            "critical": False,
            "baseline_response": json.dumps(
                {"answer": "pending", "status": "pending"}
            ),
            "candidate_response": json.dumps(
                {"answer": "shipped", "status": "shipped"}
            ),
            "required_fields": {"answer": str, "status": str},
            "expected_values": {"status": "shipped"},
            "required_phrases": [],
            "forbidden_phrases": [],
            "allow_extra_fields": True,
        },
        {
            "test_id": "REFUND_001",
            "critical": False,
            "baseline_response": "not valid json",
            "candidate_response": json.dumps(
                {"answer": "refund denied", "amount": -50}
            ),
            "required_fields": {"answer": str, "amount": int},
            "expected_values": {"amount": 100},
            "required_phrases": [],
            "forbidden_phrases": [],
            "allow_extra_fields": True,
        },
    ]

    report = real_regression_evaluator.evaluate(
        dataset, baseline_prompt_version="v1", candidate_prompt_version="v2"
    )

    assert report["passed"] is False
    assert report["total_cases"] == 4
    assert report["baseline_pass_rate"] == 0.5
    assert report["candidate_pass_rate"] == 0.5
    assert report["pass_rate_delta"] == 0.0
    assert report["pass_rate_drop"] == 0.0

    assert report["stable_pass_count"] == 1
    assert report["regression_count"] == 1
    assert report["recovery_count"] == 1
    assert report["stable_fail_count"] == 1
    assert report["critical_regression_count"] == 1
    assert report["regression_ids"] == ["RETURN_002"]
    assert report["recovery_ids"] == ["ORDER_001"]
    assert report["critical_regression_ids"] == ["RETURN_002"]

    assert report["gates"] == {
        "candidate_pass_rate_passed": False,
        "pass_rate_regression_passed": True,
        "regression_count_passed": False,
        "critical_regression_passed": False,
    }
    assert report["failure_reasons"] == [
        "Candidate pass rate is below the threshold.",
        "Regression count exceeded the allowed limit.",
        "Critical prompt regressions detected.",
    ]

    by_id = {c["test_id"]: c for c in report["results"]}
    assert by_id["RETURN_001"]["classification"] == "stable_pass"
    assert by_id["RETURN_002"]["classification"] == "regression"
    assert by_id["RETURN_002"]["candidate_report"]["gates"]["expected_values_passed"] is False
    assert by_id["ORDER_001"]["classification"] == "recovery"
    assert by_id["REFUND_001"]["classification"] == "stable_fail"
    assert by_id["REFUND_001"]["baseline_report"]["gates"]["json_format_passed"] is False
    assert_strict_booleans(report)
