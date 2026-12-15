"""Prompt Regression Evaluator comparing baseline and candidate prompt versions."""

from __future__ import annotations

import copy
import math
from fractions import Fraction
from typing import Any

_MANDATORY_DATASET_FIELDS = (
    "test_id",
    "critical",
    "baseline_response",
    "candidate_response",
    "required_fields",
    "required_phrases",
    "forbidden_phrases",
    "expected_values",
    "allow_extra_fields",
)


def _is_finite_number(value: Any) -> bool:
    """Return True if value is a finite int or float (excluding bool)."""
    if type(value) is bool:
        return False
    if type(value) is int:
        return True
    if type(value) is float:
        return math.isfinite(value)
    return False


def _validate_dependency_report(report: Any, label: str) -> None:
    """Validate that a dependency evaluation report is a dict with a strict bool 'passed' key."""
    if type(report) is not dict:
        raise ValueError(f"{label} report must be a dictionary.")
    if "passed" not in report or type(report["passed"]) is not bool:
        raise ValueError(f"{label} report must contain a strict boolean 'passed' field.")


class PromptRegressionEvaluator:
    """Evaluates prompt regression between baseline and candidate prompt versions."""

    def __init__(self, response_evaluator: Any) -> None:
        if response_evaluator is None:
            raise ValueError("'response_evaluator' must not be None.")
        evaluate_fn = getattr(response_evaluator, "evaluate", None)
        if evaluate_fn is None or not callable(evaluate_fn):
            raise ValueError("'response_evaluator' must expose a callable 'evaluate' method.")
        self.response_evaluator = response_evaluator

    def evaluate(
        self,
        dataset: list[dict[str, Any]],
        baseline_prompt_version: str = "baseline",
        candidate_prompt_version: str = "candidate",
        min_candidate_pass_rate: float = 0.80,
        max_pass_rate_drop: float = 0.05,
        max_regressions: int = 0,
    ) -> dict[str, Any]:
        """Evaluate dataset entries across baseline and candidate prompt versions."""
        norm_baseline_version, norm_candidate_version = self._validate_inputs(
            dataset=dataset,
            baseline_prompt_version=baseline_prompt_version,
            candidate_prompt_version=candidate_prompt_version,
            min_candidate_pass_rate=min_candidate_pass_rate,
            max_pass_rate_drop=max_pass_rate_drop,
            max_regressions=max_regressions,
        )

        working_dataset = copy.deepcopy(dataset)

        total_cases = len(working_dataset)
        baseline_passed_count = 0
        baseline_failed_count = 0
        candidate_passed_count = 0
        candidate_failed_count = 0

        stable_pass_count = 0
        regression_count = 0
        recovery_count = 0
        stable_fail_count = 0
        critical_regression_count = 0

        regression_ids: list[str] = []
        recovery_ids: list[str] = []
        critical_regression_ids: list[str] = []
        results: list[dict[str, Any]] = []

        for entry in working_dataset:
            test_id = entry["test_id"].strip()
            critical: bool = entry["critical"]

            baseline_raw_report = self.response_evaluator.evaluate(
                response=entry["baseline_response"],
                required_fields=copy.deepcopy(entry["required_fields"]),
                required_phrases=copy.deepcopy(entry["required_phrases"]),
                forbidden_phrases=copy.deepcopy(entry["forbidden_phrases"]),
                expected_values=copy.deepcopy(entry["expected_values"]),
                allow_extra_fields=entry["allow_extra_fields"],
            )
            _validate_dependency_report(baseline_raw_report, f"Baseline ({test_id})")
            baseline_report = copy.deepcopy(baseline_raw_report)

            candidate_raw_report = self.response_evaluator.evaluate(
                response=entry["candidate_response"],
                required_fields=copy.deepcopy(entry["required_fields"]),
                required_phrases=copy.deepcopy(entry["required_phrases"]),
                forbidden_phrases=copy.deepcopy(entry["forbidden_phrases"]),
                expected_values=copy.deepcopy(entry["expected_values"]),
                allow_extra_fields=entry["allow_extra_fields"],
            )
            _validate_dependency_report(candidate_raw_report, f"Candidate ({test_id})")
            candidate_report = copy.deepcopy(candidate_raw_report)

            baseline_passed: bool = baseline_report["passed"]
            candidate_passed: bool = candidate_report["passed"]

            if baseline_passed:
                baseline_passed_count += 1
            else:
                baseline_failed_count += 1

            if candidate_passed:
                candidate_passed_count += 1
            else:
                candidate_failed_count += 1

            if baseline_passed and candidate_passed:
                classification = "stable_pass"
                stable_pass_count += 1
            elif baseline_passed and not candidate_passed:
                classification = "regression"
                regression_count += 1
                regression_ids.append(test_id)
                if critical:
                    critical_regression_count += 1
                    critical_regression_ids.append(test_id)
            elif not baseline_passed and candidate_passed:
                classification = "recovery"
                recovery_count += 1
                recovery_ids.append(test_id)
            else:
                classification = "stable_fail"
                stable_fail_count += 1

            results.append(
                {
                    "test_id": test_id,
                    "critical": critical,
                    "baseline_passed": baseline_passed,
                    "candidate_passed": candidate_passed,
                    "classification": classification,
                    "baseline_report": baseline_report,
                    "candidate_report": candidate_report,
                }
            )

        baseline_rate_frac = Fraction(baseline_passed_count, total_cases)
        candidate_rate_frac = Fraction(candidate_passed_count, total_cases)
        delta_frac = candidate_rate_frac - baseline_rate_frac
        drop_frac = max(Fraction(0, 1), baseline_rate_frac - candidate_rate_frac)

        min_candidate_frac = Fraction(str(min_candidate_pass_rate))
        max_drop_frac = Fraction(str(max_pass_rate_drop))

        candidate_pass_rate_passed = candidate_rate_frac >= min_candidate_frac
        pass_rate_regression_passed = drop_frac <= max_drop_frac
        regression_count_passed = regression_count <= max_regressions
        critical_regression_passed = critical_regression_count == 0

        gates = {
            "candidate_pass_rate_passed": candidate_pass_rate_passed,
            "pass_rate_regression_passed": pass_rate_regression_passed,
            "regression_count_passed": regression_count_passed,
            "critical_regression_passed": critical_regression_passed,
        }

        failure_reasons: list[str] = []
        if not candidate_pass_rate_passed:
            failure_reasons.append("Candidate pass rate is below the threshold.")
        if not pass_rate_regression_passed:
            failure_reasons.append("Pass rate drop exceeded the allowed tolerance.")
        if not regression_count_passed:
            failure_reasons.append("Regression count exceeded the allowed limit.")
        if not critical_regression_passed:
            failure_reasons.append("Critical prompt regressions detected.")

        overall_passed = (
            candidate_pass_rate_passed
            and pass_rate_regression_passed
            and regression_count_passed
            and critical_regression_passed
        )

        reason = (
            "Prompt regression evaluation passed."
            if overall_passed
            else "Prompt regression evaluation failed."
        )

        return {
            "metric": "prompt_regression",
            "passed": overall_passed,
            "baseline_prompt_version": norm_baseline_version,
            "candidate_prompt_version": norm_candidate_version,
            "total_cases": total_cases,
            "baseline_passed_count": baseline_passed_count,
            "baseline_failed_count": baseline_failed_count,
            "candidate_passed_count": candidate_passed_count,
            "candidate_failed_count": candidate_failed_count,
            "baseline_pass_rate": round(float(baseline_rate_frac), 4),
            "candidate_pass_rate": round(float(candidate_rate_frac), 4),
            "pass_rate_delta": round(float(delta_frac), 4),
            "pass_rate_drop": round(float(drop_frac), 4),
            "stable_pass_count": stable_pass_count,
            "regression_count": regression_count,
            "recovery_count": recovery_count,
            "stable_fail_count": stable_fail_count,
            "critical_regression_count": critical_regression_count,
            "regression_ids": regression_ids,
            "recovery_ids": recovery_ids,
            "critical_regression_ids": critical_regression_ids,
            "thresholds": {
                "min_candidate_pass_rate": round(float(min_candidate_frac), 4),
                "max_pass_rate_drop": round(float(max_drop_frac), 4),
                "max_regressions": max_regressions,
            },
            "gates": gates,
            "failure_reasons": failure_reasons,
            "reason": reason,
            "results": results,
        }

    def _validate_inputs(
        self,
        dataset: Any,
        baseline_prompt_version: Any,
        candidate_prompt_version: Any,
        min_candidate_pass_rate: Any,
        max_pass_rate_drop: Any,
        max_regressions: Any,
    ) -> tuple[str, str]:
        """Validate all top-level inputs and dataset entries, raising ValueError on defects."""
        if type(baseline_prompt_version) is not str or not baseline_prompt_version.strip():
            raise ValueError("'baseline_prompt_version' must be a non-empty string.")
        if type(candidate_prompt_version) is not str or not candidate_prompt_version.strip():
            raise ValueError("'candidate_prompt_version' must be a non-empty string.")

        if not _is_finite_number(min_candidate_pass_rate):
            raise ValueError("'min_candidate_pass_rate' must be a finite int or float.")
        min_cand_frac = Fraction(str(min_candidate_pass_rate))
        if min_cand_frac < Fraction(0, 1) or min_cand_frac > Fraction(1, 1):
            raise ValueError("'min_candidate_pass_rate' must be within [0, 1].")

        if not _is_finite_number(max_pass_rate_drop):
            raise ValueError("'max_pass_rate_drop' must be a finite int or float.")
        max_drop_frac = Fraction(str(max_pass_rate_drop))
        if max_drop_frac < Fraction(0, 1) or max_drop_frac > Fraction(1, 1):
            raise ValueError("'max_pass_rate_drop' must be within [0, 1].")

        if type(max_regressions) is not int or max_regressions < 0:
            raise ValueError("'max_regressions' must be a non-negative integer.")

        if type(dataset) is not list or not dataset:
            raise ValueError("'dataset' must be a non-empty list.")

        seen_test_ids: set[str] = set()
        for idx, entry in enumerate(dataset):
            if type(entry) is not dict:
                raise ValueError(f"Dataset entry at index {idx} must be a dictionary.")

            for field in _MANDATORY_DATASET_FIELDS:
                if field not in entry:
                    raise ValueError(
                        f"Dataset entry at index {idx} is missing mandatory field '{field}'."
                    )

            raw_test_id = entry["test_id"]
            if type(raw_test_id) is not str or not raw_test_id.strip():
                raise ValueError(
                    f"Dataset entry at index {idx} must have a non-empty string 'test_id'."
                )
            norm_test_id = raw_test_id.strip()
            if norm_test_id in seen_test_ids:
                raise ValueError(f"Duplicate 'test_id' detected after trimming: {norm_test_id!r}.")
            seen_test_ids.add(norm_test_id)

            if type(entry["critical"]) is not bool:
                raise ValueError(
                    f"Dataset entry '{norm_test_id}' must have a strict bool 'critical' field."
                )
            if type(entry["allow_extra_fields"]) is not bool:
                raise ValueError(
                    f"Dataset entry '{norm_test_id}' must have a strict bool 'allow_extra_fields' field."
                )

            if type(entry["baseline_response"]) is not str:
                raise ValueError(
                    f"Dataset entry '{norm_test_id}' must have a string 'baseline_response'."
                )
            if type(entry["candidate_response"]) is not str:
                raise ValueError(
                    f"Dataset entry '{norm_test_id}' must have a string 'candidate_response'."
                )

            if type(entry["required_fields"]) is not dict:
                raise ValueError(
                    f"Dataset entry '{norm_test_id}' must have a dict 'required_fields'."
                )
            if type(entry["expected_values"]) is not dict:
                raise ValueError(
                    f"Dataset entry '{norm_test_id}' must have a dict 'expected_values'."
                )
            if type(entry["required_phrases"]) is not list:
                raise ValueError(
                    f"Dataset entry '{norm_test_id}' must have a list 'required_phrases'."
                )
            if type(entry["forbidden_phrases"]) is not list:
                raise ValueError(
                    f"Dataset entry '{norm_test_id}' must have a list 'forbidden_phrases'."
                )

        return baseline_prompt_version.strip(), candidate_prompt_version.strip()