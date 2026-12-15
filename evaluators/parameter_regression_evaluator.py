from __future__ import annotations
import copy

from decimal import Decimal
import math

from utils.generation_config_validator import (
    validate_generation_config,
)

TRACKED_PARAMETERS = (
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "seed",
)


def _validate_unit_threshold(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{name}' must be a numeric value (int or float), not a boolean.")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"'{name}' must be a finite numeric value.")
    if not (0 <= value <= 1):
        raise ValueError(f"'{name}' must be between 0.0 and 1.0 inclusive.")
    return float(value)


def _validate_signed_unit_metric(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{name}' must be a numeric value (int or float), not a boolean.")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"'{name}' must be a finite numeric value.")
    if not (-1 <= value <= 1):
        raise ValueError(f"'{name}' must be between -1.0 and 1.0 inclusive.")
    return float(value)


def _validate_responses(responses: list[str], name: str) -> list[str]:
    if not isinstance(responses, list) or len(responses) < 2:
        raise ValueError(f"'{name}' must be a list containing at least 2 non-empty strings.")
    for idx, item in enumerate(responses):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"'{name}' element at index {idx} must be a non-empty string.")
    return list(responses)


def _validate_and_extract_consistency_report(
    consistency_report: dict,
    label: str,
) -> tuple[bool, dict[str, float]]:
    if not isinstance(consistency_report, dict):
        raise ValueError(f"{label} consistency report must be a dictionary.")

    passed = consistency_report.get("passed")
    if not isinstance(passed, bool):
        raise ValueError(f"{label} consistency report 'passed' field must be a boolean.")

    if "raw_metrics" not in consistency_report:
        raise ValueError("Consistency report must contain raw_metrics.")
    raw = consistency_report["raw_metrics"]
    if not isinstance(raw, dict):
        raise ValueError("Consistency report raw_metrics must be a dictionary.")

    required_raw_keys = {"average_similarity", "minimum_similarity", "pairwise_pass_rate"}
    if not required_raw_keys.issubset(raw.keys()):
        missing = sorted(required_raw_keys - set(raw.keys()))
        raise ValueError(f"Missing required raw_metrics field(s): {', '.join(missing)}.")

    avg_sim = _validate_signed_unit_metric(raw["average_similarity"], "average_similarity")
    min_sim = _validate_signed_unit_metric(raw["minimum_similarity"], "minimum_similarity")
    pass_rate = _validate_unit_threshold(raw["pairwise_pass_rate"], "pairwise_pass_rate")

    return passed, {
        "average_similarity": avg_sim,
        "minimum_similarity": min_sim,
        "pairwise_pass_rate": pass_rate,
    }


def _compute_metric_report(
    baseline_val: float,
    candidate_val: float,
    max_allowed_drop: float,
) -> tuple[dict, bool]:
    base_dec = Decimal(str(baseline_val))
    cand_dec = Decimal(str(candidate_val))
    max_drop_dec = Decimal(str(max_allowed_drop))

    delta_dec = cand_dec - base_dec
    drop_dec = max(Decimal("0"), -delta_dec)
    passed = drop_dec <= max_drop_dec

    metric_report = {
        "baseline": round(baseline_val, 4),
        "candidate": round(candidate_val, 4),
        "delta": round(float(delta_dec), 4),
        "drop": round(float(drop_dec), 4),
        "max_allowed_drop": max_allowed_drop,
        "passed": passed,
    }
    return metric_report, passed


class ParameterRegressionEvaluator:

    def __init__(self, consistency_evaluator):
        evaluate_fn = getattr(consistency_evaluator, "evaluate", None)
        if consistency_evaluator is None or not callable(evaluate_fn):
            raise ValueError(
                "consistency_evaluator must provide a callable evaluate() method."
            )
        self.consistency_evaluator = consistency_evaluator

    def evaluate(
        self,
        baseline_config: dict,
        candidate_config: dict,
        baseline_responses: list[str],
        candidate_responses: list[str],
        max_average_drop: float = 0.05,
        max_minimum_drop: float = 0.10,
        max_pass_rate_drop: float = 0.10,
        pair_threshold: float = 0.80,
        average_threshold: float = 0.80,
        minimum_threshold: float = 0.60,
        pass_rate_threshold: float = 0.80,
    ) -> dict:
        # Validate response collections and numeric tolerances before invoking dependencies
        safe_baseline_responses = _validate_responses(baseline_responses, "baseline_responses")
        safe_candidate_responses = _validate_responses(candidate_responses, "candidate_responses")

        if len(safe_baseline_responses) != len(safe_candidate_responses):
            raise ValueError(
                "baseline_responses and candidate_responses must have equal lengths."
            )

        max_avg_drop_val = _validate_unit_threshold(max_average_drop, "max_average_drop")
        max_min_drop_val = _validate_unit_threshold(max_minimum_drop, "max_minimum_drop")
        max_rate_drop_val = _validate_unit_threshold(max_pass_rate_drop, "max_pass_rate_drop")

        pair_thresh_val = _validate_unit_threshold(pair_threshold, "pair_threshold")
        avg_thresh_val = _validate_unit_threshold(average_threshold, "average_threshold")
        min_thresh_val = _validate_unit_threshold(minimum_threshold, "minimum_threshold")
        rate_thresh_val = _validate_unit_threshold(pass_rate_threshold, "pass_rate_threshold")

        # Validate both generation configurations
        baseline_config_report = validate_generation_config(baseline_config)
        candidate_config_report = validate_generation_config(candidate_config)

        # Identify changed parameters in canonical order
        changed_parameters = {}
        for param in TRACKED_PARAMETERS:
            base_param_val = baseline_config[param]
            cand_param_val = candidate_config[param]
            if base_param_val != cand_param_val:
                changed_parameters[param] = {
                    "baseline": base_param_val,
                    "candidate": cand_param_val,
                }

        changed_parameter_count = len(changed_parameters)
        if changed_parameter_count == 0:
            experiment_type = "no_change"
        elif changed_parameter_count == 1:
            experiment_type = "single_parameter"
        else:
            experiment_type = "multi_parameter"

        baseline_config_passed = baseline_config_report["passed"]
        candidate_config_passed = candidate_config_report["passed"]

        # Short-circuit if either configuration fails range validation
        if not (baseline_config_passed and candidate_config_passed):
            failure_reasons = []
            if not baseline_config_passed:
                failure_reasons.append("Baseline generation configuration validation failed.")
            if not candidate_config_passed:
                failure_reasons.append("Candidate generation configuration validation failed.")

            return {
                "metric": "parameter_regression",
                "passed": False,
                "experiment_type": experiment_type,
                "changed_parameter_count": changed_parameter_count,
                "changed_parameters": changed_parameters,
                "regression_metrics": {},
                "gates": {
                    "baseline_config_passed": baseline_config_passed,
                    "candidate_config_passed": candidate_config_passed,
                    "baseline_consistency_passed": None,
                    "candidate_consistency_passed": None,
                    "average_regression_passed": None,
                    "minimum_regression_passed": None,
                    "pass_rate_regression_passed": None,
                },
                "failure_reasons": failure_reasons,
                "reason": "Parameter regression validation failed.",
                "breakdown": {
                    "baseline_config": baseline_config_report,
                    "candidate_config": candidate_config_report,
                    "baseline_consistency": None,
                    "candidate_consistency": None,
                },
            }

        # Evaluate baseline then candidate response consistency with raw metrics
        baseline_consistency_report = self.consistency_evaluator.evaluate(
            list(safe_baseline_responses),
            pair_threshold=pair_thresh_val,
            average_threshold=avg_thresh_val,
            minimum_threshold=min_thresh_val,
            pass_rate_threshold=rate_thresh_val,
            include_raw_metrics=True,
        )
        candidate_consistency_report = self.consistency_evaluator.evaluate(
            list(safe_candidate_responses),
            pair_threshold=pair_thresh_val,
            average_threshold=avg_thresh_val,
            minimum_threshold=min_thresh_val,
            pass_rate_threshold=rate_thresh_val,
            include_raw_metrics=True,
        )

        # Strictly validate dependency reports and extract raw metrics (no fallback)
        baseline_consistency_passed, base_raw = _validate_and_extract_consistency_report(
            baseline_consistency_report, "Baseline"
        )
        candidate_consistency_passed, cand_raw = _validate_and_extract_consistency_report(
            candidate_consistency_report, "Candidate"
        )

        # Compute individual regression metric reports using exact Decimal math
        avg_report, average_regression_passed = _compute_metric_report(
            base_raw["average_similarity"],
            cand_raw["average_similarity"],
            max_avg_drop_val,
        )
        min_report, minimum_regression_passed = _compute_metric_report(
            base_raw["minimum_similarity"],
            cand_raw["minimum_similarity"],
            max_min_drop_val,
        )
        rate_report, pass_rate_regression_passed = _compute_metric_report(
            base_raw["pairwise_pass_rate"],
            cand_raw["pairwise_pass_rate"],
            max_rate_drop_val,
        )
        passed = (
            baseline_config_passed
            and candidate_config_passed
            and baseline_consistency_passed
            and candidate_consistency_passed
            and average_regression_passed
            and minimum_regression_passed
            and pass_rate_regression_passed
        )
        failure_reasons = []
        if not baseline_consistency_passed:
            failure_reasons.append("Baseline response consistency validation failed.")
        if not candidate_consistency_passed:
            failure_reasons.append("Candidate response consistency validation failed.")
        if not average_regression_passed:
            failure_reasons.append("Average similarity regression exceeded tolerance.")
        if not minimum_regression_passed:
            failure_reasons.append("Minimum similarity regression exceeded tolerance.")
        if not pass_rate_regression_passed:
            failure_reasons.append("Pairwise pass rate regression exceeded tolerance.")
        reason = (
            "Parameter regression validation passed."
            if passed
            else "Parameter regression validation failed."
        )
        return {
            "metric": "parameter_regression",
            "passed": passed,
            "experiment_type": experiment_type,
            "changed_parameter_count": changed_parameter_count,
            "changed_parameters": changed_parameters,
            "regression_metrics": {
                "average_similarity": avg_report,
                "minimum_similarity": min_report,
                "pairwise_pass_rate": rate_report,
            },
            "gates": {
                "baseline_config_passed": baseline_config_passed,
                "candidate_config_passed": candidate_config_passed,
                "baseline_consistency_passed": baseline_consistency_passed,
                "candidate_consistency_passed": candidate_consistency_passed,
                "average_regression_passed": average_regression_passed,
                "minimum_regression_passed": minimum_regression_passed,
                "pass_rate_regression_passed": pass_rate_regression_passed,
            },
            "failure_reasons": failure_reasons,
            "reason": reason,
            "breakdown": {
                "baseline_config": baseline_config_report,
                "candidate_config": candidate_config_report,
                "baseline_consistency": copy.deepcopy(baseline_consistency_report),
                "candidate_consistency": copy.deepcopy(candidate_consistency_report),
            },
        }