from __future__ import annotations

import math

from evaluators.deterministic_evaluator import (
    evaluate_deterministic_response,
)


def _validate_unit_float(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a numeric value (int or float), not a boolean.")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be a finite numeric value.")
    if not (0 <= value <= 1):
        raise ValueError(f"{name} must be between 0.0 and 1.0 inclusive.")
    return float(value)


class HybridEvaluator:

    def __init__(
        self,
        semantic_evaluator,
        semantic_weight: float = 0.60,
        keyword_weight: float = 0.40,
    ):
        # TODO 1: Validate injected dependency
        evaluate_fn = getattr(semantic_evaluator, "evaluate", None)
        if semantic_evaluator is None or not callable(evaluate_fn):
            raise ValueError(
                "semantic_evaluator must provide a callable evaluate() method."
            )

        # TODO 2: Validate individual weights safely (reject bool, str, NaN, inf, huge ints)
        sem_w = _validate_unit_float(semantic_weight, "semantic_weight")
        kw_w = _validate_unit_float(keyword_weight, "keyword_weight")

        # TODO 3: Validate sum of weights within 1e-9 absolute tolerance
        total_weight = sem_w + kw_w
        if not math.isclose(total_weight, 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(
                f"Sum of semantic_weight and keyword_weight must equal 1.0, got {total_weight}."
            )

        # TODO 4: Store normalized configuration
        self.semantic_evaluator = semantic_evaluator
        self.semantic_weight = sem_w / total_weight
        self.keyword_weight = kw_w / total_weight

    def evaluate(
        self,
        expected_response: str,
        actual_response: str,
        required_keywords: list[str],
        forbidden_keywords: list[str],
        semantic_threshold: float = 0.70,
        keyword_threshold: float = 0.80,
        overall_threshold: float = 0.80,
    ) -> dict:
        # Validate both response strings and all three thresholds BEFORE invoking either evaluator
        if not isinstance(expected_response, str) or not expected_response.strip():
            raise ValueError("expected_response must be a non-empty string.")
        if not isinstance(actual_response, str) or not actual_response.strip():
            raise ValueError("actual_response must be a non-empty string.")

        sem_thresh = _validate_unit_float(semantic_threshold, "semantic_threshold")
        kw_thresh = _validate_unit_float(keyword_threshold, "keyword_threshold")
        ov_thresh = _validate_unit_float(overall_threshold, "overall_threshold")

        # Invoke deterministic evaluator first so invalid keyword configurations fail before embedding calls
        deterministic_report = evaluate_deterministic_response(
            response=actual_response,
            required_keywords=required_keywords,
            forbidden_keywords=forbidden_keywords,
            threshold=kw_thresh,
        )

        # Always invoke semantic evaluator for full diagnostics
        semantic_report = self.semantic_evaluator.evaluate(
            expected_response=expected_response,
            actual_response=actual_response,
            threshold=sem_thresh,
        )

        # Extract unrounded raw component scores (clip negative semantic similarity only for weighted aggregation)
        raw_semantic_score = semantic_report["raw_score"]
        clipped_semantic_score = max(0.0, raw_semantic_score)
        raw_keyword_score = deterministic_report["raw_score"]

        # Calculate weighted hybrid score and clamp to [0.0, 1.0] against tiny floating-point overshoots
        raw_hybrid = (
            (self.semantic_weight * clipped_semantic_score)
            + (self.keyword_weight * raw_keyword_score)
        )
        raw_overall_score = max(0.0, min(1.0, raw_hybrid))
        overall_score = round(raw_overall_score, 4)

        # Evaluate all four mandatory acceptance gates independently
        overall_passed = raw_overall_score >= ov_thresh
        semantic_passed = raw_semantic_score >= sem_thresh
        keyword_passed = raw_keyword_score >= kw_thresh
        forbidden_passed = len(deterministic_report["detected_forbidden_keywords"]) == 0

        passed = (
            overall_passed
            and semantic_passed
            and keyword_passed
            and forbidden_passed
        )

        # Collect every applicable failure reason independently in exact specification order
        failure_reasons = []
        if not overall_passed:
            failure_reasons.append("Overall score is below the acceptance threshold.")
        if not semantic_passed:
            failure_reasons.append("Semantic score is below the acceptance threshold.")
        if not keyword_passed:
            failure_reasons.append("Keyword score is below the acceptance threshold.")
        if not forbidden_passed:
            failure_reasons.append("Forbidden keywords detected.")

        reason = (
            "Hybrid evaluation passed."
            if passed
            else "Hybrid evaluation failed."
        )

        return {
            "metric": "hybrid_evaluation",
            "passed": passed,
            "overall_score": overall_score,
            "raw_overall_score": raw_overall_score,
            "overall_threshold": ov_thresh,
            "weights": {
                "semantic": self.semantic_weight,
                "keyword": self.keyword_weight,
            },
            "thresholds": {
                "semantic": sem_thresh,
                "keyword": kw_thresh,
                "overall": ov_thresh,
            },
            "gates": {
                "overall_passed": overall_passed,
                "semantic_passed": semantic_passed,
                "keyword_passed": keyword_passed,
                "forbidden_passed": forbidden_passed,
            },
            "failure_reasons": failure_reasons,
            "reason": reason,
            "breakdown": {
                "semantic": semantic_report,
                "deterministic": deterministic_report,
            },
        }
