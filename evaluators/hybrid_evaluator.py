import math
import json
import sys
from pathlib import Path


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from clients.embedding_client import EmbeddingClient

if __package__:
    from .evaluation_report import evaluate_keyword_coverage
    from .semantic_evaluator import SemanticEvaluator
else:
    from evaluators.evaluation_report import evaluate_keyword_coverage
    from evaluators.semantic_evaluator import SemanticEvaluator


class HybridEvaluator:

    def __init__(
        self,
        semantic_evaluator: SemanticEvaluator
    ):
        # TODO 1:
        # Validate and store the injected evaluator
        if not isinstance(semantic_evaluator, SemanticEvaluator):
            raise ValueError("semantic_evaluator must be an instance of SemanticEvaluator.")
        self.semantic_evaluator = semantic_evaluator

    def validate_business_rules(
        self,
        response: str
    ) -> dict:

        # TODO 2:
        # Validate response is a non-empty string
        if not isinstance(response, str) or not response.strip():
            raise ValueError("response must be a non-empty string.")

        # TODO 3:
        # Convert response to lowercase
        normalized = response.lower()

        # TODO 4:
        # Create a list called failed_rules
        failed_rules = []

        # TODO 5:
        # Check if "30 days" is missing
        if "30 days" not in normalized:
            failed_rules.append("Missing required return window: '30 days'")

        # TODO 6:
        # Check if "90 days" is present
        if "90 days" in normalized:
            failed_rules.append("Forbidden return window present: '90 days'")

        # TODO 7:
        # Check if "cannot return" is present
        if "cannot return" in normalized:
            failed_rules.append("Contradictory policy statement present: 'cannot return'")

        # TODO 8:
        # Business rules pass only when
        # failed_rules is empty
        passed = len(failed_rules) == 0

        # TODO 9:
        # Return a report containing:
        # passed, score, failed_rules
        # Score must be 1.0 or 0.0
        return {
            "passed": passed,
            "score": 1.0 if passed else 0.0,
            "failed_rules": failed_rules,
        }

    def evaluate(
        self,
        expected_response: str,
        actual_response: str,
        required_keywords: list[str],
        overall_threshold: float = 0.80
    ) -> dict:

        # TODO 10:
        # Validate expected and actual responses
        if not isinstance(expected_response, str) or not expected_response.strip():
            raise ValueError("expected_response must be a non-empty string.")
        if not isinstance(actual_response, str) or not actual_response.strip():
            raise ValueError("actual_response must be a non-empty string.")

        # TODO 11:
        # Validate required_keywords
        if (
            not isinstance(required_keywords, list)
            or not required_keywords
            or not all(isinstance(kw, str) and kw.strip() for kw in required_keywords)
        ):
            raise ValueError("required_keywords must be a non-empty list of non-empty strings.")

        # TODO 12:
        # Validate overall_threshold:
        # finite numeric value between 0 and 1
        # Reject Boolean values
        if (
            isinstance(overall_threshold, bool)
            or not isinstance(overall_threshold, (int, float))
            or not math.isfinite(overall_threshold)
            or not (0.0 <= overall_threshold <= 1.0)
        ):
            raise ValueError("overall_threshold must be a finite numeric value between 0.0 and 1.0.")

        # TODO 13:
        # Call the semantic evaluator
        semantic_report = self.semantic_evaluator.evaluate(
            expected_response=expected_response,
            actual_response=actual_response,
        )

        # TODO 14:
        # Call evaluate_keyword_coverage()
        keyword_report = evaluate_keyword_coverage(
            response=actual_response,
            required_keywords=required_keywords,
        )

        # TODO 15:
        # Call validate_business_rules()
        business_report = self.validate_business_rules(actual_response)

        # TODO 16:
        # Extract raw semantic score
        # Clip negative similarity to zero
        # for weighted aggregation
        raw_semantic_score = max(0.0, semantic_report["raw_score"])

        # TODO 17:
        # Extract raw keyword score
        raw_keyword_score = keyword_report["raw_score"]

        # TODO 18:
        # Extract business-rule score
        business_score = business_report["score"]

        # TODO 19:
        # Calculate weighted raw overall score
        # Semantic: 0.50
        # Keywords: 0.30
        # Business rules: 0.20
        raw_overall_score = (
            (0.50 * raw_semantic_score)
            + (0.30 * raw_keyword_score)
            + (0.20 * business_score)
        )

        # TODO 20:
        # Round overall score to 4 decimals
        overall_score = round(raw_overall_score, 4)

        # TODO 21:
        # Apply threshold and critical hard gate
        score_passed = raw_overall_score >= overall_threshold
        rules_passed = business_report["passed"]
        passed = score_passed and rules_passed

        # TODO 22:
        # Create failure reasons:
        # - Overall score below threshold
        # - Critical business rules failed
        # Include both reasons when applicable
        failure_reasons = []
        if not score_passed:
            failure_reasons.append(
                f"Overall score {overall_score:.4f} is below threshold {overall_threshold:.4f}."
            )
        if not rules_passed:
            failure_reasons.append(
                f"Critical business rules failed: {', '.join(business_report['failed_rules'])}."
            )

        reason = (
            f"Passed: Overall score {overall_score:.4f} meets threshold "
            f"{overall_threshold:.4f} and all business rules passed."
            if passed
            else "Failed: " + " ".join(failure_reasons)
        )

        # TODO 23:
        # Return structured evaluation report
        return {
            "metric": "hybrid_evaluation",
            "passed": passed,
            "overall_score": overall_score,
            "raw_overall_score": raw_overall_score,
            "overall_threshold": overall_threshold,
            "reason": reason,
            "failure_reasons": failure_reasons,
            "breakdown": {
                "semantic": semantic_report,
                "keyword_coverage": keyword_report,
                "business_rules": business_report,
            },
        }


if __name__ == "__main__":

    embedding_client = EmbeddingClient()

    semantic_evaluator = SemanticEvaluator(
        embedding_client
    )

    evaluator = HybridEvaluator(
        semantic_evaluator
    )

    expected = (
        "Customers can return products "
        "within 30 days of delivery."
    )

    keywords = [
        "return",
        "30 days",
        "delivery"
    ]

    actual_responses = [
        "Customers can return products within 30 days of delivery.",

        "Products can be returned within 30 days after delivery.",

        "Customers cannot return products within 30 days of delivery.",

        "Customers can return products within 90 days of delivery.",

        "The weather is sunny today.",

        "Buyers may send items back within thirty days of receiving them."
    ]

    # TODO 24:
    # Iterate through all six responses
    for actual in actual_responses:
        # TODO 25:
        # Evaluate each response
        report = evaluator.evaluate(
            expected_response=expected,
            actual_response=actual,
            required_keywords=keywords,
            overall_threshold=0.80,
        )

        # TODO 26:
        # Print structured JSON reports
        print(json.dumps(report, indent=4))
