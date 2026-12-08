import json
import math

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unittest.mock import MagicMock

import requests

from evaluators.evaluation_summary import generate_evaluation_summary


class AIRegressionRunner:

    def __init__(
        self,
        ai_client,
        keyword_threshold: float = 0.80
    ):
        # Validate duck-typed dependency without strict isinstance(ai_client, AIClient)
        generate_fn = getattr(ai_client, "generate_validated_response", None)
        if ai_client is None or not callable(generate_fn):
            raise ValueError(
                "ai_client must provide a callable generate_validated_response() method."
            )

        # Validate keyword_threshold: reject bool, non-numeric, NaN/inf, or out-of-range
        if (
            isinstance(keyword_threshold, bool)
            or not isinstance(keyword_threshold, (int, float))
            or not math.isfinite(keyword_threshold)
            or not (0.0 <= keyword_threshold <= 1.0)
        ):
            raise ValueError(
                "keyword_threshold must be a finite numeric value between 0.0 and 1.0 inclusive."
            )

        self.ai_client = ai_client
        self.keyword_threshold = float(keyword_threshold)

    @staticmethod
    def _validate_test_case(test_case: dict) -> None:
        if not isinstance(test_case, dict):
            raise ValueError("Each test case must be a dictionary.")

        required_fields = {"test_id", "intent", "prompt", "required_keywords"}
        if not required_fields.issubset(test_case.keys()):
            missing = sorted(required_fields - set(test_case.keys()))
            raise ValueError(f"Missing mandatory test case field(s): {', '.join(missing)}.")

        for str_field in ("test_id", "intent", "prompt"):
            val = test_case[str_field]
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Test case field '{str_field}' must be a non-empty string.")

        keywords = test_case["required_keywords"]
        if (
            not isinstance(keywords, list)
            or not keywords
            or not all(isinstance(kw, str) and kw.strip() for kw in keywords)
        ):
            raise ValueError(
                "Test case field 'required_keywords' must be a non-empty list of non-empty strings."
            )

    def evaluate_test_case(
        self,
        test_case: dict
    ) -> dict:
        # Validate test case inputs OUTSIDE the client exception-handling block
        self._validate_test_case(test_case)

        test_id = test_case["test_id"]
        intent = test_case["intent"]
        prompt = test_case["prompt"]
        required_keywords = test_case["required_keywords"]

        try:
            report = self.ai_client.generate_validated_response(prompt=prompt)
        except requests.exceptions.HTTPError as exc:
            return self._build_client_failure_result(
                test_id=test_id,
                intent=intent,
                required_keywords=required_keywords,
                failure_type="HTTP_ERROR",
                reason=str(exc) or "HTTP error occurred.",
            )
        except requests.exceptions.Timeout as exc:
            return self._build_client_failure_result(
                test_id=test_id,
                intent=intent,
                required_keywords=required_keywords,
                failure_type="TIMEOUT",
                reason=str(exc) or "Request timed out.",
            )
        except requests.exceptions.ConnectionError as exc:
            return self._build_client_failure_result(
                test_id=test_id,
                intent=intent,
                required_keywords=required_keywords,
                failure_type="CONNECTION_ERROR",
                reason=str(exc) or "Connection error occurred.",
            )
        except ValueError as exc:
            return self._build_client_failure_result(
                test_id=test_id,
                intent=intent,
                required_keywords=required_keywords,
                failure_type="VALIDATION_ERROR",
                reason=str(exc) or "Response validation failed.",
            )

        # Extract generated response from the validation report
        if not isinstance(report, dict) or not isinstance(report.get("response"), str) or not report["response"].strip():
            return self._build_client_failure_result(
                test_id=test_id,
                intent=intent,
                required_keywords=required_keywords,
                failure_type="VALIDATION_ERROR",
                reason="Client report missing valid 'response' string.",
            )

        response_text = report["response"]
        normalized_response = response_text.lower()

        matched_keywords = []
        missing_keywords = []

        for keyword in required_keywords:
            if keyword.strip().lower() in normalized_response:
                matched_keywords.append(keyword)
            else:
                missing_keywords.append(keyword)

        raw_score = len(matched_keywords) / len(required_keywords)
        score = round(raw_score, 4)
        passed = raw_score >= self.keyword_threshold

        if passed:
            failure_type = "NONE"
            reason = "Keyword evaluation passed."
        else:
            failure_type = "QUALITY_FAILURE"
            reason = "Keyword score is below the acceptance threshold."

        return {
            "test_id": test_id,
            "intent": intent,
            "score": score,
            "passed": passed,
            "response": response_text,
            "matched_keywords": matched_keywords,
            "missing_keywords": missing_keywords,
            "failure_type": failure_type,
            "reason": reason,
        }

    @staticmethod
    def _build_client_failure_result(
        test_id: str,
        intent: str,
        required_keywords: list[str],
        failure_type: str,
        reason: str,
    ) -> dict:
        return {
            "test_id": test_id,
            "intent": intent,
            "score": 0.0,
            "passed": False,
            "response": None,
            "matched_keywords": [],
            "missing_keywords": list(required_keywords),
            "failure_type": failure_type,
            "reason": reason,
        }

    def run(
        self,
        dataset: list[dict]
    ) -> dict:
        # Validate entire dataset & reject duplicate IDs BEFORE making any API request
        if not isinstance(dataset, list) or not dataset:
            raise ValueError("dataset must be a non-empty list of test case dictionaries.")

        seen_test_ids = set()
        for test_case in dataset:
            self._validate_test_case(test_case)
            test_id = test_case["test_id"]
            if test_id in seen_test_ids:
                raise ValueError(f"Duplicate test_id detected in dataset: '{test_id}'.")
            seen_test_ids.add(test_id)

        # Execute every test case in input order with per-test exception isolation
        results = [self.evaluate_test_case(tc) for tc in dataset]

        # Generate consolidated summary using Exercise 1 evaluator
        summary = generate_evaluation_summary(results)

        # Build failure breakdown across all 5 failure categories
        failure_categories = (
            "QUALITY_FAILURE",
            "HTTP_ERROR",
            "TIMEOUT",
            "CONNECTION_ERROR",
            "VALIDATION_ERROR",
        )
        failure_breakdown = {
            category: sum(1 for r in results if r["failure_type"] == category)
            for category in failure_categories
        }

        return {
            "results": results,
            "summary": summary,
            "failure_breakdown": failure_breakdown,
        }


if __name__ == "__main__":
    TEST_DATASET = [
        {
            "test_id": "TC01",
            "intent": "order_tracking",
            "prompt": "How can I track my order?",
            "required_keywords": ["order", "tracking"],
        },
        {
            "test_id": "TC02",
            "intent": "order_cancellation",
            "prompt": "Can I cancel a shipped order?",
            "required_keywords": ["cannot", "shipped", "cancel"],
        },
        {
            "test_id": "TC03",
            "intent": "refund",
            "prompt": "When will I receive my refund?",
            "required_keywords": ["refund", "5", "business days"],
        },
        {
            "test_id": "TC04",
            "intent": "product_return",
            "prompt": "What is the product return policy?",
            "required_keywords": ["return", "30 days", "delivery"],
        },
        {
            "test_id": "TC05",
            "intent": "refund",
            "prompt": "Why is my refund delayed?",
            "required_keywords": ["refund", "request"],
        },
        {
            "test_id": "TC06",
            "intent": "order_tracking",
            "prompt": "Where can I find my shipment status?",
            "required_keywords": ["tracking", "shipment"],
        },
    ]

    mock_client = MagicMock()
    mock_client.generate_validated_response.side_effect = [
        {"response": "Use the tracking link to track your order."},
        {"response": "You cannot cancel a shipped order."},
        {"response": "Your refund will arrive within 5 days."},
        {"response": "You can return products within 30 days of delivery."},
        requests.exceptions.Timeout("Request timed out"),
        {"response": "Use the tracking link to locate your shipment."},
    ]

    runner = AIRegressionRunner(ai_client=mock_client, keyword_threshold=0.80)
    consolidated_report = runner.run(TEST_DATASET)

    print(json.dumps(consolidated_report, indent=4))
