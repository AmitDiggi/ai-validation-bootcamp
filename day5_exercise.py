import json
import sys
from pathlib import Path

import pytest

# Ensure the project root (and its ``evaluators`` package) is importable.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from importlib import import_module

generate_evaluation_summary = import_module(
    "evaluators.evaluation_summary"
).generate_evaluation_summary

EVALUATION_RESULTS = [
    {"test_id": "TC01", "intent": "order_tracking", "score": 0.95, "passed": True},
    {"test_id": "TC02", "intent": "order_cancellation", "score": 0.65, "passed": False},
    {"test_id": "TC03", "intent": "refund", "score": 0.85, "passed": True},
    {"test_id": "TC04", "intent": "product_return", "score": 0.70, "passed": False},
    {"test_id": "TC05", "intent": "order_tracking", "score": 1.0, "passed": True},
    {"test_id": "TC06", "intent": "refund", "score": 0.90, "passed": True},
]


def test_valid_dataset_report():
    expected = {
        "total_tests": 6,
        "passed_tests": 4,
        "failed_tests": 2,
        "pass_percentage": 66.67,
        "average_score": 0.8417,
        "highest_score": 1.0,
        "lowest_score": 0.65,
        "failed_test_ids": ["TC02", "TC04"],
        "unique_intents": [
            "order_cancellation",
            "order_tracking",
            "product_return",
            "refund",
        ],
        "overall_status": "FAIL",
    }

    assert generate_evaluation_summary(EVALUATION_RESULTS) == expected


def test_negative_score_rejected():
    results = [
        {"test_id": "TC01", "intent": "refund", "score": -0.01, "passed": False}
    ]
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        generate_evaluation_summary(results)


def test_score_above_one_rejected():
    results = [
        {"test_id": "TC01", "intent": "refund", "score": 1.01, "passed": True}
    ]
    with pytest.raises(ValueError, match="between 0.0 and 1.0"):
        generate_evaluation_summary(results)


def test_duplicate_test_ids_rejected():
    results = [
        {"test_id": "TC01", "intent": "refund", "score": 0.90, "passed": True},
        {"test_id": "TC01", "intent": "order_tracking", "score": 0.85, "passed": True},
    ]
    with pytest.raises(ValueError, match="Duplicate test_id"):
        generate_evaluation_summary(results)


if __name__ == "__main__":
    summary = generate_evaluation_summary(EVALUATION_RESULTS)
    print(json.dumps(summary, indent=4))
