
import pytest
from ai_validator import evaluate_response
from desterministic_rule_validator import validate_order_cancellation


@pytest.mark.parametrize(
    "actual, expected_keywords, expected",
    [
        (
            "You can track your order.",
            ["track", "order"],
            True
        ),
        (
            "Returns accepted within 15 days.",
            ["return", "30 days"],
            False
        ),
        (
            "YOU CANNOT CANCEL SHIPPED ORDERS.",
            ["cannot", "shipped"],
            True
        ),
        (
        "You can cancel your shipped order.",
        ["cancel", "shipped"],
        True
        )
    ]
)
def test_ai_response(actual, expected_keywords, expected):
    result = evaluate_response(
        actual,
        expected_keywords
    )

    assert result == expected


@pytest.mark.parametrize(
    "response, expected",
    [
        ("You cannot cancel a shipped order.", True),
        ("You can cancel your shipped order.", False),
        ("Shipped orders are not eligible for cancellation.", True),
        ("You can track your shipped order.", False)
    ]
)
def test_order_cancellation(response, expected):
    result = validate_order_cancellation(response)
    assert result == expected
