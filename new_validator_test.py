import pytest
from ai_validator import evaluate_response


@pytest.mark.parametrize(
    "actual, keywords, expected",
    [
        ("ORDER SHIPPED", ["order", "shipped"], True),
        ("Order processing", ["shipped"], False),
        ("", ["order"], False),
        ("Order shipped", [], False),
        ("Order   has shipped", ["has shipped"], True),
    ]
)
def test_evaluate_response(actual, keywords, expected):
    assert evaluate_response(actual, keywords) == expected


def test_invalid_response_type():
    with pytest.raises(TypeError):
        evaluate_response(None, ["order"])
