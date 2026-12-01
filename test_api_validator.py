
from unittest.mock import Mock, patch

import pytest
import requests

from day2_api import validate_api_response


@pytest.mark.parametrize(
    "payload, expected",
    [
        (
            {
                "id": 1,
                "title": "Valid title",
                "body": "Valid body"
            },
            True
        ),
        (
            {
                "id": 1,
                "title": "",
                "body": "Valid body"
            },
            False
        ),
        (
            {
                "id": "invalid",
                "title": "Valid title",
                "body": "Valid body"
            },
            False
        ),
        (
            {
                "id": 1,
                "title": "Valid title"
            },
            False
        )
    ]
)
@patch("day2_api.requests.get")
def test_validate_api_response(
    mock_get, payload, expected
):
    mock_response = Mock()
    mock_response.status_code = 200
    mock_response.json.return_value = payload

    mock_get.return_value = mock_response

    result = validate_api_response(
        "https://example.com/posts/1"
    )

    assert result is expected


@patch("day2_api.requests.get")
def test_api_timeout(mock_get):
    mock_get.side_effect = requests.exceptions.Timeout()

    assert validate_api_response(
        "https://example.com/posts/1"
    ) is False
