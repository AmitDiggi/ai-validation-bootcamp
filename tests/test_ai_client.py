from unittest.mock import Mock, patch

import pytest
import requests

from clients.ai_client import AIClient


@patch("clients.ai_client.requests.post")
def test_generate_response(mock_post):

    mock_response = Mock()

    mock_response.json.return_value = {
        "model": "llama3",
        "response": "Python is a programming language.",
    }

    mock_post.return_value = mock_response

    client = AIClient()

    result = client.generate_response(
        prompt="What is Python?",
        model="llama3",
    )

    # Ensure post was called once before inspecting call_args
    mock_post.assert_called_once()
    args, kwargs = mock_post.call_args

    # TODO 1: Assert response text (or parsed JSON response)
    assert result == "Python is a programming language."
    # Note: If your AIClient returns the full JSON dict instead of result["response"], use:
    # assert result == {"model": "llama3", "response": "Python is a programming language."}

    # TODO 2: Assert POST URL
    url = args[0] if args else kwargs.get("url")
    assert url == "http://localhost:11434/api/generate"

    # TODO 3: Assert request payload
    assert kwargs["json"] == {
        "model": "llama3",
        "prompt": "What is Python?",
        "stream": False,
    }

    # TODO 4: Assert timeout
    assert kwargs["timeout"] == client.timeout


@patch("clients.ai_client.requests.post")
def test_generate_response_http_error(mock_post):

    mock_response = Mock()

    mock_response.raise_for_status.side_effect = (
        requests.exceptions.HTTPError("500 Server Error")
    )

    mock_post.return_value = mock_response

    client = AIClient()

    # TODO 5: Assert HTTPError is raised
    with pytest.raises(requests.exceptions.HTTPError, match="500 Server Error"):
        client.generate_response(
            prompt="What is Python?",
            model="llama3",
        )
