import copy
import json
import pytest
import requests

from unittest.mock import patch, MagicMock

from clients.ai_client import AIClient


VALID_API_RESPONSE = {
    "request_id": "REQ-1001",
    "model": "llama3",
    "response": (
        "Customers can return products "
        "within 30 days of delivery."
    ),
    "done": True,
    "metadata": {
        "latency_ms": 1250,
        "usage": {
            "prompt_tokens": 35,
            "completion_tokens": 15,
            "total_tokens": 50
        }
    },
    "sources": [
        {
            "document_id": "DOC-001",
            "relevance_score": 0.95
        },
        {
            "document_id": "DOC-002",
            "relevance_score": 0.82
        }
    ]
}


@pytest.fixture
def client():
    return AIClient()


@pytest.fixture
def valid_api_response():
    return copy.deepcopy(VALID_API_RESPONSE)


# ==========================================
# Part A: Constructor validation (TC01 - TC05)
# ==========================================

def test_tc01_default_configuration():
    c = AIClient()
    assert c.base_url == "http://localhost:11434"
    assert c.timeout == 30


def test_tc02_custom_configuration():
    c = AIClient(base_url="https://example.com", timeout=60)
    assert c.base_url == "https://example.com"
    assert c.timeout == 60


def test_tc03_url_with_trailing_slashes():
    c = AIClient(base_url="http://localhost:11434///", timeout=30)
    assert c.base_url == "http://localhost:11434"
    assert c.timeout == 30


@pytest.mark.parametrize(
    "invalid_url",
    [
        None,
        "",
        "   ",
        "ftp://localhost",
        "http://",
        "http://:11434",
        "https://user@",
    ],
)
def test_tc04_invalid_base_urls(invalid_url):
    with pytest.raises(ValueError):
        AIClient(base_url=invalid_url)


@pytest.mark.parametrize(
    "invalid_timeout",
    [
        0,
        -1,
        True,
        2.5,
        "30",
        None,
    ],
)
def test_tc05_invalid_timeout_values(invalid_timeout):
    with pytest.raises(ValueError):
        AIClient(timeout=invalid_timeout)


# ===================================================
# Part B: Successful HTTP communication (TC06 - TC09)
# ===================================================

@patch("clients.ai_client.requests.post")
def test_tc06_tc09_generate_response_success(
    mock_post,
    client,
    valid_api_response,
):
    mock_response = MagicMock()
    mock_response.json.return_value = valid_api_response
    mock_post.return_value = mock_response

    prompt = "What is the product return policy?"
    result = client.generate_response(prompt=prompt)
    print(json.dumps(result, indent=4))

    # TC06: Returned dictionary matches mocked API response & exact request arguments
    assert result == valid_api_response
    mock_post.assert_called_once_with(
        "http://localhost:11434/api/generate",
        json={
            "model": "llama3",
            "prompt": prompt,
            "stream": False,
        },
        timeout=30,
    )

    # TC09: Both raise_for_status() and json() invoked once
    mock_response.raise_for_status.assert_called_once()
    mock_response.json.assert_called_once()


@patch("clients.ai_client.requests.post")
def test_tc07_request_with_custom_model(
    mock_post,
    client,
    valid_api_response,
):
    valid_api_response["model"] = "mistral"
    mock_response = MagicMock()
    mock_response.json.return_value = valid_api_response
    mock_post.return_value = mock_response

    result = client.generate_response(
        prompt="Explain return rules.",
        model="mistral",
    )

    assert result["model"] == "mistral"
    mock_post.assert_called_once_with(
        "http://localhost:11434/api/generate",
        json={
            "model": "mistral",
            "prompt": "Explain return rules.",
            "stream": False,
        },
        timeout=30,
    )


@patch("clients.ai_client.requests.post")
def test_tc08_custom_url_and_timeout(
    mock_post,
    valid_api_response,
):
    custom_client = AIClient(base_url="https://llm.internal", timeout=45)
    mock_response = MagicMock()
    mock_response.json.return_value = valid_api_response
    mock_post.return_value = mock_response

    custom_client.generate_response(prompt="Hello")

    mock_post.assert_called_once_with(
        "https://llm.internal/api/generate",
        json={
            "model": "llama3",
            "prompt": "Hello",
            "stream": False,
        },
        timeout=45,
    )


# ==========================================
# Part C: Input validation (TC10 - TC12)
# ==========================================

@pytest.mark.parametrize("invalid_prompt", [None, "", "   ", 123, True])
@patch("clients.ai_client.requests.post")
def test_tc10_tc12_invalid_prompts(mock_post, client, invalid_prompt):
    with pytest.raises(ValueError):
        client.generate_response(prompt=invalid_prompt)

    # TC12: HTTP mock never called
    mock_post.assert_not_called()


@pytest.mark.parametrize("invalid_model", [None, "", "   ", 123, True])
@patch("clients.ai_client.requests.post")
def test_tc11_tc12_invalid_models(mock_post, client, invalid_model):
    with pytest.raises(ValueError):
        client.generate_response(prompt="Valid prompt", model=invalid_model)

    # TC12: HTTP mock never called
    mock_post.assert_not_called()


# =====================================================
# Part D: HTTP and network exceptions (TC13 - TC16)
# =====================================================

@pytest.mark.parametrize("status_code", [400, 401, 404, 500])
@patch("clients.ai_client.requests.post")
def test_tc13_tc16_http_status_errors(mock_post, client, status_code):
    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError(
        f"{status_code} Error"
    )
    mock_post.return_value = mock_response

    with pytest.raises(requests.exceptions.HTTPError):
        client.generate_response(prompt="Valid prompt")

    mock_response.raise_for_status.assert_called_once()
    # TC16: HTTP error occurs before JSON parsing
    mock_response.json.assert_not_called()


@patch("clients.ai_client.requests.post")
def test_tc14_request_timeout(mock_post, client):
    mock_post.side_effect = requests.exceptions.Timeout("Request timed out")

    with pytest.raises(requests.exceptions.Timeout):
        client.generate_response(prompt="Valid prompt")


@patch("clients.ai_client.requests.post")
def test_tc15_connection_failure(mock_post, client):
    mock_post.side_effect = requests.exceptions.ConnectionError("Connection refused")

    with pytest.raises(requests.exceptions.ConnectionError):
        client.generate_response(prompt="Valid prompt")


# ====================================================
# Part E: JSON parsing and response type (TC17 - TC20)
# ====================================================

@patch("clients.ai_client.requests.post")
def test_tc17_malformed_json_preserves_cause(mock_post, client):
    original_err = json.JSONDecodeError("Expecting value", "not-json", 0)
    mock_response = MagicMock()
    mock_response.json.side_effect = original_err
    mock_post.return_value = mock_response

    with pytest.raises(ValueError, match="Invalid JSON") as exc_info:
        client.generate_response(prompt="Valid prompt")

    assert exc_info.value.__cause__ is original_err


@pytest.mark.parametrize(
    "non_dict_body",
    [
        pytest.param([{"request_id": "REQ-1"}], id="TC18_json_root_list"),
        pytest.param(None, id="TC19_json_root_none"),
        pytest.param("plain string response", id="TC20_json_root_string"),
    ],
)
@patch("clients.ai_client.requests.post")
def test_tc18_tc20_non_dict_json_root(mock_post, client, non_dict_body):
    mock_response = MagicMock()
    mock_response.json.return_value = non_dict_body
    mock_post.return_value = mock_response

    with pytest.raises(ValueError, match="dictionary"):
        client.generate_response(prompt="Valid prompt")


# ================================================================
# Part F: Integration with the response validator (TC21 - TC26)
# ================================================================

@patch("clients.ai_client.requests.post")
def test_tc21_tc24_generate_validated_response_success(
    mock_post,
    client,
    valid_api_response,
):
    mock_response = MagicMock()
    mock_response.json.return_value = valid_api_response
    mock_post.return_value = mock_response

    report = client.generate_validated_response(
        prompt="What is the product return policy?"
    )
    print(json.dumps(report, indent=4))

    expected_report = {
        "valid": True,
        "request_id": "REQ-1001",
        "model": "llama3",
        "response": (
            "Customers can return products "
            "within 30 days of delivery."
        ),
        "latency_ms": 1250,
        "prompt_tokens": 35,
        "completion_tokens": 15,
        "total_tokens": 50,
        "source_count": 2,
        "source_ids": ["DOC-001", "DOC-002"],
        "average_relevance_score": 0.885,
        "reason": "AI API response validation passed.",
    }

    # TC21: Complete structured validation report
    assert report == expected_report
    # TC24: Exactly one HTTP request
    mock_post.assert_called_once()


@patch("clients.ai_client.requests.post")
def test_tc22_invalid_token_consistency(
    mock_post,
    client,
    valid_api_response,
):
    valid_api_response["metadata"]["usage"]["total_tokens"] = 999
    mock_response = MagicMock()
    mock_response.json.return_value = valid_api_response
    mock_post.return_value = mock_response

    with pytest.raises(ValueError, match="Total tokens must equal"):
        client.generate_validated_response(prompt="What is the return policy?")


@patch("clients.ai_client.requests.post")
def test_tc23_returned_model_mismatch(
    mock_post,
    client,
valid_api_response,
):
    valid_api_response["model"] = "mistral"
    mock_response = MagicMock()
    mock_response.json.return_value = valid_api_response
    mock_post.return_value = mock_response

    with pytest.raises(ValueError, match="does not match requested model"):
        client.generate_validated_response(
            prompt="What is the return policy?",
            model="llama3"
        )

@patch("clients.ai_client.requests.post")
def test_tc25_http_failure_during_validated_request(
mock_post,
client,
):
    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = requests.exceptions.HTTPError("500 Server Error")
    mock_post.return_value = mock_response

    with pytest.raises(requests.exceptions.HTTPError):
        client.generate_validated_response(prompt="What is the return policy?")

@patch("clients.ai_client.requests.post")
def test_tc26_response_contract_failure_propagated(
mock_post,
client,
valid_api_response,
):
    valid_api_response["done"] = False
    mock_response = MagicMock()
    mock_response.json.return_value = valid_api_response
    mock_post.return_value = mock_response

    with pytest.raises(ValueError, match="done must be exactly True"):
        client.generate_validated_response(prompt="What is the return policy?")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))