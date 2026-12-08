import copy
import json

import pytest

from evaluators.ai_response_validator import validate_ai_api_response


VALID_PAYLOAD = {
    "request_id": "REQ-1001",
    "model": "llama3",
    "response": "Customers can return products within 30 days of delivery.",
    "done": True,
    "metadata": {
        "latency_ms": 1250,
        "usage": {
            "prompt_tokens": 35,
            "completion_tokens": 15,
            "total_tokens": 50,
        },
    },
    "sources": [
        {"document_id": "DOC-001", "relevance_score": 0.95},
        {"document_id": "DOC-002", "relevance_score": 0.82},
    ],
}


def make_payload(**mutations):
    data = copy.deepcopy(VALID_PAYLOAD)
    for key, value in mutations.items():
        if value == "__DELETE__":
            data.pop(key, None)
        else:
            data[key] = value
    return json.dumps(data)


# TC01: Valid complete JSON response
def test_tc01_valid_complete_json_response():
    result = validate_ai_api_response(json.dumps(VALID_PAYLOAD))
    print(json.dumps(result, indent=4))
    assert result == {
        "valid": True,
        "request_id": "REQ-1001",
        "model": "llama3",
        "response": "Customers can return products within 30 days of delivery.",
        "latency_ms": 1250,
        "prompt_tokens": 35,
        "completion_tokens": 15,
        "total_tokens": 50,
        "source_count": 2,
        "source_ids": ["DOC-001", "DOC-002"],
        "average_relevance_score": 0.885,
        "reason": "AI API response validation passed.",
    }


# TC24: Relevance scores exactly 0 and 1
def test_tc24_relevance_scores_exact_boundaries():
    raw = make_payload(
        sources=[
            {"document_id": "DOC-001", "relevance_score": 0},
            {"document_id": "DOC-002", "relevance_score": 1},
        ]
    )
    result = validate_ai_api_response(raw)
    print(json.dumps(result, indent=4))
    assert result["valid"] is True
    assert result["average_relevance_score"] == 0.5


# TC25: Valid zero token counts with consistent total
def test_tc25_valid_zero_token_counts():
    meta = copy.deepcopy(VALID_PAYLOAD["metadata"])
    meta["usage"] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    result = validate_ai_api_response(make_payload(metadata=meta))
    print(json.dumps(result, indent=4))
    assert result["valid"] is True
    assert result["total_tokens"] == 0


# TC02 - TC23: Negative validation scenarios
@pytest.mark.parametrize(
    "raw_input, expected_error",
    [
        pytest.param('{"model": "llama3",}', "Invalid JSON response", id="TC02_malformed_json"),
        pytest.param("", "non-empty string", id="TC03a_empty_string"),
        pytest.param("   \n\t  ", "non-empty string", id="TC03b_whitespace_string"),
        pytest.param(None, "non-empty string", id="TC04a_none_input"),
        pytest.param(VALID_PAYLOAD, "non-empty string", id="TC04b_dict_input"),
        pytest.param('[{"request_id": "REQ-1"}]', "root must be a dictionary", id="TC05_json_root_array"),
        pytest.param(make_payload(model="__DELETE__"), "Missing mandatory root field", id="TC06_missing_root_field"),
        pytest.param(make_payload(model="   "), "model must be a non-empty string", id="TC07a_empty_model"),
        pytest.param(make_payload(request_id=""), "request_id must be a non-empty string", id="TC07b_empty_request_id"),
        pytest.param(make_payload(response="   \t "), "response must be a non-empty string", id="TC08_whitespace_response"),
        pytest.param(make_payload(done=False), "done must be exactly True", id="TC09a_done_false"),
        pytest.param(make_payload(done=1), "done must be exactly True", id="TC09b_done_int_1"),
        pytest.param(make_payload(done="true"), "done must be exactly True", id="TC09c_done_str_true"),
        pytest.param(make_payload(metadata=["not_dict"]), "metadata must be a dictionary", id="TC10_metadata_not_dict"),
        pytest.param(
            make_payload(metadata={"usage": VALID_PAYLOAD["metadata"]["usage"]}),
            "Missing mandatory metadata field",
            id="TC11_missing_metadata_field",
        ),
        pytest.param(
            make_payload(metadata={"latency_ms": 0, "usage": VALID_PAYLOAD["metadata"]["usage"]}),
            "latency_ms must be a finite numeric value greater than 0",
            id="TC12a_latency_zero",
        ),
        pytest.param(
            make_payload(metadata={"latency_ms": -10, "usage": VALID_PAYLOAD["metadata"]["usage"]}),
            "latency_ms must be a finite numeric value greater than 0",
            id="TC12b_latency_negative",
        ),
        pytest.param(
            make_payload(metadata={"latency_ms": True, "usage": VALID_PAYLOAD["metadata"]["usage"]}),
            "latency_ms must be a finite numeric value greater than 0",
            id="TC13a_latency_bool",
        ),
        pytest.param(
            '{"request_id":"REQ-1","model":"m","response":"r","done":true,"metadata":{"latency_ms":NaN,"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}},"sources":[{"document_id":"D1","relevance_score":0.5}]}',
            "latency_ms must be a finite numeric value greater than 0",
            id="TC13b_latency_nan",
        ),
        pytest.param(
            '{"request_id":"REQ-1","model":"m","response":"r","done":true,"metadata":{"latency_ms":Infinity,"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}},"sources":[{"document_id":"D1","relevance_score":0.5}]}',
            "latency_ms must be a finite numeric value greater than 0",
            id="TC13c_latency_inf",
        ),
        pytest.param(
            make_payload(metadata={"latency_ms": 100, "usage": "invalid"}),
            "usage must be a dictionary",
            id="TC14_usage_not_dict",
        ),
        pytest.param(
            make_payload(
                metadata={
                    "latency_ms": 100,
                    "usage": {"prompt_tokens": -5, "completion_tokens": 15, "total_tokens": 10},
                }
            ),
            "prompt_tokens must be a non-negative integer",
            id="TC15_negative_token_count",
        ),
        pytest.param(
            make_payload(
                metadata={
                    "latency_ms": 100,
                    "usage": {"prompt_tokens": 35.5, "completion_tokens": 15, "total_tokens": 50},
                }
            ),
            "prompt_tokens must be a non-negative integer",
            id="TC16a_float_token_count",
        ),
        pytest.param(
            make_payload(
                metadata={
                    "latency_ms": 100,
                    "usage": {"prompt_tokens": "35", "completion_tokens": 15, "total_tokens": 50},
                }
            ),
            "prompt_tokens must be a non-negative integer",
            id="TC16b_string_token_count",
        ),
        pytest.param(
            make_payload(
                metadata={
                    "latency_ms": 100,
                    "usage": {"prompt_tokens": True, "completion_tokens": 15, "total_tokens": 16},
                }
            ),
            "prompt_tokens must be a non-negative integer",
            id="TC16c_bool_token_count",
        ),
        pytest.param(
            make_payload(
                metadata={
                    "latency_ms": 100,
                    "usage": {"prompt_tokens": 35, "completion_tokens": 15, "total_tokens": 60},
                }
            ),
            "Total tokens must equal prompt tokens plus completion tokens",
            id="TC17_total_token_mismatch",
        ),
        pytest.param(make_payload(sources=[]), "sources must be a non-empty list", id="TC18_empty_sources"),
        pytest.param(make_payload(sources=["DOC-001"]), "Each item in sources must be a dictionary", id="TC19_source_not_dict"),
        pytest.param(
            make_payload(sources=[{"document_id": "   ", "relevance_score": 0.9}]),
            "document_id must be a non-empty string",
            id="TC20a_empty_document_id",
        ),
        pytest.param(
            make_payload(sources=[{"document_id": "DOC-001"}]),
            "Each source document must contain",
            id="TC20b_missing_source_field",
        ),
        pytest.param(
            make_payload(sources=[{"document_id": "DOC-001", "relevance_score": 1.05}]),
            "relevance_score must be a finite numeric value between 0 and 1",
            id="TC21a_relevance_above_1",
        ),
        pytest.param(
            make_payload(sources=[{"document_id": "DOC-001", "relevance_score": -0.1}]),
            "relevance_score must be a finite numeric value between 0 and 1",
            id="TC21b_relevance_below_0",
        ),
        pytest.param(
            make_payload(sources=[{"document_id": "DOC-001", "relevance_score": True}]),
            "relevance_score must be a finite numeric value between 0 and 1",
            id="TC22a_relevance_bool",
        ),
        pytest.param(
            '{"request_id":"REQ-1","model":"m","response":"r","done":true,"metadata":{"latency_ms":100,"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}},"sources":[{"document_id":"D1","relevance_score":NaN}]}',
            "relevance_score must be a finite numeric value between 0 and 1",
            id="TC22b_relevance_nan",
        ),
        pytest.param(
            '{"request_id":"REQ-1","model":"m","response":"r","done":true,"metadata":{"latency_ms":100,"usage":{"prompt_tokens":1,"completion_tokens":1,"total_tokens":2}},"sources":[{"document_id":"D1","relevance_score":Infinity}]}',
            "relevance_score must be a finite numeric value between 0 and 1",
            id="TC22c_relevance_inf",
        ),
        pytest.param(
            make_payload(
                sources=[
                    {"document_id": "DOC-001", "relevance_score": 0.9},
                    {"document_id": "DOC-001", "relevance_score": 0.8},
                ]
            ),
            "Duplicate document_id detected",
            id="TC23_duplicate_document_ids",
        ),
    ],
)
def test_negative_validation_scenarios(raw_input, expected_error):
    result = validate_ai_api_response(raw_input)
    print(json.dumps(result, indent=4))
    assert result["valid"] is False
    assert expected_error in result["reason"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))