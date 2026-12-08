import json
import math


def _validate_ai_api_response(
    raw_response: str
) -> dict:
    # TODO 1: Validate raw input
    if not isinstance(raw_response, str) or not raw_response.strip():
        raise ValueError("raw_response must be a non-empty string.")

    # TODO 2: Parse JSON and handle parsing errors
    try:
        data = json.loads(raw_response)
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid JSON response.") from exc

    if not isinstance(data, dict):
        raise ValueError("Parsed JSON root must be a dictionary.")

    # TODO 3: Validate root-level fields
    required_root_fields = {"request_id", "model", "response", "done", "metadata", "sources"}
    if not required_root_fields.issubset(data.keys()):
        missing = sorted(required_root_fields - set(data.keys()))
        raise ValueError(f"Missing mandatory root field(s): {', '.join(missing)}.")

    request_id = data["request_id"]
    if not isinstance(request_id, str) or not request_id.strip():
        raise ValueError("request_id must be a non-empty string.")

    model = data["model"]
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string.")

    response_text = data["response"]
    if not isinstance(response_text, str) or not response_text.strip():
        raise ValueError("response must be a non-empty string.")

    if data["done"] is not True:
        raise ValueError("done must be exactly True.")

    # TODO 4: Validate metadata and latency
    metadata = data["metadata"]
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be a dictionary.")

    required_metadata_fields = {"latency_ms", "usage"}
    if not required_metadata_fields.issubset(metadata.keys()):
        missing_meta = sorted(required_metadata_fields - set(metadata.keys()))
        raise ValueError(f"Missing mandatory metadata field(s): {', '.join(missing_meta)}.")

    latency_ms = metadata["latency_ms"]
    if (
        isinstance(latency_ms, bool)
        or not isinstance(latency_ms, (int, float))
        or not math.isfinite(latency_ms)
        or latency_ms <= 0
    ):
        raise ValueError("latency_ms must be a finite numeric value greater than 0.")

    # TODO 5: Validate token usage and consistency
    usage = metadata["usage"]
    if not isinstance(usage, dict):
        raise ValueError("usage must be a dictionary.")

    required_usage_fields = {"prompt_tokens", "completion_tokens", "total_tokens"}
    if not required_usage_fields.issubset(usage.keys()):
        missing_usage = sorted(required_usage_fields - set(usage.keys()))
        raise ValueError(f"Missing mandatory usage field(s): {', '.join(missing_usage)}.")

    for field_name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        token_val = usage[field_name]
        if isinstance(token_val, bool) or not isinstance(token_val, int) or token_val < 0:
            raise ValueError(f"{field_name} must be a non-negative integer.")

    prompt_tokens = usage["prompt_tokens"]
    completion_tokens = usage["completion_tokens"]
    total_tokens = usage["total_tokens"]

    if total_tokens != prompt_tokens + completion_tokens:
        raise ValueError("Total tokens must equal prompt tokens plus completion tokens.")

    # TODO 6: Validate source documents and duplicates
    sources = data["sources"]
    if not isinstance(sources, list) or not sources:
        raise ValueError("sources must be a non-empty list of dictionaries.")

    source_ids = []
    seen_doc_ids = set()
    relevance_scores = []

    for source in sources:
        if not isinstance(source, dict):
            raise ValueError("Each item in sources must be a dictionary.")

        if not {"document_id", "relevance_score"}.issubset(source.keys()):
            raise ValueError("Each source document must contain 'document_id' and 'relevance_score'.")

        doc_id = source["document_id"]
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise ValueError("document_id must be a non-empty string.")

        if doc_id in seen_doc_ids:
            raise ValueError(f"Duplicate document_id detected: '{doc_id}'.")
        seen_doc_ids.add(doc_id)

        rel_score = source["relevance_score"]
        if (
            isinstance(rel_score, bool)
            or not isinstance(rel_score, (int, float))
            or not math.isfinite(rel_score)
            or not (0.0 <= rel_score <= 1.0)
        ):
            raise ValueError("relevance_score must be a finite numeric value between 0 and 1 inclusive.")

        source_ids.append(doc_id)
        relevance_scores.append(float(rel_score))

    # TODO 7: Calculate average relevance score
    average_relevance_score = round(sum(relevance_scores) / len(relevance_scores), 4)

    # TODO 8: Return structured validation report
    return {
        "valid": True,
        "request_id": request_id,
        "model": model,
        "response": response_text,
        "latency_ms": latency_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "source_count": len(sources),
        "source_ids": source_ids,
        "average_relevance_score": average_relevance_score,
        "reason": "AI API response validation passed.",
    }


def validate_ai_api_response(raw_response: str) -> dict:
    try:
        return _validate_ai_api_response(raw_response)
    except ValueError as error:
        return {
            "valid": False,
            "reason": str(error),
        }


if __name__ == "__main__":
    raw_response = """{
        "request_id": "REQ-1001",
        "model": "llama3",
        "response": "Customers can return products within 30 days of delivery.",
        "done": true,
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
    }"""

    report = validate_ai_api_response(raw_response)
    print(json.dumps(report, indent=4))
