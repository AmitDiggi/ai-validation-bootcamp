def validate_llm_response(
    data: dict,
    required_keywords: list[str]
) -> bool:
    # Validate input is a dictionary
    if not isinstance(data, dict):
        return False

    # Validate response is a nonempty string (reject whitespace)
    response = data.get("response")
    if not isinstance(response, str) or not response.strip():
        return False

    # Validate done is exactly True
    if data.get("done") is not True:
        return False

    # Check all keywords using case-insensitive matching
    response_lower = response.lower()
    if not all(keyword.lower() in response_lower for keyword in required_keywords):
        return False

    return True
