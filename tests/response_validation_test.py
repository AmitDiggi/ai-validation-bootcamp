
def validate_llm_response(
    data: dict,
    required_keywords: list[str]
) -> bool:

    # TODO 1: Validate input is a dictionary
    if not isinstance(data, dict):
        return False

    # TODO 2: Validate response is a
    # nonempty string (reject whitespace)
    response = data.get("response")
    if not isinstance(response, str) or not response.strip():
        return False

    # TODO 3: Validate done is exactly True
    if data.get("done") is not True:
        return False

    # TODO 4: Check all keywords
    # using case-insensitive matching
    response_lower = response.lower()
    if not all(keyword.lower() in response_lower for keyword in required_keywords):
        return False

    # TODO 5: Return True if valid
    return True


data = {
    "model": "llama3",
    "response": "Python is a high-level programming language.",
    "done": True
}

result = validate_llm_response(
    data,
    ["python", "programming"]
)

print("PASS" if result else "FAIL")
