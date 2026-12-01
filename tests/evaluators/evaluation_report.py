def evaluate_keyword_coverage(
    response: str,
    required_keywords: list[str],
) -> dict:
    if not isinstance(response, str) or not response.strip():
        raise ValueError("response must be a non-empty string.")
    if (
        not isinstance(required_keywords, list)
        or not required_keywords
        or not all(isinstance(keyword, str) and keyword.strip() for keyword in required_keywords)
    ):
        raise ValueError("required_keywords must be a non-empty list of non-empty strings.")

    normalized_response = response.lower()
    matched_keywords = [
        keyword
        for keyword in required_keywords
        if keyword.strip().lower() in normalized_response
    ]
    missing_keywords = [
        keyword
        for keyword in required_keywords
        if keyword.strip().lower() not in normalized_response
    ]
    raw_score = len(matched_keywords) / len(required_keywords)
    score = round(raw_score, 4)
    passed = not missing_keywords
    reason = (
        "All required keywords are present."
        if passed
        else f"Missing required keywords: {', '.join(missing_keywords)}."
    )

    return {
        "metric": "keyword_coverage",
        "passed": passed,
        "score": score,
        "raw_score": raw_score,
        "required_keywords": required_keywords,
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "reason": reason,
    }
