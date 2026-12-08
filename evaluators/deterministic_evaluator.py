import json
import math


def evaluate_deterministic_response(
    response: str,
    required_keywords: list[str],
    forbidden_keywords: list[str],
    threshold: float = 0.80,
) -> dict:
    # TODO 1: Validate response
    if not isinstance(response, str) or not response.strip():
        raise ValueError("response must be a non-empty string.")

    # TODO 2: Validate keyword lists
    if (
        not isinstance(required_keywords, list)
        or not required_keywords
        or not all(isinstance(kw, str) and kw.strip() for kw in required_keywords)
    ):
        raise ValueError(
            "required_keywords must be a non-empty list of non-empty strings."
        )

    if not isinstance(forbidden_keywords, list) or not all(
        isinstance(kw, str) and kw.strip() for kw in forbidden_keywords
    ):
        raise ValueError(
            "forbidden_keywords must be a list of non-empty strings."
        )

    # TODO 3 & 4: Normalize keywords and detect duplicates and conflicts
    normalized_required = []
    seen_required = set()
    for kw in required_keywords:
        norm = kw.strip().lower()
        if norm in seen_required:
            raise ValueError(f"Duplicate normalized keyword in required_keywords: '{norm}'.")
        seen_required.add(norm)
        normalized_required.append((kw, norm))

    normalized_forbidden = []
    seen_forbidden = set()
    for kw in forbidden_keywords:
        norm = kw.strip().lower()
        if norm in seen_forbidden:
            raise ValueError(f"Duplicate normalized keyword in forbidden_keywords: '{norm}'.")
        if norm in seen_required:
            raise ValueError(
                f"Conflicting keyword '{norm}' appears in both required_keywords and forbidden_keywords."
            )
        seen_forbidden.add(norm)
        normalized_forbidden.append((kw, norm))

    # TODO 5: Validate threshold safely (guard against huge ints before float/isfinite conversion)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("threshold must be a numeric value (int or float), not a boolean.")

    if isinstance(threshold, float) and not math.isfinite(threshold):
        raise ValueError("threshold must be a finite numeric value.")

    if not (0 <= threshold <= 1):
        raise ValueError("threshold must be between 0.0 and 1.0 inclusive.")

    # TODO 6: Calculate required keyword coverage
    normalized_response = response.lower()
    matched_keywords = []
    missing_keywords = []

    for original_kw, norm_kw in normalized_required:
        if norm_kw in normalized_response:
            matched_keywords.append(original_kw)
        else:
            missing_keywords.append(original_kw)

    # TODO 7: Detect forbidden keywords
    detected_forbidden_keywords = [
        original_kw
        for original_kw, norm_kw in normalized_forbidden
        if norm_kw in normalized_response
    ]

    # TODO 8: Calculate raw and rounded scores
    raw_score = len(matched_keywords) / len(required_keywords)
    score = round(raw_score, 4)

    # TODO 9: Apply acceptance conditions
    coverage_passed = raw_score >= threshold
    forbidden_passed = len(detected_forbidden_keywords) == 0
    passed = coverage_passed and forbidden_passed

    # TODO 10: Build failure reasons
    failure_reasons = []
    if not coverage_passed:
        failure_reasons.append("Keyword score is below the acceptance threshold.")
    if not forbidden_passed:
        failure_reasons.append("Forbidden keywords detected.")

    reason = (
        "Deterministic evaluation passed."
        if passed
        else "Deterministic evaluation failed."
    )

    return {
        "metric": "deterministic_evaluation",
        "passed": passed,
        "score": score,
        "raw_score": raw_score,
        "threshold": float(threshold),
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "detected_forbidden_keywords": detected_forbidden_keywords,
        "failure_reasons": failure_reasons,
        "reason": reason,
    }


if __name__ == "__main__":
    sample_response = (
        "Customers can return products within "
        "30 days of delivery."
    )
    required = ["return", "30 days", "delivery"]
    forbidden = ["90 days", "cannot return", "no refunds"]

    print(
        json.dumps(
            evaluate_deterministic_response(sample_response, required, forbidden, 0.80),
            indent=4,
        )
    )
