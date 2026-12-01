
test_cases = [
    {
        "prompt": "Can I cancel a shipped order?",
        "expected_keywords": ["cannot", "shipped"],
        "actual": "You cannot cancel a shipped order."
    },
    {
        "prompt": "Can I track my order?",
        "expected_keywords": ["track", "order"],
        "actual": "You can track your order online."
    },
    {
        "prompt": "Can I return an item?",
        "expected_keywords": ["return", "30 days"],
        "actual": "Returns are accepted within 15 days."
    }
]


def evaluate_response(
    actual: str,
    expected_keywords: list
) -> bool:

    if not isinstance(actual, str):
        raise TypeError("actual must be a string")

    if not isinstance(expected_keywords, list):
        raise TypeError("expected_keywords must be a list")

    if not expected_keywords:
        return False

    if not actual.strip():
        return False

    if any(
        not isinstance(keyword, str) or not keyword.strip()
        for keyword in expected_keywords
    ):
        raise ValueError("Keywords must be non-empty strings")

    normalized_actual = " ".join(
        actual.casefold().split()
    )

    return all(
        " ".join(keyword.casefold().split())
        in normalized_actual
        for keyword in expected_keywords
    )


if __name__ == "__main__":
    passed_count = 0

    for case in test_cases:
        result = evaluate_response(
            case["actual"],
            case["expected_keywords"]
        )

        if result:
            passed_count += 1

        print(case["prompt"], result)

    pass_rate = passed_count / len(test_cases) * 100
    print(f"Pass Rate: {pass_rate:.2f}%")