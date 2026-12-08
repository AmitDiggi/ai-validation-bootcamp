import math


def generate_evaluation_summary(
    results: list[dict]
) -> dict:
    # Validate results is a non-empty list
    if not isinstance(results, list) or not results:
        raise ValueError("results must be a non-empty list of dictionaries.")

    required_keys = {"test_id", "intent", "score", "passed"}
    seen_test_ids = set()

    for item in results:
        # Validate dictionary structure and required fields
        if not isinstance(item, dict) or not required_keys.issubset(item.keys()):
            raise ValueError(
                "Each item in results must be a dict containing 'test_id', 'intent', 'score', and 'passed'."
            )

        # Validate test_id is a non-empty string and check for duplicates
        test_id = item["test_id"]
        if not isinstance(test_id, str) or not test_id.strip():
            raise ValueError("'test_id' must be a non-empty string.")
        if test_id in seen_test_ids:
            raise ValueError(f"Duplicate test_id detected: '{test_id}'.")
        seen_test_ids.add(test_id)

        # Validate intent is a non-empty string
        if not isinstance(item["intent"], str) or not item["intent"].strip():
            raise ValueError("'intent' must be a non-empty string.")

        # Validate score is a finite numeric value (not bool) within [0.0, 1.0]
        score = item["score"]
        if (
            isinstance(score, bool)
            or not isinstance(score, (int, float))
            or not math.isfinite(score)
        ):
            raise ValueError("'score' must be a finite numeric value.")
        if not (0.0 <= score <= 1.0):
            raise ValueError(f"'score' must be between 0.0 and 1.0 inclusive, got {score}.")

        # Validate passed is strictly a boolean
        if not isinstance(item["passed"], bool):
            raise ValueError("'passed' must be a boolean value.")

    total_tests = len(results)
    passed_tests = sum(1 for item in results if item["passed"] is True)
    failed_tests = total_tests - passed_tests

    raw_pass_rate = (passed_tests / total_tests) * 100
    pass_percentage = round(raw_pass_rate, 2)

    scores = [float(item["score"]) for item in results]
    average_score = round(sum(scores) / total_tests, 4)
    highest_score = max(scores)
    lowest_score = min(scores)

    failed_test_ids = [item["test_id"] for item in results if item["passed"] is False]
    unique_intents = sorted({item["intent"] for item in results})

    overall_status = "PASS" if raw_pass_rate >= 80.0 else "FAIL"

    return {
        "total_tests": total_tests,
        "passed_tests": passed_tests,
        "failed_tests": failed_tests,
        "pass_percentage": pass_percentage,
        "average_score": average_score,
        "highest_score": highest_score,
        "lowest_score": lowest_score,
        "failed_test_ids": failed_test_ids,
        "unique_intents": unique_intents,
        "overall_status": overall_status,
    }
