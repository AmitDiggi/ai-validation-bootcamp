import pytest

from evaluators.llm_validator import validate_llm_response


@pytest.mark.parametrize(
    "data, required_keywords, expected",
    [
        # TC01: Valid response
        (
            {
                "response": "Python is a programming language.",
                "done": True,
            },
            ["python", "programming"],
            True,
        ),
        # TODO 1: Empty response
        (
            {
                "response": "",
                "done": True,
            },
            ["python"],
            False,
        ),
        # TODO 2: Whitespace-only response
        (
            {
                "response": "   \t\n  ",
                "done": True,
            },
            ["python"],
            False,
        ),
        # TODO 3: Missing required keyword
        (
            {
                "response": "Python is a programming language.",
                "done": True,
            },
            ["python", "java"],
            False,
        ),
        # TODO 4: done=False
        (
            {
                "response": "Python is a programming language.",
                "done": False,
            },
            ["python"],
            False,
        ),
        # TODO 5: done=1
        (
            {
                "response": "Python is a programming language.",
                "done": 1,
            },
            ["python"],
            False,
        ),
        # TODO 6: done="True"
        (
            {
                "response": "Python is a programming language.",
                "done": "True",
            },
            ["python"],
            False,
        ),
        # TODO 7: Input is a list
        (
            ["Python is a programming language.", True],
            ["python"],
            False,
        ),
        # TODO 8: Missing response field
        (
            {
                "done": True,
            },
            ["python"],
            False,
        ),
        # TODO 9: Case-insensitive keyword matching
        (
            {
                "response": "pYtHoN is a PROGRAMMING language.",
                "done": True,
            },
            ["PYTHON", "programming"],
            True,
        ),
    ],
)
def test_validate_llm_response(
    data,
    required_keywords,
    expected
):
    # TODO 10: Call validate_llm_response()
    actual = validate_llm_response(data, required_keywords)

    # TODO 11: Assert actual result matches expected
    assert actual is expected
