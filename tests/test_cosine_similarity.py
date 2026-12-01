import pytest

from clients.cosine_similarity import (
    calculate_cosine_similarity
)


# Part A: Valid vector scenarios

@pytest.mark.parametrize(
    "vector_a, vector_b, expected_score",
    [
        pytest.param(
            list((1, 2, 3)),
            list((2, 3, 4)),
            0.9926,
            id="similar_vectors",
        ),
        # TODO: TC02 - Identical vectors
        pytest.param(
            list((1, 2, 3)),
            list((1, 2, 3)),
            1.0000,
            id="identical_vectors",
        ),
        # TODO: TC03 - Scaled vectors
        pytest.param(
            list((1, 2, 3)),
            list((3, 6, 9)),
            1.0000,
            id="scaled_vectors",
        ),
        # TODO: TC04 - Orthogonal vectors
        pytest.param(
            list((1, 0, 0)),
            list((0, 1, 0)),
            0.0000,
            id="orthogonal_vectors",
        ),
        # TODO: TC05 - Opposite vectors
        pytest.param(
            list((1, 2, 3)),
            list((-1, -2, -3)),
            -1.0000,
            id="opposite_vectors",
        ),
        # TODO: TC06 - Positive similarity
        pytest.param(
            list((1, 0, 1)),
            list((1, 1, 0)),
            0.5000,
            id="positive_similarity",
        ),
        # TODO: TC07 - Negative similarity
        pytest.param(
            list((1, 0, -1)),
            list((-1, 1, 0)),
            -0.5000,
            id="negative_similarity",
        ),
        # TODO: TC08 - Decimal vector elements
        pytest.param(
            list((0.1, 0.2, 0.3)),
            list((0.4, 0.5, 0.6)),
            0.9746,
            id="decimal_vector_elements",
        ),
    ],
)
def test_valid_cosine_similarity(
    vector_a,
    vector_b,
    expected_score,
):
    result = calculate_cosine_similarity(
        vector_a, vector_b
    )

    # TODO: Assert expected score using pytest.approx()
    assert result == pytest.approx(expected_score)

    # TODO: Assert result is a float
    assert isinstance(result, float)

    # TODO: Assert score is between -1.0 and 1.0
    assert -1.0 <= result <= 1.0


# Part B: Invalid vector scenarios

@pytest.mark.parametrize(
    "vector_a, vector_b, expected_error",
    [
        pytest.param(
            list((0, 0)),
            list((1, 2)),
            "Vector magnitude cannot be zero",
            id="zero_magnitude_vector_a",
        ),
        # TODO: TC10 - Zero magnitude vector B
        pytest.param(
            list((1, 2)),
            list((0, 0)),
            "Vector magnitude cannot be zero",
            id="zero_magnitude_vector_b",
        ),
        # TODO: TC11 - Unequal dimensions
        pytest.param(
            list((1, 2)),
            list((1, 2, 3)),
            "Vectors must have the same dimensions",
            id="unequal_dimensions",
        ),
        # TODO: TC12 - Empty vector A
        pytest.param(
            list(),
            list((1, 2)),
            "Both vectors must be non-empty lists",
            id="empty_vector_a",
        ),
        # TODO: TC13 - Empty vector B
        pytest.param(
            list((1, 2)),
            list(),
            "Both vectors must be non-empty lists",
            id="empty_vector_b",
        ),
        # TODO: TC14 - String element
        pytest.param(
            list((1, "2")),
            list((1, 2)),
            "All vector elements must be finite numeric values",
            id="string_element",
        ),
        # TODO: TC15 - None vector
        pytest.param(
            None,
            list((1, 2)),
            "Both vectors must be non-empty lists",
            id="none_vector",
        ),
        # TODO: TC16 - Boolean element
        pytest.param(
            list((True, 2)),
            list((1, 2)),
            "All vector elements must be finite numeric values",
            id="boolean_element",
        ),
        # TODO: TC17 - NaN element
        pytest.param(
            list((float("nan"), 2)),
            list((1, 2)),
            "All vector elements must be finite numeric values",
            id="nan_element",
        ),
        # TODO: TC18 - Positive infinity
        pytest.param(
            list((float("inf"), 2)),
            list((1, 2)),
            "All vector elements must be finite numeric values",
            id="positive_infinity",
        ),
        # TODO: TC19 - Negative infinity
        pytest.param(
            list((float("-inf"), 2)),
            list((1, 2)),
            "All vector elements must be finite numeric values",
            id="negative_infinity",
        ),
        # TODO: TC20 - Tuple input
        pytest.param(
            (1, 2),
            list((1, 2)),
            "Both vectors must be non-empty lists",
            id="tuple_input",
        ),
    ],
)
def test_invalid_cosine_similarity(
    vector_a,
    vector_b,
    expected_error,
):
    # TODO: Validate exception type and message
    with pytest.raises(ValueError, match=expected_error):
        calculate_cosine_similarity(vector_a, vector_b)


# Part C: Mathematical property tests

def test_cosine_similarity_symmetry():
    vector_a = list((1, 2, 3))
    vector_b = list((2, 3, 4))

    # TODO: Calculate similarity in both directions
    score_ab = calculate_cosine_similarity(vector_a, vector_b)
    score_ba = calculate_cosine_similarity(vector_b, vector_a)

    # TODO: Assert both scores are equal
    assert score_ab == pytest.approx(score_ba)


def test_positive_scaling_invariance():
    vector_a = list((1, 2, 3))
    vector_b = list((2, 3, 4))

    # TODO: Calculate original similarity
    original_score = calculate_cosine_similarity(vector_a, vector_b)

    # TODO: Multiply vector_b elements by 5
    scaled_b = [x * 5 for x in vector_b]

    # TODO: Calculate transformed similarity
    transformed_score = calculate_cosine_similarity(vector_a, scaled_b)

    # TODO: Assert similarity remains unchanged
    assert transformed_score == pytest.approx(original_score)


def test_direction_reversal():
    vector_a = list((1, 2, 3))
    vector_b = list((2, 3, 4))

    # TODO: Calculate original similarity
    original_score = calculate_cosine_similarity(vector_a, vector_b)

    # TODO: Negate all elements in vector_b
    negated_b = [-x for x in vector_b]

    # TODO: Calculate transformed similarity
    transformed_score = calculate_cosine_similarity(vector_a, negated_b)

    # TODO: Assert transformed score equals
    # negative original score
    assert transformed_score == pytest.approx(-original_score)


def test_self_similarity():
    vector = list((2, -3, 5))

    # TODO: Compare the vector with itself
    score = calculate_cosine_similarity(vector, vector)

    # TODO: Assert similarity equals 1.0
    assert score == pytest.approx(1.0)


def test_cosine_similarity_can_return_unrounded_score():
    score = calculate_cosine_similarity([1, 2, 3], [2, 3, 4], decimals=None)

    assert score == pytest.approx(20 / (14 * 29) ** 0.5)
