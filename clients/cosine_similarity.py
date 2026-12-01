import math
from typing import Optional


def calculate_cosine_similarity(
    vector_a: list[float],
    vector_b: list[float],
    decimals: Optional[int] = 4,
) -> float:

    # TODO 1:
    # Validate both vectors are nonempty lists
    if (
        not isinstance(vector_a, list)
        or not isinstance(vector_b, list)
        or not vector_a
        or not vector_b
    ):
        raise ValueError("Both vectors must be non-empty lists.")

    # TODO 2:
    # Validate both vectors have equal dimensions
    if len(vector_a) != len(vector_b):
        raise ValueError("Vectors must have the same dimensions.")

    # TODO 3:
    # Validate all elements are finite numeric values
    # Reject Boolean, NaN and infinity
    for val in vector_a + vector_b:
        if (
            isinstance(val, bool)
            or not isinstance(val, (int, float))
            or not math.isfinite(val)
        ):
            raise ValueError("All vector elements must be finite numeric values (not bool, NaN, or inf).")

    # TODO 4:
    # Calculate the dot product using zip() and sum()
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))

    # TODO 5:
    # Calculate magnitude of vector_a
    magnitude_a = math.sqrt(sum(a * a for a in vector_a))

    # TODO 6:
    # Calculate magnitude of vector_b
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    # TODO 7:
    # Raise ValueError if either magnitude is zero
    if magnitude_a == 0.0 or magnitude_b == 0.0:
        raise ValueError("Vector magnitude cannot be zero.")

    # TODO 8:
    # Calculate cosine similarity
    similarity = dot_product / (magnitude_a * magnitude_b)

    if decimals is None:
        return similarity
    return round(similarity, decimals)


if __name__ == "__main__":
    vector_a = [1, 2, 3]
    vector_b = [2, 3, 4]

    score = calculate_cosine_similarity(
        vector_a,
        vector_b
    )

    print(f"Cosine similarity: {score:.4f}")
