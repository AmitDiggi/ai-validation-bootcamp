from __future__ import annotations

from decimal import Decimal
import math
from typing import Optional


def _scale_vector(vector: list[float]) -> list[float]:
    max_val = max(abs(x) for x in vector)
    if max_val == 0:
        raise ValueError("Zero vectors are not allowed; vector magnitude cannot be zero.")

    # Use Decimal for exact arbitrary-precision division so mixed huge int + float
    # (e.g., 1.0 / 10**400) never raises OverflowError.
    decimal_max = Decimal(str(max_val))
    return [float(Decimal(str(x)) / decimal_max) for x in vector]


def calculate_stable_cosine_similarity(
    vector_a: list[float],
    vector_b: list[float],
    decimals: Optional[int] = 4,
) -> float:
    # TODO 1: Validate vector types and dimensions
    if (
        not isinstance(vector_a, list)
        or not isinstance(vector_b, list)
        or not vector_a
        or not vector_b
    ):
        raise ValueError("Both vectors must be non-empty lists.")

    if len(vector_a) != len(vector_b):
        raise ValueError("Vectors must have equal dimensions.")

    # TODO 2: Validate decimals configuration
    if decimals is not None:
        if (
            isinstance(decimals, bool)
            or not isinstance(decimals, int)
            or not (0 <= decimals <= 15)
        ):
            raise ValueError("decimals must be None or an integer between 0 and 15 inclusive.")

    # TODO 3: Validate vector elements safely (avoid OverflowError on large ints)
    for element in vector_a + vector_b:
        if isinstance(element, bool) or not isinstance(element, (int, float)):
            raise ValueError("All vector elements must be integers or floats (not booleans).")
        if isinstance(element, float) and not math.isfinite(element):
            raise ValueError("All vector elements must be finite (NaN and infinity are not allowed).")

    # TODO 4 & 5: Detect zero vectors and scale each vector independently
    scaled_a = _scale_vector(vector_a)
    scaled_b = _scale_vector(vector_b)

    # TODO 6: Calculate dot product
    dot_product = sum(a * b for a, b in zip(scaled_a, scaled_b))

    # TODO 7: Calculate vector magnitudes
    magnitude_a = math.sqrt(sum(a * a for a in scaled_a))
    magnitude_b = math.sqrt(sum(b * b for b in scaled_b))

    # TODO 8: Calculate raw cosine similarity
    raw_similarity = dot_product / (magnitude_a * magnitude_b)

    # TODO 9: Ensure similarity remains in [-1, 1]
    clamped_similarity = max(-1.0, min(1.0, float(raw_similarity)))

    # TODO 10: Return raw or rounded similarity
    if decimals is None:
        return clamped_similarity

    return round(clamped_similarity, decimals)
