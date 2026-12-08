from __future__ import annotations

import math

from evaluators.stable_cosine_similarity import (
    calculate_stable_cosine_similarity,
)


class SemanticEvaluator:

    def __init__(self, embedding_client):
        # TODO: Validate dependency via duck typing (must expose callable generate_embeddings)
        generate_fn = getattr(embedding_client, "generate_embeddings", None)
        if embedding_client is None or not callable(generate_fn):
            raise ValueError(
                "embedding_client must provide a callable generate_embeddings() method."
            )
        self.embedding_client = embedding_client

    def evaluate(
        self,
        expected_response: str,
        actual_response: str,
        threshold: float = 0.80,
    ) -> dict:
        # TODO 1: Validate expected and actual responses
        if not isinstance(expected_response, str) or not expected_response.strip():
            raise ValueError("expected_response must be a non-empty string.")
        if not isinstance(actual_response, str) or not actual_response.strip():
            raise ValueError("actual_response must be a non-empty string.")

        # TODO 2: Validate threshold safely (reject bool, str, NaN, inf, and huge ints like 10**400)
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("threshold must be a numeric value (int or float), not a boolean.")
        if isinstance(threshold, float) and not math.isfinite(threshold):
            raise ValueError("threshold must be a finite numeric value.")
        if not (0 <= threshold <= 1):
            raise ValueError("threshold must be between 0.0 and 1.0 inclusive.")

        # TODO 3: Generate embeddings in a single batch preserving original strings
        embeddings = self.embedding_client.generate_embeddings(
            [expected_response, actual_response]
        )

        # TODO 4: Validate embedding response structure
        if not isinstance(embeddings, list) or len(embeddings) != 2:
            raise ValueError(
                "embedding_client.generate_embeddings() must return a list containing exactly two vectors."
            )

        expected_embedding, actual_embedding = embeddings

        # TODO 5: Calculate raw stable cosine similarity
        raw_score = calculate_stable_cosine_similarity(
            expected_embedding,
            actual_embedding,
            decimals=None,
        )

        # TODO 6: Calculate rounded similarity
        score = round(raw_score, 4)

        # TODO 7: Apply acceptance threshold using unrounded raw_score
        passed = raw_score >= threshold
        reason = (
            "Semantic evaluation passed."
            if passed
            else "Semantic evaluation failed."
        )

        # TODO 8: Return structured report
        return {
            "metric": "semantic_similarity",
            "passed": passed,
            "score": score,
            "raw_score": raw_score,
            "threshold": float(threshold),
            "expected_response": expected_response,
            "actual_response": actual_response,
            "reason": reason,
        }
