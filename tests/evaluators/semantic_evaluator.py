import math
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from clients.cosine_similarity import calculate_cosine_similarity
from clients.embedding_client import EmbeddingClient


class SemanticEvaluator:

    def __init__(
        self,
        embedding_client: EmbeddingClient
    ):
        # TODO 1:
        # Store the injected embedding client
        if embedding_client is None:
            raise ValueError("embedding_client must not be None.")
        self.embedding_client = embedding_client

    def evaluate(
        self,
        expected_response: str,
        actual_response: str,
        threshold: float = 0.80
    ) -> dict:

        # TODO 2:
        # Validate expected_response
        if not isinstance(expected_response, str) or not expected_response.strip():
            raise ValueError("expected_response must be a non-empty string.")

        # TODO 3:
        # Validate actual_response
        if not isinstance(actual_response, str) or not actual_response.strip():
            raise ValueError("actual_response must be a non-empty string.")

        # TODO 4:
        # Validate threshold type
        # Reject bool and non-numeric values
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("threshold must be a numeric value (int or float), not a boolean.")

        # TODO 5:
        # Validate threshold is finite
        # and between 0.0 and 1.0
        if not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
            raise ValueError("threshold must be a finite number between 0.0 and 1.0 inclusive.")

        # TODO 6:
        # Generate both embeddings in one batch
        embeddings = self.embedding_client.generate_embeddings(
            list((expected_response, actual_response))
        )
        expected_embedding, actual_embedding = embeddings

        # TODO 7:
        # Calculate raw cosine similarity
        # using decimals=None
        raw_score = calculate_cosine_similarity(
            expected_embedding,
            actual_embedding,
            decimals=None,
        )

        # TODO 8:
        # Round the score to 4 decimal places
        score = round(raw_score, 4)

        # TODO 9:
        # Determine PASS or FAIL using raw score
        passed = raw_score >= threshold

        # TODO 10:
        # Generate a meaningful reason
        if passed:
            reason = (
                f"Passed: Semantic similarity score {score:.4f} meets or exceeds "
                f"threshold {threshold:.4f}."
            )
        else:
            reason = (
                f"Failed: Semantic similarity score {score:.4f} is below "
                f"threshold {threshold:.4f}."
            )

        # TODO 11:
        # Return structured evaluation report
        return {
            "metric": "semantic_similarity",
            "passed": passed,
            "score": score,
            "raw_score": raw_score,
            "threshold": threshold,
            "expected_response": expected_response,
            "actual_response": actual_response,
            "reason": reason,
        }


if __name__ == "__main__":

    client = EmbeddingClient()

    evaluator = SemanticEvaluator(client)

    expected = "Customers can return products within 30 days of delivery."

    actual_responses = [
        "Customers can return products within 30 days of delivery.",
        "Customers may send items back within thirty days of receiving them.",
        "Customers cannot return products within 30 days of delivery.",
        "Customers can return products within 90 days of delivery.",
        "The weather is sunny today."
    ]

    # TODO 12:
    # Iterate through all actual responses
    for actual in actual_responses:
        # TODO 13:
        # Evaluate each response with threshold 0.80
        report = evaluator.evaluate(
            expected_response=expected,
            actual_response=actual,
            threshold=0.80,
        )

        # TODO 14:
        # Print each report using json.dumps()
        print(json.dumps(report, indent=4))
