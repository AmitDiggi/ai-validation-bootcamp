from __future__ import annotations

from itertools import combinations
import json
import math

from evaluators.stable_cosine_similarity import calculate_stable_cosine_similarity

def _validate_threshold(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{name}' must be a numeric value (int or float), not a boolean.")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"'{name}' must be a finite numeric value.")
    if not (0 <= value <= 1):
        raise ValueError(f"'{name}' must be between 0.0 and 1.0 inclusive.")
    return float(value)

class ResponseConsistencyEvaluator:

    def __init__(self, embedding_client):
        generate_fn = getattr(embedding_client, "generate_embeddings", None)
        if embedding_client is None or not callable(generate_fn):
            raise ValueError(
                "embedding_client must provide a callable generate_embeddings() method."
            )
        self.embedding_client = embedding_client

    def evaluate(
        self,
        responses: list[str],
        pair_threshold: float = 0.80,
        average_threshold: float = 0.80,
        minimum_threshold: float = 0.60,
        pass_rate_threshold: float = 0.80,
        include_raw_metrics: bool = False,
    ) -> dict:
        # Requirement B — Validate responses list without mutating it
        if not isinstance(include_raw_metrics, bool):
            raise ValueError("'include_raw_metrics' must be a boolean value.")
        if not isinstance(responses, list) or len(responses) < 2:
            raise ValueError("responses must be a list containing at least 2 non-empty strings.")
        for idx, resp in enumerate(responses):
            if not isinstance(resp, str) or not resp.strip():
                raise ValueError(f"Response at index {idx} must be a non-empty string.")

        # Requirement C — Validate all four thresholds before calling the embedding client
        pair_thresh = _validate_threshold(pair_threshold, "pair_threshold")
        avg_thresh = _validate_threshold(average_threshold, "average_threshold")
        min_thresh = _validate_threshold(minimum_threshold, "minimum_threshold")
        rate_thresh = _validate_threshold(pass_rate_threshold, "pass_rate_threshold")

        # Requirement D — Generate embeddings in a single batch (pass shallow copy to protect input)
        embeddings = self.embedding_client.generate_embeddings(list(responses))

        if not isinstance(embeddings, list) or len(embeddings) != len(responses):
            raise ValueError(
                "embedding_client.generate_embeddings() must return a list with one embedding per response."
            )

        # Requirement E — Calculate unique pairwise similarities using raw cosine scores
        raw_pair_scores: list[float] = []
        pairwise_results: list[dict] = []

        for i, j in combinations(range(len(responses)), 2):
            raw_sim = calculate_stable_cosine_similarity(
                embeddings[i],
                embeddings[j],
                decimals=None,
            )
            pair_passed = raw_sim >= pair_thresh
            raw_pair_scores.append(raw_sim)
            pairwise_results.append(
                {
                    "response_index_a": i,
                    "response_index_b": j,
                    "response_a": responses[i],
                    "response_b": responses[j],
                    "similarity": round(raw_sim, 4),
                    "passed": pair_passed,
                }
            )

        # Requirement F — Calculate consistency metrics from unrounded raw scores
        response_count = len(responses)
        pair_count = len(raw_pair_scores)
        passed_pair_count = sum(1 for item in pairwise_results if item["passed"])
        failed_pair_count = pair_count - passed_pair_count

        raw_average_similarity = sum(raw_pair_scores) / pair_count
        raw_minimum_similarity = min(raw_pair_scores)
        raw_maximum_similarity = max(raw_pair_scores)
        raw_pairwise_pass_rate = passed_pair_count / pair_count

        # Requirement G — Independent quality gates using raw values
        average_similarity_passed = raw_average_similarity >= avg_thresh
        minimum_similarity_passed = raw_minimum_similarity >= min_thresh
        pairwise_pass_rate_passed = raw_pairwise_pass_rate >= rate_thresh

        passed = (
            average_similarity_passed
            and minimum_similarity_passed
            and pairwise_pass_rate_passed
        )

        # Exact failure messages in required order
        failure_reasons = []
        if not average_similarity_passed:
            failure_reasons.append("Average similarity is below the threshold.")
        if not minimum_similarity_passed:
            failure_reasons.append("Minimum similarity is below the threshold.")
        if not pairwise_pass_rate_passed:
            failure_reasons.append("Pairwise pass rate is below the threshold.")

        reason = (
            "Response consistency validation passed."
            if passed
            else "Response consistency validation failed."
        )

        # Requirement H — Round only for reporting
        report = {
            "metric": "response_consistency",
            "passed": passed,
            "response_count": response_count,
            "pair_count": pair_count,
            "passed_pair_count": passed_pair_count,
            "failed_pair_count": failed_pair_count,
            "average_similarity": round(raw_average_similarity, 4),
            "minimum_similarity": round(raw_minimum_similarity, 4),
            "maximum_similarity": round(raw_maximum_similarity, 4),
            "pairwise_pass_rate": round(raw_pairwise_pass_rate, 4),
            "thresholds": {
                "pair_threshold": pair_thresh,
                "average_threshold": avg_thresh,
                "minimum_threshold": min_thresh,
                "pass_rate_threshold": rate_thresh,
            },
            "gates": {
                "average_similarity_passed": average_similarity_passed,
                "minimum_similarity_passed": minimum_similarity_passed,
                "pairwise_pass_rate_passed": pairwise_pass_rate_passed,
            },
            "pairwise_results": pairwise_results,
            "failure_reasons": failure_reasons,
            "reason": reason,
        }

        if include_raw_metrics:
            report["raw_metrics"] = {
                "average_similarity": raw_average_similarity,
                "minimum_similarity": raw_minimum_similarity,
                "maximum_similarity": raw_maximum_similarity,
                "pairwise_pass_rate": raw_pairwise_pass_rate,
            }

        return report

if __name__ == "__main__":
    class MockEmbeddingClient:
        def __init__(self, vectors):
            self._vectors = vectors

        def generate_embeddings(self, texts):
            return self._vectors

    sample_responses = [
        "Return within 30 days.",
        "You have 30 days to return.",
        "Returns are allowed within 90 days.",
    ]

    # Sample output verification (TC02)
    evaluator = ResponseConsistencyEvaluator(
        MockEmbeddingClient([list((1.0, 0.0)), list((1.0, 0.0)), list((3.0, 4.0))])
    )
    print(json.dumps(evaluator.evaluate(sample_responses), indent=4))

    # Quick manual checks for TC01 - TC08
    tc01 = ResponseConsistencyEvaluator(
        MockEmbeddingClient([list((1, 0)), list((1, 0)), list((1, 0))])
    ).evaluate(sample_responses)
    assert tc01["passed"] is True

    tc03 = ResponseConsistencyEvaluator(
        MockEmbeddingClient([list((1, 0)), list((0, 1))])
    ).evaluate(["A", "B"])
    assert tc03["passed"] is False and tc03["minimum_similarity"] == 0.0

    tc04 = ResponseConsistencyEvaluator(
        MockEmbeddingClient([list((1, 0)), list((-1, 0))])
    ).evaluate(["A", "B"])
    assert tc04["passed"] is False and tc04["minimum_similarity"] == -1.0

    tc05 = ResponseConsistencyEvaluator(
        MockEmbeddingClient([list((1, 0)), list((4, 3))])
    ).evaluate(["A", "B"])
    assert tc05["passed"] is True and tc05["average_similarity"] == 0.8

    for label, fn in [
        ("TC06 (zero vector)", lambda: ResponseConsistencyEvaluator(MockEmbeddingClient([list((1, 0)), list((0, 0))])).evaluate(["A", "B"])),
        ("TC07 (one response)", lambda: ResponseConsistencyEvaluator(MockEmbeddingClient([list((1, 0))])).evaluate(["A"])),
        ("TC08 (bool threshold)", lambda: ResponseConsistencyEvaluator(MockEmbeddingClient([list((1, 0)), list((1, 0))])).evaluate(["A", "B"], pair_threshold=True)),
    ]:
        try:
            fn()
            raise AssertionError(f"{label} did not raise ValueError!")
        except ValueError as err:
            print(f"{label} -> ValueError: {err}")
