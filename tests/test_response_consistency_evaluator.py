import copy
from email.headerregistry import Group
from itertools import combinations
from sys import exc_info
from unittest.mock import Mock, patch

import pytest

from evaluators.response_consistency_evaluator import (
    ResponseConsistencyEvaluator,
)

@pytest.fixture
def embedding_client():
    return Mock(spec=["generate_embeddings"])

@pytest.fixture
def evaluator(embedding_client):
    return ResponseConsistencyEvaluator(embedding_client)

@pytest.fixture
def sample_responses():
    return [
        "Return within 30 days.",
        "You have 30 days to return.",
        "Returns are allowed within 90 days.",
    ]

# =========================================================================
# Group A — Mathematical correctness (TC01 - TC10)
# =========================================================================

def test_tc01_three_identical_vectors_all_gates_pass(
    evaluator, embedding_client, sample_responses
):
    embedding_client.generate_embeddings.return_value = [
        list((1, 0)),
        list((1, 0)),
        list((1, 0)),
    ]
    result = evaluator.evaluate(sample_responses)

    assert result["passed"] is True
    assert result["average_similarity"] == 1.0
    assert result["minimum_similarity"] == 1.0
    assert result["maximum_similarity"] == 1.0
    assert result["pairwise_pass_rate"] == 1.0
    assert result["gates"] == {
        "average_similarity_passed": True,
        "minimum_similarity_passed": True,
        "pairwise_pass_rate_passed": True,
    }

def test_tc02_mixed_vectors_average_0_7333_rate_0_3333(
    evaluator, embedding_client, sample_responses
):
    embedding_client.generate_embeddings.return_value = [
        list((1, 0)),
        list((1, 0)),
        list((3, 4)),
    ]
    result = evaluator.evaluate(sample_responses)

    assert result["passed"] is False
    assert result["pair_count"] == 3
    assert result["passed_pair_count"] == 1
    assert result["failed_pair_count"] == 2
    assert result["average_similarity"] == 0.7333
    assert result["minimum_similarity"] == 0.6
    assert result["maximum_similarity"] == 1.0
    assert result["pairwise_pass_rate"] == 0.3333

def test_tc03_orthogonal_vectors_similarity_zero_fail(evaluator, embedding_client):
    embedding_client.generate_embeddings.return_value = [list((1, 0)), list((0, 1))]
    result = evaluator.evaluate(["Resp A", "Resp B"])

    assert result["passed"] is False
    assert result["average_similarity"] == 0.0
    assert result["minimum_similarity"] == 0.0

def test_tc04_opposite_vectors_similarity_negative_one_fail(evaluator, embedding_client):
    embedding_client.generate_embeddings.return_value = [list((1, 0)), list((-1, 0))]
    result = evaluator.evaluate(["Resp A", "Resp B"])

    assert result["passed"] is False
    assert result["average_similarity"] == -1.0
    assert result["minimum_similarity"] == -1.0

def test_tc05_exact_0_80_similarity_pass(evaluator, embedding_client):
    embedding_client.generate_embeddings.return_value = [list((1, 0)), list((4, 3))]
    result = evaluator.evaluate(["Resp A", "Resp B"])

    assert result["passed"] is True
    assert result["average_similarity"] == 0.8
    assert result["minimum_similarity"] == 0.8

def test_tc06_scaled_identical_direction_similarity_one_pass(evaluator, embedding_client):
    embedding_client.generate_embeddings.return_value = [list((1, 0)), list((10, 0))]
    result = evaluator.evaluate(["Resp A", "Resp B"])

    assert result["passed"] is True
    assert result["average_similarity"] == 1.0

def test_tc07_two_vectors_exactly_one_pair(evaluator, embedding_client):
    embedding_client.generate_embeddings.return_value = [list((1, 0)), list((1, 0))]
    result = evaluator.evaluate(["Resp A", "Resp B"])

    assert result["response_count"] == 2
    assert result["pair_count"] == 1
    assert len(result["pairwise_results"]) == 1
    assert result["pairwise_results"][0]["response_index_a"] == 0
    assert result["pairwise_results"][0]["response_index_b"] == 1

@pytest.mark.parametrize(
    "n_responses, expected_pairs",
    [
        pytest.param(4, 6, id="TC08_four_identical_vectors_six_pairs"),
        pytest.param(5, 10, id="TC09_five_identical_vectors_ten_pairs"),
    ],
)
def test_tc08_tc09_unique_pair_counts_and_indexes(
    evaluator, embedding_client, n_responses, expected_pairs
):
    responses = [f"Response {i}" for i in range(n_responses)]
    embedding_client.generate_embeddings.return_value = [
        list((1, 0)) for _ in range(n_responses)
    ]

    result = evaluator.evaluate(responses)
    actual_pairs = [
        (item["response_index_a"], item["response_index_b"])
        for item in result["pairwise_results"]
    ]
    expected_index_pairs = list(combinations(range(n_responses), 2))

    assert result["pair_count"] == expected_pairs
    assert len(actual_pairs) == expected_pairs
    assert actual_pairs == expected_index_pairs
    assert len(set(actual_pairs)) == expected_pairs
    assert all(a < b for a, b in actual_pairs)

def test_tc10_duplicate_response_strings_accepted(evaluator, embedding_client):
    dup_responses = ["Return within 30 days.", "Return within 30 days."]
    embedding_client.generate_embeddings.return_value = [list((1, 0)), list((1, 0))]

    result = evaluator.evaluate(dup_responses)
    assert result["passed"] is True
    assert result["response_count"] == 2
    assert result["pair_count"] == 1

# =========================================================================
# Group B — Independent quality gates (TC11 - TC18)
# =========================================================================

@pytest.mark.parametrize(
    "pair_t, avg_t, min_t, rate_t, exp_avg, exp_min, exp_rate, exp_overall, exp_reasons",
    [
        pytest.param(
            0.8, 0.8, 0.5, 0.3,
            False, True, True, False,
            ["Average similarity is below the threshold."],
            id="TC11_only_average_fails",
        ),
        pytest.param(
            0.8, 0.7, 0.7, 0.3,
            True, False, True, False,
            ["Minimum similarity is below the threshold."],
            id="TC12_only_minimum_fails",
        ),
        pytest.param(
            0.8, 0.7, 0.5, 0.8,
            True, True, False, False,
            ["Pairwise pass rate is below the threshold."],
            id="TC13_only_rate_fails",
        ),
        pytest.param(
            0.8, 0.8, 0.7, 0.8,
            False, False, False, False,
            [
                "Average similarity is below the threshold.",
                "Minimum similarity is below the threshold.",
                "Pairwise pass rate is below the threshold.",
            ],
            id="TC14_all_three_gates_fail",
        ),
        pytest.param(
            0.8, 0.7, 0.5, 0.3,
            True, True, True, True,
            [],
            id="TC15_all_gates_pass_despite_failed_pairs",
        ),
        pytest.param(
            0.5, 0.7, 0.5, 1.0,
            True, True, True, True,
            [],
            id="TC16_lower_pair_threshold_100_percent_rate",
        ),
        pytest.param(
            0.8, 0.8, 0.7, 0.3,
            False, False, True, False,
            [
                "Average similarity is below the threshold.",
                "Minimum similarity is below the threshold.",
            ],
            id="TC17_average_and_minimum_fail",
        ),
        pytest.param(
            0.8, 0.7, 0.7, 0.8,
            True, False, False, False,
            [
                "Minimum similarity is below the threshold.",
                "Pairwise pass rate is below the threshold.",
            ],
            id="TC18_minimum_and_rate_fail",
        ),
    ],
)
def test_tc11_tc18_independent_quality_gates(
    evaluator,
    embedding_client,
    sample_responses,
    pair_t,
    avg_t,
    min_t,
    rate_t,
    exp_avg,
    exp_min,
    exp_rate,
    exp_overall,
    exp_reasons,
):
    embedding_client.generate_embeddings.return_value = [
        list((1, 0)),
        list((1, 0)),
        list((3, 4)),
    ]

    result = evaluator.evaluate(
        sample_responses,
        pair_threshold=pair_t,
        average_threshold=avg_t,
        minimum_threshold=min_t,
        pass_rate_threshold=rate_t,
    )

    assert result["gates"] == {
        "average_similarity_passed": exp_avg,
        "minimum_similarity_passed": exp_min,
        "pairwise_pass_rate_passed": exp_rate,
    }
    assert result["passed"] is exp_overall
    assert result["failure_reasons"] == exp_reasons

# =========================================================================
# Group C — Response and dependency validation (TC19 - TC27)
# =========================================================================

class _MissingMethodClient:
    pass

class _NonCallableClient:
    generate_embeddings = "not_a_callable"

@pytest.mark.parametrize(
    "bad_client",
    [
        pytest.param(None, id="TC19_client_is_none"),
        pytest.param(_MissingMethodClient(), id="TC20_missing_embedding_method"),
        pytest.param(_NonCallableClient(), id="TC21_embedding_method_not_callable"),
    ],
)
def test_tc19_tc21_invalid_dependency(bad_client):
    with pytest.raises(ValueError):
        ResponseConsistencyEvaluator(bad_client)

@pytest.mark.parametrize(
    "bad_responses",
    [
        pytest.param(("Resp A", "Resp B"), id="TC22_responses_as_tuple"),
        pytest.param([], id="TC23_empty_response_list"),
        pytest.param(["Only one response"], id="TC24_only_one_response"),
        pytest.param(["Valid response", ""], id="TC25_empty_string_response"),
        pytest.param(["Valid response", "   \t\n  "], id="TC26_whitespace_only_response"),
        pytest.param(["Valid response", 123], id="TC27_non_string_response"),
    ],
)
def test_tc22_tc27_invalid_responses_do_not_call_client(
    evaluator, embedding_client, bad_responses
):
    with pytest.raises(ValueError):
        evaluator.evaluate(bad_responses)

    embedding_client.generate_embeddings.assert_not_called()


# =========================================================================


# Group D — Threshold validation (TC28 - TC37)


# =========================================================================

@pytest.mark.parametrize(
"threshold_kwargs",
[
pytest.param({"pair_threshold": True}, id="TC28_pair_threshold_bool"),
pytest.param({"average_threshold": "0.80"}, id="TC29_average_threshold_string"),
pytest.param({"minimum_threshold": -0.01}, id="TC30_minimum_threshold_negative"),
pytest.param({"pass_rate_threshold": 1.01}, id="TC31_pass_rate_threshold_above_1"),
pytest.param({"pair_threshold": float("nan")}, id="TC32_threshold_nan"),
pytest.param({"average_threshold": float("inf")}, id="TC33_threshold_pos_inf"),
pytest.param({"minimum_threshold": float("-inf")}, id="TC34_threshold_neg_inf"),
pytest.param({"pass_rate_threshold": 10**400}, id="TC35_threshold_huge_int"),
],
)
def test_tc28_tc35_invalid_thresholds_do_not_call_client(
evaluator, embedding_client, sample_responses, threshold_kwargs
):
    with pytest.raises(ValueError):
        evaluator.evaluate(sample_responses, **threshold_kwargs)
    embedding_client.generate_embeddings.assert_not_called()

def test_tc36_all_thresholds_zero_accepted(
evaluator, embedding_client, sample_responses
):
    embedding_client.generate_embeddings.return_value = [
        list((1, 0)),
        list((1, 0)),
        list((1, 0)),
    ]
    result = evaluator.evaluate(
    sample_responses,
    pair_threshold=0,
    average_threshold=0,
    minimum_threshold=0,
    pass_rate_threshold=0,
    )
    assert result["passed"] is True
def test_tc37_all_thresholds_one_identical_vectors_pass(
evaluator, embedding_client, sample_responses
):
    embedding_client.generate_embeddings.return_value = [
        list((1, 0)),
        list((1, 0)),
        list((1, 0)),
    ]
    result = evaluator.evaluate(
    sample_responses,
    pair_threshold=1,
    average_threshold=1,
    minimum_threshold=1,
    pass_rate_threshold=1,
    )
    assert result["passed"] is True

# =========================================================================
# Group E — Embedding validation and exception handling (TC38 - TC47)
# =========================================================================

@pytest.mark.parametrize(
"bad_embeddings",
[
pytest.param(None, id="TC38_embedding_output_none"),
pytest.param((list((1, 0)), list((1, 0)), list((1, 0))), id="TC39_embedding_output_tuple"),
pytest.param([list((1, 0)), list((1, 0))], id="TC40_fewer_embeddings_than_responses"),
pytest.param(
[list((1, 0)), list((1, 0)), list((1, 0)), list((1, 0))],
id="TC41_more_embeddings_than_responses",
),
pytest.param([list((1, 0)), list((0, 0)), list((1, 0))], id="TC42_zero_vector"),
pytest.param([list((1, 0)), list((1, 0, 0)), list((1, 0))], id="TC43_mismatched_dimensions"),
pytest.param([list((True, 0)), list((1, 0)), list((1, 0))], id="TC44_vector_contains_bool"),
pytest.param(
[list((float("nan"), 0)), list((1, 0)), list((1, 0))],
id="TC45_vector_contains_nan",
),
],
)
def test_tc38_tc45_invalid_embeddings_raise_value_error(
evaluator, embedding_client, sample_responses, bad_embeddings
):
    embedding_client.generate_embeddings.return_value = bad_embeddings
    with pytest.raises(ValueError):
        evaluator.evaluate(sample_responses)
@pytest.mark.parametrize(
"client_exc",
[
pytest.param(TimeoutError("Embedding service timeout"), id="TC46_timeout_error_propagates"),
pytest.param(
ConnectionError("Embedding service unreachable"),
id="TC47_connection_error_propagates",
),
],
)
def test_tc46_tc47_client_exceptions_propagate_by_identity(
evaluator, embedding_client, sample_responses, client_exc
):
    embedding_client.generate_embeddings.side_effect = client_exc
    with pytest.raises(type(client_exc)) as exc_info:
        evaluator.evaluate(sample_responses)
        assert exc_info.value is client_exc

# =========================================================================
# Group F — Integration, precision and contract (TC48 - TC57)
# =========================================================================

def test_tc48_batch_embedding_generation_single_call(
evaluator, embedding_client, sample_responses
):
    embedding_client.generate_embeddings.return_value = [
        list((1, 0)),
        list((1, 0)),
        list((1, 0)),
    ]
    evaluator.evaluate(sample_responses)
    embedding_client.generate_embeddings.assert_called_once_with(sample_responses)
def test_tc49_input_immutability(evaluator, embedding_client, sample_responses):
    snapshot = copy.deepcopy(sample_responses)
    embedding_client.generate_embeddings.return_value = [
    list((1, 0)),
    list((1, 0)),
    list((3, 4)),
    ]
    evaluator.evaluate(sample_responses)
    assert sample_responses == snapshot
def test_tc50_embedding_client_mutates_received_list_original_protected(
evaluator, embedding_client, sample_responses
):
    snapshot = copy.deepcopy(sample_responses)
def mutating_encode(texts):
    texts.clear()
    texts.append("MUTATED")
    return [list((1, 0)), list((1, 0)), list((1, 0))]
    embedding_client.generate_embeddings.side_effect = mutating_encode
    result = evaluator.evaluate(sample_responses)
    assert sample_responses == snapshot
    assert result["response_count"] == 3
def test_tc51_exact_successful_response_contract(
evaluator, embedding_client, sample_responses
):
    embedding_client.generate_embeddings.return_value = [
list((1.0, 0.0)),
list((1.0, 0.0)),
list((1.0, 0.0)),
]
    result = evaluator.evaluate(sample_responses)
    expected_contract = {
    "metric": "response_consistency",
    "passed": True,
    "response_count": 3,
    "pair_count": 3,
    "passed_pair_count": 3,
    "failed_pair_count": 0,
    "average_similarity": 1.0,
    "minimum_similarity": 1.0,
    "maximum_similarity": 1.0,
    "pairwise_pass_rate": 1.0,
    "thresholds": {
    "pair_threshold": 0.8,
    "average_threshold": 0.8,
    "minimum_threshold": 0.6,
    "pass_rate_threshold": 0.8,
    },
    "gates": {
    "average_similarity_passed": True,
    "minimum_similarity_passed": True,
    "pairwise_pass_rate_passed": True,
    },
    "pairwise_results": [
    {
    "response_index_a": 0,
    "response_index_b": 1,
    "response_a": "Return within 30 days.",
    "response_b": "You have 30 days to return.",
    "similarity": 1.0,
    "passed": True,
    },
    {
    "response_index_a": 0,
    "response_index_b": 2,
    "response_a": "Return within 30 days.",
    "response_b": "Returns are allowed within 90 days.",
    "similarity": 1.0,
    "passed": True,
    },
    {
    "response_index_a": 1,
    "response_index_b": 2,
    "response_a": "You have 30 days to return.",
    "response_b": "Returns are allowed within 90 days.",
    "similarity": 1.0,
    "passed": True,
    },
    ],
    "failure_reasons": [],
    "reason": "Response consistency validation passed.",
    }
    assert result == expected_contract
def test_tc52_exact_failed_response_contract(
evaluator, embedding_client, sample_responses
):
    embedding_client.generate_embeddings.return_value = [
list((1.0, 0.0)),
list((1.0, 0.0)),
list((3.0, 4.0)),
]
    result = evaluator.evaluate(sample_responses)
    expected_contract = {
    "metric": "response_consistency",
    "passed": False,
    "response_count": 3,
    "pair_count": 3,
    "passed_pair_count": 1,
    "failed_pair_count": 2,
    "average_similarity": 0.7333,
    "minimum_similarity": 0.6,
    "maximum_similarity": 1.0,
    "pairwise_pass_rate": 0.3333,
    "thresholds": {
    "pair_threshold": 0.8,
    "average_threshold": 0.8,
    "minimum_threshold": 0.6,
    "pass_rate_threshold": 0.8,
    },
    "gates": {
    "average_similarity_passed": False,
    "minimum_similarity_passed": True,
    "pairwise_pass_rate_passed": False,
    },
    "pairwise_results": [
    {
    "response_index_a": 0,
    "response_index_b": 1,
    "response_a": "Return within 30 days.",
    "response_b": "You have 30 days to return.",
    "similarity": 1.0,
    "passed": True,
    },
    {
    "response_index_a": 0,
    "response_index_b": 2,
    "response_a": "Return within 30 days.",
    "response_b": "Returns are allowed within 90 days.",
    "similarity": 0.6,
    "passed": False,
    },
    {
    "response_index_a": 1,
    "response_index_b": 2,
    "response_a": "You have 30 days to return.",
    "response_b": "Returns are allowed within 90 days.",
    "similarity": 0.6,
    "passed": False,
    },
    ],
    "failure_reasons": [
    "Average similarity is below the threshold.",
    "Pairwise pass rate is below the threshold.",
    ],
    "reason": "Response consistency validation failed.",
    }
    assert result == expected_contract
def test_tc53_raw_pair_score_below_threshold_but_rounded_equal(
evaluator, embedding_client
):
    embedding_client.generate_embeddings.return_value = [list((1.0, 0.0)), list((1.0, 0.0))]
    with patch(
    "evaluators.response_consistency_evaluator.calculate_stable_cosine_similarity",
    return_value=0.79996,
    ):
        result = evaluator.evaluate(
    ["A", "B"],
    pair_threshold=0.80,
    average_threshold=0.50,
    minimum_threshold=0.50,
    pass_rate_threshold=1.0,
    )
    assert result["pairwise_results"][0]["similarity"] == 0.8
    assert result["pairwise_results"][0]["passed"] is False
    assert result["passed_pair_count"] == 0
    assert result["gates"]["pairwise_pass_rate_passed"] is False
    assert result["passed"] is False
def test_tc54_raw_average_below_threshold_but_rounded_equal(
evaluator, embedding_client
):
    embedding_client.generate_embeddings.return_value = [list((1.0, 0.0)), list((1.0, 0.0))]
    with patch(
    "evaluators.response_consistency_evaluator.calculate_stable_cosine_similarity",
    return_value=0.79996,
    ):
        result = evaluator.evaluate(
    ["A", "B"],
    pair_threshold=0.50,
    average_threshold=0.80,
    minimum_threshold=0.50,
    pass_rate_threshold=0.50,
    )
    assert result["average_similarity"] == 0.8
    assert result["gates"]["average_similarity_passed"] is False
    assert result["passed"] is False
    assert result["failure_reasons"] == ["Average similarity is below the threshold."]
def test_tc55_raw_minimum_below_threshold_but_rounded_equal(
evaluator, embedding_client
):
    embedding_client.generate_embeddings.return_value = [list((1.0, 0.0)), list((1.0, 0.0))]
    with patch(
    "evaluators.response_consistency_evaluator.calculate_stable_cosine_similarity",
    return_value=0.59996,
    ):
        result = evaluator.evaluate(
    ["A", "B"],
    pair_threshold=0.50,
    average_threshold=0.50,
    minimum_threshold=0.60,
    pass_rate_threshold=0.50,
    )
    assert result["minimum_similarity"] == 0.6
    assert result["gates"]["minimum_similarity_passed"] is False
    assert result["passed"] is False
    assert result["failure_reasons"] == ["Minimum similarity is below the threshold."]
def test_tc56_raw_pass_rate_below_threshold_but_rounded_equal(
evaluator, embedding_client, sample_responses
):
# 1 of 3 pairs passes -> raw_pairwise_pass_rate = 1/3 = 0.333333...,
# which rounds to 0.3333, matching round(0.33334, 4) = 0.3333, but raw < 0.33334
    embedding_client.generate_embeddings.return_value = [
list((1.0, 0.0)),
list((1.0, 0.0)),
list((3.0, 4.0)),
]
    result = evaluator.evaluate(
    sample_responses,
    pair_threshold=0.80,
    average_threshold=0.50,
    minimum_threshold=0.50,
    pass_rate_threshold=0.33334,
    )
    assert result["pairwise_pass_rate"] == 0.3333
    assert result["gates"]["pairwise_pass_rate_passed"] is False
    assert result["passed"] is False
    assert result["failure_reasons"] == ["Pairwise pass rate is below the threshold."]
def test_tc57_reorder_responses_and_embeddings_aggregate_metrics_unchanged(
evaluator, embedding_client
):
    responses_1 = ["R1", "R2", "R3"]
    vectors_1 = [list((1.0, 0.0)), list((0.8, 0.6)), list((3.0, 4.0))]
    embedding_client.generate_embeddings.return_value = vectors_1
    res_1 = evaluator.evaluate(responses_1)
    responses_2 = ["R3", "R1", "R2"]
    vectors_2 = [list((3.0, 4.0)), list((1.0, 0.0)), list((0.8, 0.6))]
    embedding_client.generate_embeddings.return_value = vectors_2
    res_2 = evaluator.evaluate(responses_2)
    assert res_2["average_similarity"] == pytest.approx(res_1["average_similarity"])
    assert res_2["minimum_similarity"] == pytest.approx(res_1["minimum_similarity"])
    assert res_2["maximum_similarity"] == pytest.approx(res_1["maximum_similarity"])
    assert res_2["pairwise_pass_rate"] == pytest.approx(res_1["pairwise_pass_rate"])
    assert res_2["passed"] is res_1["passed"]