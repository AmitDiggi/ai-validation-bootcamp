import copy
import pytest

from evaluators.stable_cosine_similarity import calculate_stable_cosine_similarity


# =========================================================
# Part A: Mathematical and numerical scenarios (TC01 - TC16)
# =========================================================

@pytest.mark.parametrize(
    "vec_a, vec_b, decimals, expected",
    [
        pytest.param(list((1, 2, 3)), list((2, 3, 4)), 4, 0.9926, id="TC01_ordinary_vectors"),
        pytest.param(list((1, 2, 3)), list((1, 2, 3)), 4, 1.0, id="TC02_identical_vectors"),
        pytest.param(list((1, 2)), list((3, 6)), 4, 1.0, id="TC03_scaled_vectors"),
        pytest.param(list((1, 0)), list((0, 1)), 4, 0.0, id="TC04_orthogonal_vectors"),
        pytest.param(list((1, 2)), list((-1, -2)), 4, -1.0, id="TC05_opposite_vectors"),
        pytest.param(list((1, 0)), list((1, 1)), 4, 0.7071, id="TC06_45_degree_vectors"),
        pytest.param(list((1, 0, -1)), list((-1, 1, 0)), 4, -0.5, id="TC07_negative_similarity"),
        pytest.param(list((1e200, 1e200)), list((1e200, 1e200)), 4, 1.0, id="TC08_large_vectors"),
        pytest.param(list((1e-200, 1e-200)), list((1e-200, 1e-200)), 4, 1.0, id="TC09_small_vectors"),
        pytest.param(list((3e200, 4e200)), list((3e-200, 4e-200)), 4, 1.0, id="TC10_different_scales"),
        pytest.param(list((1e200, 0)), list((0, 1e200)), 4, 0.0, id="TC11_large_orthogonal"),
        pytest.param(list((1e-200, 0)), list((-1e-200, 0)), 4, -1.0, id="TC12_small_opposite"),
        pytest.param(list((3,)), list((-5,)), 4, -1.0, id="TC13_1d_opposite"),
        pytest.param(list((1, 2, 3)), list((2, 3, 4)), 2, 0.99, id="TC14_decimals_2"),
        pytest.param(list((1, 0)), list((1, 1)), 0, 1.0, id="TC16_decimals_0"),
        pytest.param(
            list((10**400, 1.0)),
            list((1, 0)),
            4,
          1.0,
            id="TC37_huge_int_first_mixed_float",
        ),
        pytest.param(
            list((1.0, 10**400)),
            list((0, 1)),
            4,
            1.0,
            id="TC38_huge_int_second_mixed_float",
        ),
        pytest.param(
            list((-10**400, 1.0)),
            list((1, 0)),
            4,
            -1.0,
            id="TC39_negative_huge_int_mixed_float",
        ),
        pytest.param(
            list((10**400, 10**400)),
            list((10**400, 10**400)),
            4,
            1.0,
            id="TC40_identical_huge_int_vectors",
        ),
        pytest.param(
            list((1e308, 1e308)),
            list((1e308, 1e308)),
            4,
            1.0,
            id="TC41_max_float_boundary_1e308",
        ),
        pytest.param(
            list((5e-324, 5e-324)),
            list((5e-324, 5e-324)),
            4,
            1.0,
            id="TC42_min_subnormal_float_5e_minus_324",
        ),
        pytest.param(
            list((1, 2, 3)),
            list((2, 3, 4)),
            15,
            0.99258333397093,
            id="TC43_decimals_15_precision",
        ),
    ],
)
def test_mathematical_and_numerical_scenarios(vec_a, vec_b, decimals, expected):
    result = calculate_and_print_similarity(vec_a, vec_b, decimals=decimals)
    assert isinstance(result, float)
    assert result == pytest.approx(expected)


def calculate_and_print_similarity(*args, **kwargs):
    result = calculate_stable_cosine_similarity(*args, **kwargs)
    print(f"Cosine similarity: {result}")
    return result


def test_tc15_unrounded_decimals_none():
    result = calculate_and_print_similarity(list((1, 2, 3)), list((2, 3, 4)), decimals=None)
    assert isinstance(result, float)
    assert result == pytest.approx(0.9925833339709303)


def test_tc27_extremely_large_integer_elements():
    result = calculate_and_print_similarity(
        list((10**400, 10**400)),
        list((10**400, 10**400)),
    )
    assert result == pytest.approx(1.0)

def test_tc27b_mixed_huge_integer_and_float():
    vector_a = list((10**400, 1.0))
    vector_b = list((1, 0))
    result = calculate_stable_cosine_similarity(vector_a, vector_b)
    assert result == pytest.approx(1.0)



# ==================================================
# Part B: Negative validation scenarios (TC17 - TC31)
# ==================================================

@pytest.mark.parametrize(
    "vec_a, vec_b, decimals",
    [
        pytest.param([], list((1, 2)), 4, id="TC17a_empty_vector_a"),
        pytest.param(list((1, 2)), [], 4, id="TC17b_empty_vector_b"),
        pytest.param(None, list((1, 2)), 4, id="TC18a_none_vector_a"),
        pytest.param(list((1, 2)), None, 4, id="TC18b_none_vector_b"),
        pytest.param((1, 2), list((1, 2)), 4, id="TC19a_tuple_vector_a"),
        pytest.param(list((1, 2)), (1, 2), 4, id="TC19b_tuple_vector_b"),
        pytest.param(list((1, 2)), list((1, 2, 3)), 4, id="TC20_different_dimensions"),
        pytest.param(list((0, 0)), list((1, 2)), 4, id="TC21_zero_vector_a"),
        pytest.param(list((1, 2)), list((0.0, 0.0)), 4, id="TC22_zero_vector_b"),
        pytest.param(list((1, "2")), list((1, 2)), 4, id="TC23_string_element"),
        pytest.param(list((True, 2)), list((1, 2)), 4, id="TC24_boolean_element"),
        pytest.param(list((float("nan"), 2)), list((1, 2)), 4, id="TC25_nan_element"),
        pytest.param(list((float("inf"), 2)), list((1, 2)), 4, id="TC26a_pos_inf_element"),
        pytest.param(list((float("-inf"), 2)), list((1, 2)), 4, id="TC26b_neg_inf_element"),
        pytest.param(list((1, 2)), list((2, 3)), -1, id="TC28_negative_decimals"),
        pytest.param(list((1, 2)), list((2, 3)), 16, id="TC29_decimals_above_15"),
        pytest.param(list((1, 2)), list((2, 3)), True, id="TC30_boolean_decimals"),
        pytest.param(list((1, 2)), list((2, 3)), "4", id="TC31a_string_decimals"),
        pytest.param(list((1, 2)), list((2, 3)), 2.5, id="TC31b_float_decimals"),
    ],
)
def test_negative_validation_scenarios(vec_a, vec_b, decimals):
    with pytest.raises(ValueError):
        calculate_stable_cosine_similarity(vec_a, vec_b, decimals=decimals)


# =========================================================
# Part C: Property-based & metamorphic scenarios (TC32 - TC36)
# =========================================================

def test_tc32_symmetry():
    vec_a = list((1.5, -2.3, 4.7))
    vec_b = list((-0.8, 3.1, 2.2))
    sim_ab = calculate_and_print_similarity(vec_a, vec_b, decimals=None)
    sim_ba = calculate_and_print_similarity(vec_b, vec_a, decimals=None)
    assert sim_ab == pytest.approx(sim_ba)


def test_tc33_positive_scaling_invariance():
    vec_a = list((1.5, -2.3, 4.7))
    vec_b = list((-0.8, 3.1, 2.2))
    base = calculate_and_print_similarity(vec_a, vec_b, decimals=None)
    scaled_a = [x * 1e150 for x in vec_a]
    scaled_b = [y * 1e-150 for y in vec_b]
    scaled_a_score = calculate_and_print_similarity(scaled_a, vec_b, decimals=None)
    scaled_b_score = calculate_and_print_similarity(vec_a, scaled_b, decimals=None)
    assert scaled_a_score == pytest.approx(base)
    assert scaled_b_score == pytest.approx(base)


def test_tc34_direction_reversal():
    vec_a = list((1.5, -2.3, 4.7))
    vec_b = list((-0.8, 3.1, 2.2))
    base = calculate_and_print_similarity(vec_a, vec_b, decimals=None)
    neg_b = [-y for y in vec_b]
    reversed_score = calculate_and_print_similarity(vec_a, neg_b, decimals=None)
    assert reversed_score == pytest.approx(-base)


def test_tc35_similarity_bounds():
    for vec_a, vec_b in [
        (list((1e200, 1e200, 1e200)), list((1e200, 1e200, 1e200))),
        (list((-1e200, -1e200, -1e200)), list((1e200, 1e200, 1e200))),
        (list((3.14159, -2.71828)), list((1.41421, 1.73205))),
    ]:
        score = calculate_and_print_similarity(vec_a, vec_b, decimals=None)
        assert -1.0 <= score <= 1.0


def test_tc36_input_immutability():
    vec_a = list((1, 2, 3))
    vec_b = list((2, 3, 4))
    orig_a = copy.deepcopy(vec_a)
    orig_b = copy.deepcopy(vec_b)
    calculate_and_print_similarity(vec_a, vec_b)
    assert vec_a == orig_a
    assert vec_b == orig_b


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-s"]))
