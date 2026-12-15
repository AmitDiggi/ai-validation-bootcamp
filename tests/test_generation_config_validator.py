import copy
import pytest

from utils.generation_config_validator import (
    validate_generation_config,
)

@pytest.fixture
def valid_config():
    return {
        "temperature": 0.2,
        "top_p": 0.9,
        "top_k": 40,
        "max_tokens": 256,
        "seed": 42,
    }

# =========================================================================
# Part A–E: Valid & Boundary Pass Scenarios (TC01-TC03, TC06-TC07,
#           TC10-TC11, TC14-TC15, TC18-TC20, TC39)
# =========================================================================

@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="TC01_standard_valid_config"),
        pytest.param({"temperature": 0}, id="TC02_temperature_min_0"),
        pytest.param({"temperature": 2}, id="TC03_temperature_max_2"),
        pytest.param({"top_p": 0.0001}, id="TC06_top_p_min_positive"),
        pytest.param({"top_p": 1}, id="TC07_top_p_max_1"),
        pytest.param({"top_k": 1}, id="TC10_top_k_min_1"),
        pytest.param({"top_k": 100}, id="TC11_top_k_max_100"),
        pytest.param({"max_tokens": 1}, id="TC14_max_tokens_min_1"),
        pytest.param({"max_tokens": 4096}, id="TC15_max_tokens_max_4096"),
        pytest.param({"seed": None}, id="TC18_seed_none"),
        pytest.param({"seed": 0}, id="TC19_seed_min_0"),
        pytest.param({"seed": 4294967295}, id="TC20_seed_max_uint32"),
        pytest.param({"extra_unsupported_field": "ignored"}, id="TC39_additional_unsupported_field_ignored"),
    ],
)
def test_valid_boundary_configurations(valid_config, overrides):
    valid_config.update(overrides)
    result = validate_generation_config(valid_config)

    assert result == {
        "metric": "generation_config_validation",
        "passed": True,
        "gates": {
            "temperature_passed": True,
            "top_p_passed": True,
            "top_k_passed": True,
            "max_tokens_passed": True,
            "seed_passed": True,
        },
        "failure_reasons": [],
        "reason": "Generation configuration validation passed.",
    }

# =========================================================================
# Part A–E & Advanced: Single-Gate Out-of-Range Failures
# (TC04-TC05, TC08-TC09, TC12-TC13, TC16-TC17, TC21-TC22, TC35-TC36, TC43)
# =========================================================================

@pytest.mark.parametrize(
    "overrides, failed_gate, expected_message",
    [
        pytest.param(
            {"temperature": -0.1},
            "temperature_passed",
            "Temperature is outside the supported range.",
            id="TC04_temperature_below_min",
        ),
        pytest.param(
            {"temperature": 2.1},
            "temperature_passed",
            "Temperature is outside the supported range.",
            id="TC05_temperature_above_max",
        ),
        pytest.param(
            {"top_p": 0},
            "top_p_passed",
            "Top-p is outside the supported range.",
            id="TC08_top_p_zero",
        ),
        pytest.param(
            {"top_p": 1.01},
            "top_p_passed",
            "Top-p is outside the supported range.",
            id="TC09_top_p_above_max",
        ),
        pytest.param(
            {"top_k": 0},
            "top_k_passed",
            "Top-k is outside the supported range.",
            id="TC12_top_k_zero",
        ),
        pytest.param(
            {"top_k": 101},
            "top_k_passed",
            "Top-k is outside the supported range.",
            id="TC13_top_k_above_max",
        ),
        pytest.param(
            {"max_tokens": 0},
            "max_tokens_passed",
            "Max tokens is outside the supported range.",
            id="TC16_max_tokens_zero",
        ),
        pytest.param(
            {"max_tokens": 4097},
            "max_tokens_passed",
            "Max tokens is outside the supported range.",
            id="TC17_max_tokens_above_max",
        ),
        pytest.param(
            {"seed": -1},
            "seed_passed",
            "Seed is outside the supported range.",
            id="TC21_seed_negative",
        ),
        pytest.param(
            {"seed": 4294967296},
            "seed_passed",
            "Seed is outside the supported range.",
            id="TC22_seed_above_max_uint32",
        ),
        pytest.param(
            {"temperature": 10**400},
            "temperature_passed",
            "Temperature is outside the supported range.",
            id="TC35_temperature_huge_positive_int",
        ),
        pytest.param(
            {"top_p": -(10**400)},
            "top_p_passed",
            "Top-p is outside the supported range.",
            id="TC36_top_p_huge_negative_int",
        ),
        pytest.param(
            {"top_p": -0.1},
            "top_p_passed",
            "Top-p is outside the supported range.",
            id="TC43_top_p_negative_float",
        ),
    ],
)
def test_single_parameter_range_violations(
    valid_config,
    overrides,
    failed_gate,
    expected_message,
):
    valid_config.update(overrides)
    result = validate_generation_config(valid_config)

    expected_gates = {
        "temperature_passed": True,
        "top_p_passed": True,
        "top_k_passed": True,
        "max_tokens_passed": True,
        "seed_passed": True,
    }
    expected_gates[failed_gate] = False

    assert result["metric"] == "generation_config_validation"
    assert result["passed"] is False
    assert result["gates"] == expected_gates
    assert result["failure_reasons"] == [expected_message]
    assert result["reason"] == "Generation configuration validation failed."

# =========================================================================
# Part F: Simultaneous Failures, Contract & Immutability (TC23, TC33, TC34)
# =========================================================================

def test_tc23_all_five_parameters_outside_range():
    config = {
        "temperature": 2.1,
        "top_p": 0,
        "top_k": 101,
        "max_tokens": 4097,
        "seed": -1,
    }
    result = validate_generation_config(config)

    assert result["passed"] is False
    assert result["gates"] == {
        "temperature_passed": False,
        "top_p_passed": False,
        "top_k_passed": False,
        "max_tokens_passed": False,
        "seed_passed": False,
    }
    assert result["failure_reasons"] == [
        "Temperature is outside the supported range.",
        "Top-p is outside the supported range.",
        "Top-k is outside the supported range.",
        "Max tokens is outside the supported range.",
        "Seed is outside the supported range.",
    ]
    assert result["reason"] == "Generation configuration validation failed."

def test_tc33_input_immutability_pass_and_fail(valid_config):
    # 1. Passing configuration immutability
    passing_input = copy.deepcopy(valid_config)
    passing_snapshot = copy.deepcopy(passing_input)
    validate_generation_config(passing_input)
    assert passing_input == passing_snapshot

    # 2. Failing configuration immutability
    failing_input = {
        **copy.deepcopy(valid_config),
        "temperature": 2.5,
        "seed": -5,
    }
    failing_snapshot = copy.deepcopy(failing_input)
    validate_generation_config(failing_input)
    assert failing_input == failing_snapshot

def test_tc34_exact_response_contract():
    config = {
        "temperature": 0.2,
        "top_p": 0.9,
        "top_k": 40,
        "max_tokens": 256,
        "seed": 42,
    }
    expected_contract = {
        "metric": "generation_config_validation",
        "passed": True,
        "gates": {
            "temperature_passed": True,
            "top_p_passed": True,
            "top_k_passed": True,
            "max_tokens_passed": True,
            "seed_passed": True,
        },
        "failure_reasons": [],
        "reason": "Generation configuration validation passed.",
    }

    actual = validate_generation_config(config)
    assert set(actual.keys()) == set(expected_contract.keys())
    assert actual == expected_contract

# =========================================================================
# Part F & Advanced: Negative & Type Exception Validation
# (TC24-TC32, TC37-TC38, TC40-TC42)
# =========================================================================

@pytest.mark.parametrize(
    "mutator, expected_pattern",
    [
        pytest.param(
            lambda cfg: {k: v for k, v in cfg.items() if k != "seed"},
            "Missing mandatory configuration field",
            id="TC24_missing_mandatory_field",
        ),
        pytest.param(
            lambda cfg: [0.2, 0.9, 40, 256, 42],
            "config must be a dictionary",
            id="TC25_config_is_a_list",
        ),
        pytest.param(
            lambda cfg: {**cfg, "temperature": True},
            "temperature",
            id="TC26_temperature_boolean",
        ),
        pytest.param(
            lambda cfg: {**cfg, "top_p": "0.9"},
            "top_p",
            id="TC27_top_p_string",
        ),
        pytest.param(
            lambda cfg: {**cfg, "top_k": 40.5},
            "top_k",
            id="TC28_top_k_float",
        ),
        pytest.param(
            lambda cfg: {**cfg, "temperature": float("nan")},
            "temperature",
            id="TC29_temperature_nan",
        ),
        pytest.param(
            lambda cfg: {**cfg, "top_p": float("inf")},
            "top_p",
            id="TC30_top_p_pos_infinity",
        ),
        pytest.param(
            lambda cfg: {**cfg, "max_tokens": True},
            "max_tokens",
            id="TC31_max_tokens_boolean",
        ),
        pytest.param(
            lambda cfg: {**cfg, "seed": False},
            "seed",
            id="TC32_seed_boolean",
        ),
        pytest.param(
            lambda cfg: {**cfg, "temperature": float("-inf")},
            "temperature",
            id="TC37_temperature_neg_infinity",
        ),
        pytest.param(
            lambda cfg: {**cfg, "seed": 42.0},
            "seed",
            id="TC38_seed_float",
        ),
        pytest.param(
            lambda cfg: {**cfg, "top_p": True},
            "top_p",
            id="TC40_top_p_boolean",
        ),
        pytest.param(
            lambda cfg: {**cfg, "top_k": True},
            "top_k",
            id="TC41_top_k_boolean",
        ),
        pytest.param(
            lambda cfg: {**cfg, "max_tokens": 256.0},
            "max_tokens",
            id="TC42_max_tokens_float",
        ),
    ],
)
def test_negative_and_type_validation_exceptions(
        valid_config,
        mutator,
        expected_pattern,
    ):
        invalid_config = mutator(valid_config)
        with pytest.raises(ValueError, match=expected_pattern):
            validate_generation_config(invalid_config)