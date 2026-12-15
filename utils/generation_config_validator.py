from __future__ import annotations

import json
import math

def _validate_finite_number(value, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{name}' must be an int or float, not a boolean or non-numeric type.")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"'{name}' must be a finite numeric value.")

def _validate_strict_int(value, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"'{name}' must be an integer, not a boolean or float.")

def validate_generation_config(config: dict) -> dict:
    # Requirement A — Root & mandatory field validation
    if not isinstance(config, dict):
        raise ValueError("config must be a dictionary.")

    required_fields = {"temperature", "top_p", "top_k", "max_tokens", "seed"}
    if not required_fields.issubset(config.keys()):
        missing = sorted(required_fields - set(config.keys()))
        raise ValueError(f"Missing mandatory configuration field(s): {', '.join(missing)}.")

    temperature = config["temperature"]
    top_p = config["top_p"]
    top_k = config["top_k"]
    max_tokens = config["max_tokens"]
    seed = config["seed"]

    # Validate parameter types (reject bool, str, float for ints, NaN, inf)
    _validate_finite_number(temperature, "temperature")
    _validate_finite_number(top_p, "top_p")
    _validate_strict_int(top_k, "top_k")
    _validate_strict_int(max_tokens, "max_tokens")

    if seed is not None:
        _validate_strict_int(seed, "seed")

    # Requirement B — Independent parameter range gates (exact arbitrary-precision integer comparisons)
    temperature_passed = 0 <= temperature <= 2
    top_p_passed = 0 < top_p <= 1
    top_k_passed = 1 <= top_k <= 100
    max_tokens_passed = 1 <= max_tokens <= 4096
    seed_passed = True if seed is None else (0 <= seed <= 4294967295)

    # Collect every range violation independently in exact specification order
    failure_reasons = []
    if not temperature_passed:
        failure_reasons.append("Temperature is outside the supported range.")
    if not top_p_passed:
        failure_reasons.append("Top-p is outside the supported range.")
    if not top_k_passed:
        failure_reasons.append("Top-k is outside the supported range.")
    if not max_tokens_passed:
        failure_reasons.append("Max tokens is outside the supported range.")
    if not seed_passed:
        failure_reasons.append("Seed is outside the supported range.")

    # Requirement C — Final acceptance
    passed = (
        temperature_passed
        and top_p_passed
        and top_k_passed
        and max_tokens_passed
        and seed_passed
    )

    reason = (
        "Generation configuration validation passed."
        if passed
        else "Generation configuration validation failed."
    )

    # Requirement D — Exact response structure (input dict untouched)
    return {
        "metric": "generation_config_validation",
        "passed": passed,
        "gates": {
            "temperature_passed": temperature_passed,
            "top_p_passed": top_p_passed,
            "top_k_passed": top_k_passed,
            "max_tokens_passed": max_tokens_passed,
            "seed_passed": seed_passed,
        },
        "failure_reasons": failure_reasons,
        "reason": reason,
    }

if __name__ == "__main__":
    sample_config = {
        "temperature": 0.2,
        "top_p": 0.9,
        "top_k": 40,
        "max_tokens": 256,
        "seed": 42,
    }
    print(json.dumps(validate_generation_config(sample_config), indent=4))