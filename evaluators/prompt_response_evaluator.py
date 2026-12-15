from __future__ import annotations

import copy
import json
import math
from typing import Any

_ALLOWED_FIELD_TYPES: tuple[type, ...] = (str, int, float, bool, list, dict)
MAX_NESTING_DEPTH = 100


def _is_non_empty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_json_compatible_value(
    value: Any,
    path: str,
    depth: int = 0,
    active_containers: set[int] | None = None,
) -> None:
    """Verify JSON compatibility, reject cycles, and limit nested values."""
    if active_containers is None:
        active_containers = set()
    if depth > MAX_NESTING_DEPTH:
        raise ValueError(
            f"Expected value exceeds the maximum nesting depth of {MAX_NESTING_DEPTH}."
        )

    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Expected value at '{path}' must be finite.")
        return
    if isinstance(value, (list, dict)):
        container_id = id(value)
        if container_id in active_containers:
            raise ValueError(f"Circular reference detected at '{path}'.")
        active_containers.add(container_id)
        try:
            if isinstance(value, list):
                for idx, item in enumerate(value):
                    _validate_json_compatible_value(
                        item, f"{path}[{idx}]", depth + 1, active_containers
                    )
            else:
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise ValueError(
                            f"Invalid dictionary key at '{path}': keys must be strings."
                        )
                    _validate_json_compatible_value(
                        item, f"{path}.{key}", depth + 1, active_containers
                    )
        finally:
            active_containers.remove(container_id)
        return

    raise ValueError(f"Unsupported JSON type at '{path}': {type(value).__name__}.")


def _strict_values_equal(expected: Any, actual: Any) -> bool:
    """Recursively compare values with exact Python type equality (e.g. False != 0, 1 != 1.0)."""
    if type(expected) is not type(actual):
        return False

    if isinstance(expected, list):
        if len(expected) != len(actual):
            return False
        return all(_strict_values_equal(e, a) for e, a in zip(expected, actual))

    if isinstance(expected, dict):
        if set(expected.keys()) != set(actual.keys()):
            return False
        return all(_strict_values_equal(expected[k], actual[k]) for k in expected)

    return expected == actual


def _no_duplicate_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """JSON object_pairs_hook that rejects duplicate keys at every nesting level."""
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key detected: {key!r}")
        obj[key] = val
    return obj


def _reject_non_finite_constant(constant: str) -> Any:
    """JSON parse_constant hook that rejects NaN, Infinity, and -Infinity."""
    raise ValueError(f"Non-standard JSON constant is not allowed: {constant}")


def _exceeds_json_nesting_depth(response: str) -> bool:
    depth = 0
    in_string = False
    escaped = False

    for character in response:
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue

        if character == '"':
            in_string = True
        elif character in "[{":
            depth += 1
            if depth > MAX_NESTING_DEPTH:
                return True
        elif character in "]}":
            depth -= 1

    return False


def _validate_decoded_numbers_finite(value: Any) -> None:
    """Ensure large numbers such as 1e400 that overflow to float inf are rejected."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Non-finite float value is not allowed in JSON.")
    elif isinstance(value, list):
        for item in value:
            _validate_decoded_numbers_finite(item)
    elif isinstance(value, dict):
        for val in value.values():
            _validate_decoded_numbers_finite(val)


class PromptResponseEvaluator:
    """Deterministic evaluator for structured JSON LLM responses."""

    def _validate_inputs(
        self,
        response: str,
        required_fields: dict[str, type],
        required_phrases: list[str],
        forbidden_phrases: list[str],
        expected_values: dict[str, Any],
        allow_extra_fields: bool,
    ) -> None:
        """Validate all caller-provided configuration parameters without mutating them."""
        if not isinstance(response, str):
            raise ValueError("response must be a string.")

        if not isinstance(required_fields, dict) or not required_fields:
            raise ValueError("required_fields must be a non-empty dictionary.")

        for field_name, field_type in required_fields.items():
            if not _is_non_empty_string(field_name):
                raise ValueError(
                    "All keys in required_fields must be non-empty, non-whitespace strings."
                )
            if (
                not isinstance(field_type, type)
                or field_type not in _ALLOWED_FIELD_TYPES
            ):
                raise ValueError(
                    f"Unsupported type declared for required field '{field_name}': {field_type!r}."
                )

        if "answer" not in required_fields or required_fields["answer"] is not str:
            raise ValueError("required_fields must contain 'answer' with type str.")

        if not isinstance(required_phrases, list):
            raise ValueError("required_phrases must be a list of non-empty strings.")
        for phrase in required_phrases:
            if not _is_non_empty_string(phrase):
                raise ValueError(
                    "All items in required_phrases must be non-empty, non-whitespace strings."
                )

        if not isinstance(forbidden_phrases, list):
            raise ValueError("forbidden_phrases must be a list of non-empty strings.")
        for phrase in forbidden_phrases:
            if not _is_non_empty_string(phrase):
                raise ValueError(
                    "All items in forbidden_phrases must be non-empty, non-whitespace strings."
                )

        if not isinstance(expected_values, dict):
            raise ValueError("expected_values must be a dictionary.")

        for key, exp_val in expected_values.items():
            if key not in required_fields:
                raise ValueError(
                    f"Expected value key '{key}' is not declared in required_fields."
                )
            declared_type = required_fields[key]
            if type(exp_val) is not declared_type:
                raise ValueError(
                    f"Expected value for '{key}' must have exact type {declared_type.__name__}, "
                    f"got {type(exp_val).__name__}."
                )
            _validate_json_compatible_value(exp_val, key)

        if type(allow_extra_fields) is not bool:
            raise ValueError("allow_extra_fields must be a strict boolean.")

    def _normalize_phrases(
        self,
        required_phrases: list[str],
        forbidden_phrases: list[str],
    ) -> tuple[list[str], list[str]]:
        """Normalize phrases with strip().casefold(), deduplicate preserving order, and check conflicts."""
        norm_required: list[str] = []
        seen_required: set[str] = set()
        for phrase in required_phrases:
            normalized = phrase.strip().casefold()
            if normalized not in seen_required:
                seen_required.add(normalized)
                norm_required.append(normalized)

        norm_forbidden: list[str] = []
        seen_forbidden: set[str] = set()
        for phrase in forbidden_phrases:
            normalized = phrase.strip().casefold()
            if normalized not in seen_forbidden:
                seen_forbidden.add(normalized)
                norm_forbidden.append(normalized)

        conflicts = seen_required.intersection(seen_forbidden)
        if conflicts:
            raise ValueError(
                f"Conflicting phrases found in both required and forbidden lists: {sorted(conflicts)}"
            )

        return norm_required, norm_forbidden

    def _parse_json_response(self, response: str) -> tuple[bool, dict[str, Any] | None]:
        """Strictly parse response into a JSON object without duplicate keys or non-finite floats."""
        if not response or not response.strip():
            return False, None
        if _exceeds_json_nesting_depth(response):
            return False, None

        try:
            decoded = json.loads(
                response,
                object_pairs_hook=_no_duplicate_object_pairs_hook,
                parse_constant=_reject_non_finite_constant,
            )
            _validate_decoded_numbers_finite(decoded)
        except (ValueError, TypeError):
            return False, None

        if type(decoded) is not dict:
            return False, None

        return True, decoded

    def _validate_schema(
        self,
        parsed_response: dict[str, Any],
        required_fields: dict[str, type],
        allow_extra_fields: bool,
    ) -> tuple[bool, list[str], dict[str, dict[str, str]], list[str]]:
        """Validate required field presence, strict Python types, and extra fields."""
        missing_fields: list[str] = []
        invalid_field_types: dict[str, dict[str, str]] = {}

        for field_name, expected_type in required_fields.items():
            if field_name not in parsed_response:
                missing_fields.append(field_name)
            else:
                actual_val = parsed_response[field_name]
                if type(actual_val) is not expected_type:
                    invalid_field_types[field_name] = {
                        "expected": expected_type.__name__,
                        "actual": type(actual_val).__name__,
                    }

        extra_fields: list[str] = [
            key for key in parsed_response if key not in required_fields
        ]

        schema_passed = (
            not missing_fields
            and not invalid_field_types
            and (allow_extra_fields or not extra_fields)
        )
        return schema_passed, missing_fields, invalid_field_types, extra_fields

    def _evaluate_phrases(
        self,
        answer_text: str,
        norm_required: list[str],
        norm_forbidden: list[str],
    ) -> tuple[bool, bool, list[str], list[str], list[str]]:
        """Evaluate case-folded substring presence for required and forbidden phrases."""
        normalized_answer = answer_text.casefold()

        matched_required: list[str] = []
        missing_required: list[str] = []
        for phrase in norm_required:
            if phrase in normalized_answer:
                matched_required.append(phrase)
            else:
                missing_required.append(phrase)

        detected_forbidden: list[str] = [
            phrase for phrase in norm_forbidden if phrase in normalized_answer
        ]

        required_phrases_passed = not missing_required
        forbidden_phrases_passed = not detected_forbidden
        return (
            required_phrases_passed,
            forbidden_phrases_passed,
            matched_required,
            missing_required,
            detected_forbidden,
        )

    def _validate_expected_values(
        self,
        parsed_response: dict[str, Any],
        expected_values: dict[str, Any],
    ) -> tuple[bool, dict[str, dict[str, Any]]]:
        value_mismatches: dict[str, dict[str, Any]] = {}
        for field_name, expected_val in expected_values.items():
            if field_name not in parsed_response:
                value_mismatches[field_name] = {
                    "expected": copy.deepcopy(expected_val),
                    "actual": None,
                }
                continue

            actual_val = parsed_response[field_name]
            if not _strict_values_equal(expected_val, actual_val):
                value_mismatches[field_name] = {
                    "expected": copy.deepcopy(expected_val),
                    "actual": copy.deepcopy(actual_val),
                }

        expected_values_passed = not value_mismatches
        return expected_values_passed, value_mismatches

    def evaluate(
        self,
        response: str,
        required_fields: dict[str, type],
        required_phrases: list[str],
        forbidden_phrases: list[str],
        expected_values: dict,
        allow_extra_fields: bool = True,
    ) -> dict:
        self._validate_inputs(
            response=response,
            required_fields=required_fields,
            required_phrases=required_phrases,
            forbidden_phrases=forbidden_phrases,
            expected_values=expected_values,
            allow_extra_fields=allow_extra_fields,
        )
        norm_required, norm_forbidden = self._normalize_phrases(
            required_phrases=required_phrases,
            forbidden_phrases=forbidden_phrases,
        )
        json_format_passed, parsed_response = self._parse_json_response(response)
        if not json_format_passed or parsed_response is None:
            return {
                "metric": "prompt_response_evaluation",
                "passed": False,
                "parsed_response": None,
                "missing_fields": [],
                "invalid_field_types": {},
                "extra_fields": [],
                "matched_required_phrases": [],
                "missing_required_phrases": [],
                "detected_forbidden_phrases": [],
                "value_mismatches": {},
                "gates": {
                    "json_format_passed": False,
                    "schema_passed": None,
                    "required_phrases_passed": None,
                    "forbidden_phrases_passed": None,
                    "expected_values_passed": None,
                },
                "failure_reasons": ["Response is not a valid JSON object."],
                "reason": "Prompt response evaluation failed.",
            }

        schema_passed, missing_fields, invalid_field_types, extra_fields = (
            self._validate_schema(
                parsed_response=parsed_response,
                required_fields=required_fields,
                allow_extra_fields=allow_extra_fields,
            )
        )
        has_string_answer = (
            "answer" in parsed_response and type(parsed_response["answer"]) is str
        )
        if has_string_answer:
            (
                required_phrases_passed,
                forbidden_phrases_passed,
                matched_required_phrases,
                missing_required_phrases,
                detected_forbidden_phrases,
            ) = self._evaluate_phrases(
                answer_text=parsed_response["answer"],
                norm_required=norm_required,
                norm_forbidden=norm_forbidden,
            )
        else:
            required_phrases_passed = None
            forbidden_phrases_passed = None
            matched_required_phrases = []
            missing_required_phrases = []
            detected_forbidden_phrases = []

        expected_values_passed, value_mismatches = self._validate_expected_values(
            parsed_response=parsed_response,
            expected_values=expected_values,
        )
        gates = {
            "json_format_passed": True,
            "schema_passed": schema_passed,
            "required_phrases_passed": required_phrases_passed,
            "forbidden_phrases_passed": forbidden_phrases_passed,
            "expected_values_passed": expected_values_passed,
        }
        failure_reasons: list[str] = []
        if not schema_passed:
            failure_reasons.append("Response schema validation failed.")
        if required_phrases_passed is False:
            failure_reasons.append("Required phrases are missing from the answer.")
        if forbidden_phrases_passed is False:
            failure_reasons.append("Forbidden phrases are present in the answer.")
        if not expected_values_passed:
            failure_reasons.append("Expected field values do not match.")
        passed = all(gate is True for gate in gates.values())
        reason = (
            "Prompt response evaluation passed."
            if passed
            else "Prompt response evaluation failed."
        )
        return {
            "metric": "prompt_response_evaluation",
            "passed": passed,
            "parsed_response": copy.deepcopy(parsed_response),
            "missing_fields": missing_fields,
            "invalid_field_types": invalid_field_types,
            "extra_fields": extra_fields,
            "matched_required_phrases": matched_required_phrases,
            "missing_required_phrases": missing_required_phrases,
            "detected_forbidden_phrases": detected_forbidden_phrases,
            "value_mismatches": value_mismatches,
            "gates": gates,
            "failure_reasons": failure_reasons,
            "reason": reason,
        }
