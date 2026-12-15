from __future__ import annotations

import re
from string import Formatter

_IDENTIFIER_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _is_valid_identifier(value: object) -> bool:
    """Return True if value is a string matching [A-Za-z_][A-Za-z0-9_]* strictly."""
    return isinstance(value, str) and _IDENTIFIER_PATTERN.fullmatch(value) is not None


def _validate_non_empty_string(value: object, field_name: str) -> str:
    """Ensure value is a non-empty, non-whitespace string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty, non-whitespace string.")
    return value


def _validate_inputs(
    template: str,
    required_placeholders: list[str],
    variables: dict[str, str],
) -> None:
    """Validate types, identifiers, and non-empty values for all inputs."""
    _validate_non_empty_string(template, "template")

    if not isinstance(required_placeholders, list):
        raise ValueError("required_placeholders must be a list of valid identifier strings.")

    seen_required: set[str] = set()
    for item in required_placeholders:
        if not _is_valid_identifier(item):
            raise ValueError(
                f"Invalid identifier in required_placeholders: {item!r}."
            )
        if item in seen_required:
            raise ValueError(
                f"Duplicate identifier in required_placeholders: {item!r}."
            )
        seen_required.add(item)

    if not isinstance(variables, dict):
        raise ValueError("variables must be a dictionary.")

    for key, val in variables.items():
        if not _is_valid_identifier(key):
            raise ValueError(f"Invalid variable key identifier: {key!r}.")
        _validate_non_empty_string(val, f"Variable value for '{key}'")


def _extract_placeholders(template: str) -> list[str]:
    """Extract unique identifier placeholders in first-occurrence order."""
    formatter = Formatter()
    try:
        parsed_parts = formatter.parse(template)
        placeholders: list[str] = []
        seen: set[str] = set()
        cursor = 0

        for literal_text, field_name, format_spec, conversion in parsed_parts:
            for ch in literal_text:
                cursor += 2 if ch in ("{", "}") else 1

            if field_name is None:
                continue

            if not field_name or not _is_valid_identifier(field_name):
                raise ValueError(
                    f"Unsupported placeholder syntax '{{{field_name}}}': "
                    "only valid identifier placeholders are supported."
                )

            if conversion is not None:
                raise ValueError(
                    f"Conversion flags are not supported in placeholder '{{{field_name}!{conversion}}}'."
                )
            if format_spec:
                raise ValueError(
                    f"Format specifications are not supported in placeholder '{{{field_name}:{format_spec}}}'."
                )

            expected_exact = f"{{{field_name}}}"
            if not template.startswith(expected_exact, cursor):
                raise ValueError(
                    f"Malformed or unsupported format specification in placeholder for '{field_name}'."
                )

            cursor += len(expected_exact)

            if field_name not in seen:
                seen.add(field_name)
                placeholders.append(field_name)
    except ValueError as exc:
        raise ValueError(f"Invalid placeholder syntax in template: {exc}") from exc

    return placeholders


def validate_prompt_template(
    template: str,
    required_placeholders: list[str],
    variables: dict[str, str],
) -> dict:
    """Validate a prompt template, required placeholders, and substitution variables."""
    _validate_inputs(template, required_placeholders, variables)

    placeholders = _extract_placeholders(template)
    placeholder_set = set(placeholders)

    missing_required_placeholders = [
        req for req in required_placeholders if req not in placeholder_set
    ]
    missing_variables = [
        ph for ph in placeholders if ph not in variables
    ]
    unused_variables = [
        key for key in variables if key not in placeholder_set
    ]

    required_placeholders_passed = not missing_required_placeholders
    variable_availability_passed = not missing_variables
    passed = required_placeholders_passed and variable_availability_passed

    failure_reasons: list[str] = []
    if not required_placeholders_passed:
        failure_reasons.append("Required placeholders are missing from the template.")
    if not variable_availability_passed:
        failure_reasons.append("Variables are missing for template placeholders.")

    if passed:
        rendered_prompt = Formatter().vformat(template, (), dict(variables))
        reason = "Prompt template validation passed."
    else:
        rendered_prompt = None
        reason = "Prompt template validation failed."

    return {
        "metric": "prompt_template_validation",
        "passed": passed,
        "placeholder_count": len(placeholders),
        "placeholders": placeholders,
        "missing_required_placeholders": missing_required_placeholders,
        "missing_variables": missing_variables,
        "unused_variables": unused_variables,
        "rendered_prompt": rendered_prompt,
        "gates": {
            "required_placeholders_passed": required_placeholders_passed,
            "variable_availability_passed": variable_availability_passed,
        },
        "failure_reasons": failure_reasons,
        "reason": reason,
    }
