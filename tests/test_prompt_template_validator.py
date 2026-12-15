from __future__ import annotations

from copy import deepcopy

import pytest

from utils.prompt_template_validator import validate_prompt_template


# =========================================================================
# Group A — TC01–TC10: Functional Validation (10 cases)
# =========================================================================


def test_tc01_valid_template_with_one_placeholder():
    result = validate_prompt_template(
        template="Hello {name}!",
        required_placeholders=["name"],
        variables={"name": "Amit"},
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 1
    assert result["placeholders"] == ["name"]
    assert result["missing_required_placeholders"] == []
    assert result["missing_variables"] == []
    assert result["unused_variables"] == []
    assert result["rendered_prompt"] == "Hello Amit!"
    assert result["gates"] == {
        "required_placeholders_passed": True,
        "variable_availability_passed": True,
    }
    assert result["failure_reasons"] == []
    assert result["reason"] == "Prompt template validation passed."


def test_tc02_valid_template_with_multiple_placeholders():
    result = validate_prompt_template(
        template="Customer: {customer}\nQuestion: {question}\nPolicy: {policy}",
        required_placeholders=["customer", "question", "policy"],
        variables={
            "customer": "Amit",
            "question": "Can I return my item?",
            "policy": "Returns are accepted within 30 days.",
        },
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 3
    assert result["placeholders"] == ["customer", "question", "policy"]
    assert result["rendered_prompt"] == (
        "Customer: Amit\n"
        "Question: Can I return my item?\n"
        "Policy: Returns are accepted within 30 days."
    )


def test_tc03_repeated_placeholder():
    result = validate_prompt_template(
        template="{name} ordered. Thank you, {name}.",
        required_placeholders=["name"],
        variables={"name": "Amit"},
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 1
    assert result["placeholders"] == ["name"]
    assert result["rendered_prompt"] == "Amit ordered. Thank you, Amit."


def test_tc04_template_without_placeholders():
    template = "Answer strictly based on company return guidelines."
    result = validate_prompt_template(
        template=template,
        required_placeholders=[],
        variables={"extra": "unused"},
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 0
    assert result["placeholders"] == []
    assert result["missing_required_placeholders"] == []
    assert result["missing_variables"] == []
    assert result["unused_variables"] == ["extra"]
    assert result["rendered_prompt"] == template


def test_tc05_empty_required_placeholder_list_with_populated_template():
    result = validate_prompt_template(
        template="Greet {user} from {city}.",
        required_placeholders=[],
        variables={"user": "Amit", "city": "Bengaluru"},
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 2
    assert result["placeholders"] == ["user", "city"]
    assert result["missing_required_placeholders"] == []
    assert result["rendered_prompt"] == "Greet Amit from Bengaluru."


def test_tc06_empty_variables_and_no_placeholders():
    template = "Static prompt with no variables."
    result = validate_prompt_template(
        template=template,
        required_placeholders=[],
        variables={},
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 0
    assert result["placeholders"] == []
    assert result["unused_variables"] == []
    assert result["rendered_prompt"] == template


def test_tc07_additional_unused_variable():
    result = validate_prompt_template(
        template="Order ID: {order_id}",
        required_placeholders=["order_id"],
        variables={"order_id": "ORD-101", "session_id": "SESS-999"},
    )

    assert result["passed"] is True
    assert result["unused_variables"] == ["session_id"]
    assert result["rendered_prompt"] == "Order ID: ORD-101"
    assert result["failure_reasons"] == []


def test_tc08_identifier_beginning_with_underscore():
    result = validate_prompt_template(
        template="System hint: {_internal_context}",
        required_placeholders=["_internal_context"],
        variables={"_internal_context": "VIP tier customer"},
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 1
    assert result["placeholders"] == ["_internal_context"]
    assert result["rendered_prompt"] == "System hint: VIP tier customer"


def test_tc09_identifier_containing_letters_digits_and_underscores():
    result = validate_prompt_template(
        template="Item: {Item_Code_2026_v1}",
        required_placeholders=["Item_Code_2026_v1"],
        variables={"Item_Code_2026_v1": "SKU-42"},
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 1
    assert result["placeholders"] == ["Item_Code_2026_v1"]
    assert result["rendered_prompt"] == "Item: SKU-42"


def test_tc10_case_sensitive_placeholders_name_and_Name():
    result = validate_prompt_template(
        template="Lower: {name}, Upper: {Name}",
        required_placeholders=["name", "Name"],
        variables={"name": "amit", "Name": "AMIT"},
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 2
    assert result["placeholders"] == ["name", "Name"]
    assert result["rendered_prompt"] == "Lower: amit, Upper: AMIT"


# =========================================================================
# Group B — TC11–TC18: Independent Quality Gates (8 cases)
# =========================================================================


def test_tc11_both_validation_gates_pass():
    result = validate_prompt_template(
        template="Question: {question}\nPolicy: {policy}",
        required_placeholders=["question", "policy"],
        variables={"question": "Return window?", "policy": "30 days."},
    )

    assert result["passed"] is True
    assert result["gates"] == {
        "required_placeholders_passed": True,
        "variable_availability_passed": True,
    }
    assert result["missing_required_placeholders"] == []
    assert result["missing_variables"] == []
    assert result["rendered_prompt"] == "Question: Return window?\nPolicy: 30 days."
    assert result["failure_reasons"] == []


def test_tc12_required_placeholder_absent_from_template():
    result = validate_prompt_template(
        template="Question: {question}",
        required_placeholders=["question", "policy"],
        variables={"question": "Return window?"},
    )

    assert result["passed"] is False
    assert result["gates"] == {
        "required_placeholders_passed": False,
        "variable_availability_passed": True,
    }
    assert result["missing_required_placeholders"] == ["policy"]
    assert result["missing_variables"] == []
    assert result["rendered_prompt"] is None
    assert result["failure_reasons"] == [
        "Required placeholders are missing from the template."
    ]
    assert result["reason"] == "Prompt template validation failed."


def test_tc13_template_placeholder_missing_from_variables():
    result = validate_prompt_template(
        template="Question: {question}\nPolicy: {policy}",
        required_placeholders=["question", "policy"],
        variables={"question": "Return window?"},
    )

    assert result["passed"] is False
    assert result["gates"] == {
        "required_placeholders_passed": True,
        "variable_availability_passed": False,
    }
    assert result["missing_required_placeholders"] == []
    assert result["missing_variables"] == ["policy"]
    assert result["rendered_prompt"] is None
    assert result["failure_reasons"] == [
        "Variables are missing for template placeholders."
    ]
    assert result["reason"] == "Prompt template validation failed."


def test_tc14_both_validation_gates_fail():
    result = validate_prompt_template(
        template="Question: {question}",
        required_placeholders=["question", "policy"],
        variables={"customer_id": "CUST-1001"},
    )

    assert result["passed"] is False
    assert result["gates"] == {
        "required_placeholders_passed": False,
        "variable_availability_passed": False,
    }
    assert result["missing_required_placeholders"] == ["policy"]
    assert result["missing_variables"] == ["question"]
    assert result["unused_variables"] == ["customer_id"]
    assert result["rendered_prompt"] is None
    assert result["failure_reasons"] == [
        "Required placeholders are missing from the template.",
        "Variables are missing for template placeholders.",
    ]
    assert result["reason"] == "Prompt template validation failed."


def test_tc15_multiple_required_placeholders_missing():
    result = validate_prompt_template(
        template="Question: {question}",
        required_placeholders=["question", "policy", "tone", "language"],
        variables={"question": "Return window?"},
    )

    assert result["passed"] is False
    assert result["gates"] == {
        "required_placeholders_passed": False,
        "variable_availability_passed": True,
    }
    assert result["missing_required_placeholders"] == ["policy", "tone", "language"]
    assert result["missing_variables"] == []
    assert result["rendered_prompt"] is None
    assert result["failure_reasons"] == [
        "Required placeholders are missing from the template."
    ]


def test_tc16_multiple_variables_missing():
    result = validate_prompt_template(
        template="User: {user}, Question: {question}, Policy: {policy}",
        required_placeholders=["user"],
        variables={"user": "Amit"},
    )

    assert result["passed"] is False
    assert result["gates"] == {
        "required_placeholders_passed": True,
        "variable_availability_passed": False,
    }
    assert result["missing_required_placeholders"] == []
    assert result["missing_variables"] == ["question", "policy"]
    assert result["rendered_prompt"] is None
    assert result["failure_reasons"] == [
        "Variables are missing for template placeholders."
    ]


def test_tc17_required_placeholder_absent_from_template_but_present_in_variables():
    result = validate_prompt_template(
        template="Question: {question}",
        required_placeholders=["question", "policy"],
        variables={"question": "Return window?", "policy": "30 days."},
    )

    assert result["passed"] is False
    assert result["gates"] == {
        "required_placeholders_passed": False,
        "variable_availability_passed": True,
    }
    assert result["missing_required_placeholders"] == ["policy"]
    assert result["missing_variables"] == []
    assert result["unused_variables"] == ["policy"]
    assert result["rendered_prompt"] is None
    assert result["failure_reasons"] == [
        "Required placeholders are missing from the template."
    ]


def test_tc18_optional_template_placeholder_missing_from_variables():
    result = validate_prompt_template(
        template="Question: {question}. Policy: {policy}",
        required_placeholders=["question"],
        variables={"question": "Can I return my order?"},
    )

    assert result["passed"] is False
    assert result["gates"] == {
        "required_placeholders_passed": True,
        "variable_availability_passed": False,
    }
    assert result["missing_required_placeholders"] == []
    assert result["missing_variables"] == ["policy"]
    assert result["rendered_prompt"] is None
    assert result["failure_reasons"] == [
        "Variables are missing for template placeholders."
    ]


# =========================================================================
# Group C — TC19–TC38: Input & Identifier Validation (20 cases)
# =========================================================================


@pytest.mark.parametrize(
    "template, required, variables",
    [
        pytest.param(
            None,
            ["name"],
            {"name": "Amit"},
            id="TC19_template_none",
        ),
        pytest.param(
            12345,
            ["name"],
            {"name": "Amit"},
            id="TC20_template_integer",
        ),
        pytest.param(
            "",
            [],
            {},
            id="TC21_template_empty_string",
        ),
        pytest.param(
            "   \t\n  ",
            [],
            {},
            id="TC22_template_whitespace_only",
        ),
        pytest.param(
            "Hello {name}",
            ("name",),
            {"name": "Amit"},
            id="TC23_required_placeholders_tuple",
        ),
        pytest.param(
            "Hello {name}",
            "name",
            {"name": "Amit"},
            id="TC24_required_placeholders_string",
        ),
        pytest.param(
            "Hello {name}",
            [123],
            {"name": "Amit"},
            id="TC25_required_placeholder_integer",
        ),
        pytest.param(
            "Hello {name}",
            [""],
            {"name": "Amit"},
            id="TC26_required_placeholder_empty_string",
        ),
        pytest.param(
            "Hello {name}",
            ["name", "name"],
            {"name": "Amit"},
            id="TC27_duplicate_required_placeholders",
        ),
        pytest.param(
            "Hello {name}",
            ["1name"],
            {"name": "Amit"},
            id="TC28_required_identifier_starts_with_digit",
        ),
        pytest.param(
            "Hello {name}",
            ["name\n"],
            {"name": "Amit"},
            id="TC29_required_identifier_trailing_newline",
        ),
        pytest.param(
            "Hello {name}",
            ["first name"],
            {"name": "Amit"},
            id="TC30_required_identifier_space",
        ),
        pytest.param(
            "Hello {name}",
            ["nâme"],
            {"name": "Amit"},
            id="TC31_required_identifier_non_ascii",
        ),
        pytest.param(
            "Hello {name}",
            ["name"],
            [("name", "Amit")],
            id="TC32_variables_supplied_as_list",
        ),
        pytest.param(
            "Hello {name}",
            ["name"],
            {123: "Amit"},
            id="TC33_variable_key_integer",
        ),
        pytest.param(
            "Hello {name}",
            ["name"],
            {"name\n": "Amit"},
            id="TC34_variable_key_trailing_newline",
        ),
        pytest.param(
            "Hello {name}",
            ["name"],
            {"first-name": "Amit"},
            id="TC35_variable_key_hyphen",
        ),
        pytest.param(
            "Hello {name}",
            ["name"],
            {"name": "Amit", "unused_int": 99},
            id="TC36_variable_value_integer_unused",
        ),
        pytest.param(
            "Hello {name}",
            ["name"],
            {"name": "Amit", "unused_empty": ""},
            id="TC37_variable_value_empty_string_unused",
        ),
        pytest.param(
            "Hello {name}",
            ["name"],
            {"name": "Amit", "unused_ws": "   \t\n  "},
            id="TC38_variable_value_whitespace_only_unused",
        ),
    ],
)
def test_tc19_tc38_invalid_inputs_raise_value_error(template, required, variables):
    with pytest.raises(ValueError):
        validate_prompt_template(template, required, variables)


# =========================================================================
# Group D — TC39–TC50: Malformed & Unsupported Template Syntax (12 cases)
# =========================================================================


@pytest.mark.parametrize(
    "bad_template",
    [
        pytest.param("{question", id="TC39_unmatched_opening_brace"),
        pytest.param("question}", id="TC40_unmatched_closing_brace"),
        pytest.param("{}", id="TC41_empty_positional_field"),
        pytest.param("{0}", id="TC42_numeric_positional_field"),
        pytest.param("{user.name}", id="TC43_attribute_access"),
        pytest.param("{items[0]}", id="TC44_index_access"),
        pytest.param("{price:.2f}", id="TC45_non_empty_format_specification"),
        pytest.param("{question:}", id="TC46_empty_format_specification"),
        pytest.param("{question!r}", id="TC47_conversion_flag"),
        pytest.param("{question:{width}}", id="TC48_nested_format_specification"),
        pytest.param("{question\n}", id="TC49_invalid_identifier_with_newline"),
        pytest.param("{first-name}", id="TC50_invalid_identifier_with_hyphen"),
    ],
)
def test_tc39_tc50_malformed_and_unsupported_syntax_raises_value_error(bad_template):
    with pytest.raises(ValueError):
        validate_prompt_template(
            template=bad_template,
            required_placeholders=["question"],
            variables={"question": "Where is my order?", "width": "10"},
        )


# =========================================================================
# Group E — TC51–TC60: Escaped Braces & Rendering (10 cases)
# =========================================================================


def test_tc51_escaped_braces_only_double_braces():
    result = validate_prompt_template(
        template="{{question}}",
        required_placeholders=[],
        variables={},
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 0
    assert result["placeholders"] == []
    assert result["rendered_prompt"] == "{question}"
    assert result["gates"] == {
        "required_placeholders_passed": True,
        "variable_availability_passed": True,
    }


def test_tc52_triple_braces_around_placeholder():
    result = validate_prompt_template(
        template="{{{name}}}",
        required_placeholders=["name"],
        variables={"name": "Amit"},
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 1
    assert result["placeholders"] == ["name"]
    assert result["rendered_prompt"] == "{Amit}"
    assert result["gates"] == {
        "required_placeholders_passed": True,
        "variable_availability_passed": True,
    }


def test_tc53_escaped_empty_braces():
    result = validate_prompt_template(
        template="{{}}",
        required_placeholders=[],
        variables={},
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 0
    assert result["placeholders"] == []
    assert result["rendered_prompt"] == "{}"
    assert result["gates"] == {
        "required_placeholders_passed": True,
        "variable_availability_passed": True,
    }


def test_tc54_quadruple_braces_escaped_double_braces():
    result = validate_prompt_template(
        template="{{{{name}}}}",
        required_placeholders=[],
        variables={},
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 0
    assert result["placeholders"] == []
    assert result["rendered_prompt"] == "{{name}}"
    assert result["gates"] == {
        "required_placeholders_passed": True,
        "variable_availability_passed": True,
    }


def test_tc55_json_template_with_escaped_braces_and_placeholder():
    result = validate_prompt_template(
        template='{{"answer":"{name}"}}',
        required_placeholders=["name"],
        variables={"name": "Amit"},
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 1
    assert result["placeholders"] == ["name"]
    assert result["rendered_prompt"] == '{"answer":"Amit"}'
    assert result["gates"] == {
        "required_placeholders_passed": True,
        "variable_availability_passed": True,
    }


def test_tc56_adjacent_placeholders_without_separator():
    result = validate_prompt_template(
        template="{first}{second}",
        required_placeholders=["first", "second"],
        variables={"first": "A", "second": "B"},
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 2
    assert result["placeholders"] == ["first", "second"]
    assert result["rendered_prompt"] == "AB"
    assert result["gates"] == {
        "required_placeholders_passed": True,
        "variable_availability_passed": True,
    }


def test_tc57_single_pass_rendering_does_not_substitute_placeholder_in_value():
    result = validate_prompt_template(
        template="{question}",
        required_placeholders=["question"],
        variables={"question": "{policy}", "policy": "30 days"},
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 1
    assert result["placeholders"] == ["question"]
    assert result["unused_variables"] == ["policy"]
    assert result["rendered_prompt"] == "{policy}"
    assert result["gates"] == {
        "required_placeholders_passed": True,
        "variable_availability_passed": True,
    }


def test_tc58_single_pass_rendering_preserves_double_braces_in_value():
    result = validate_prompt_template(
        template="{question}",
        required_placeholders=["question"],
        variables={"question": "{{policy}}"},
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 1
    assert result["placeholders"] == ["question"]
    assert result["rendered_prompt"] == "{{policy}}"
    assert result["gates"] == {
        "required_placeholders_passed": True,
        "variable_availability_passed": True,
    }


def test_tc59_multiline_rendering_preserves_newlines():
    result = validate_prompt_template(
        template="Hello {name}\nOrder: {order}",
        required_placeholders=["name", "order"],
        variables={"name": "Amit", "order": "1001"},
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 2
    assert result["placeholders"] == ["name", "order"]
    assert result["rendered_prompt"] == "Hello Amit\nOrder: 1001"
    assert result["gates"] == {
        "required_placeholders_passed": True,
        "variable_availability_passed": True,
    }


def test_tc60_mixed_escaped_braces_and_placeholder():
    result = validate_prompt_template(
        template="{{start}} {name} {{end}}",
        required_placeholders=["name"],
        variables={"name": "Amit"},
    )

    assert result["passed"] is True
    assert result["placeholder_count"] == 1
    assert result["placeholders"] == ["name"]
    assert result["rendered_prompt"] == "{start} Amit {end}"
    assert result["gates"] == {
        "required_placeholders_passed": True,
        "variable_availability_passed": True,
    }


# =========================================================================
# Group F — TC61–TC66: Ordering & Immutability (6 cases)
# =========================================================================


def test_tc61_repeated_placeholders_in_non_alphabetical_order():
    result = validate_prompt_template(
        template="{z} {a} {z} {b} {a}",
        required_placeholders=["a", "b", "z"],
        variables={"a": "A", "b": "B", "z": "Z"},
    )

    assert result["passed"] is True
    assert result["placeholders"] == ["z", "a", "b"]
    assert result["placeholder_count"] == 3
    assert result["rendered_prompt"] == "Z A Z B A"


def test_tc62_multiple_missing_required_placeholders_preserve_required_order():
    result = validate_prompt_template(
        template="{question}",
        required_placeholders=["policy", "question", "customer_id", "order_id"],
        variables={"question": "How do I return?"},
    )

    assert result["passed"] is False
    assert result["missing_required_placeholders"] == [
        "policy",
        "customer_id",
        "order_id",
    ]


def test_tc63_multiple_missing_variables_preserve_template_order():
    result = validate_prompt_template(
        template="{zebra} {alpha} {zebra} {middle} {omega}",
        required_placeholders=[],
        variables={"alpha": "1"},
    )

    assert result["passed"] is False
    assert result["missing_variables"] == ["zebra", "middle", "omega"]


def test_tc64_multiple_unused_variables_preserve_dict_insertion_order():
    result = validate_prompt_template(
        template="Hello {name}",
        required_placeholders=["name"],
        variables={
            "z_unused": "1",
            "name": "Amit",
            "a_unused": "2",
            "m_unused": "3",
        },
    )

    assert result["passed"] is True
    assert result["unused_variables"] == ["z_unused", "a_unused", "m_unused"]


def test_tc65_input_immutability_on_successful_validation():
    template = "Question: {question}\nPolicy: {policy}"
    required_placeholders = ["question", "policy"]
    variables = {
        "question": "Can I return?",
        "policy": "30 days.",
        "extra": "unused",
    }

    original_required = deepcopy(required_placeholders)
    original_variables = deepcopy(variables)

    result = validate_prompt_template(
        template,
        required_placeholders,
        variables,
    )

    assert result["passed"] is True
    assert required_placeholders == original_required
    assert variables == original_variables


def test_tc66_input_immutability_on_failed_validation():
    template = "Question: {question}"
    required_placeholders = ["question", "policy"]
    variables = {"customer_id": "CUST-1001"}

    original_required = deepcopy(required_placeholders)
    original_variables = deepcopy(variables)

    result = validate_prompt_template(
        template,
        required_placeholders,
        variables,
    )

    assert result["passed"] is False
    assert required_placeholders == original_required
    assert variables == original_variables


# =========================================================================
# Group G — TC67–TC70: Exact Response Contract Validation (4 cases)
# =========================================================================


def test_tc67_exact_successful_response_dictionary():
    actual_result = validate_prompt_template(
        template="Question: {question}\nPolicy: {policy}",
        required_placeholders=["question", "policy"],
        variables={
            "question": "Can I return my product?",
            "policy": "Returns are allowed within 30 days.",
        },
    )

    expected_result = {
        "metric": "prompt_template_validation",
        "passed": True,
        "placeholder_count": 2,
        "placeholders": ["question", "policy"],
        "missing_required_placeholders": [],
        "missing_variables": [],
        "unused_variables": [],
        "rendered_prompt": (
            "Question: Can I return my product?\n"
            "Policy: Returns are allowed within 30 days."
        ),
        "gates": {
            "required_placeholders_passed": True,
            "variable_availability_passed": True,
        },
        "failure_reasons": [],
        "reason": "Prompt template validation passed.",
    }

    assert actual_result == expected_result


def test_tc68_exact_response_when_only_required_placeholder_gate_fails():
    actual_result = validate_prompt_template(
        template="Question: {question}",
        required_placeholders=["question", "policy"],
        variables={"question": "Can I return my product?"},
    )

    expected_result = {
        "metric": "prompt_template_validation",
        "passed": False,
        "placeholder_count": 1,
        "placeholders": ["question"],
        "missing_required_placeholders": ["policy"],
        "missing_variables": [],
        "unused_variables": [],
        "rendered_prompt": None,
        "gates": {
            "required_placeholders_passed": False,
            "variable_availability_passed": True,
        },
        "failure_reasons": [
            "Required placeholders are missing from the template."
        ],
        "reason": "Prompt template validation failed.",
    }

    assert actual_result == expected_result


def test_tc69_exact_response_when_only_variable_availability_gate_fails():
    actual_result = validate_prompt_template(
        template="Question: {question}\nPolicy: {policy}",
        required_placeholders=["question"],
        variables={"question": "Can I return my product?"},
    )

    expected_result = {
        "metric": "prompt_template_validation",
        "passed": False,
        "placeholder_count": 2,
        "placeholders": ["question", "policy"],
        "missing_required_placeholders": [],
        "missing_variables": ["policy"],
        "unused_variables": [],
        "rendered_prompt": None,
        "gates": {
            "required_placeholders_passed": True,
            "variable_availability_passed": False,
        },
        "failure_reasons": [
            "Variables are missing for template placeholders."
        ],
        "reason": "Prompt template validation failed.",
    }

    assert actual_result == expected_result


def test_tc70_exact_response_when_both_gates_fail():
    actual_result = validate_prompt_template(
        template="Question: {question}",
        required_placeholders=["question", "policy"],
        variables={"customer_id": "CUST-1001"},
    )

    expected_result = {
        "metric": "prompt_template_validation",
        "passed": False,
        "placeholder_count": 1,
        "placeholders": ["question"],
        "missing_required_placeholders": ["policy"],
        "missing_variables": ["question"],
        "unused_variables": ["customer_id"],
        "rendered_prompt": None,
        "gates": {
            "required_placeholders_passed": False,
            "variable_availability_passed": False,
        },
        "failure_reasons": [
            "Required placeholders are missing from the template.",
            "Variables are missing for template placeholders.",
        ],
        "reason": "Prompt template validation failed.",
    }

    assert actual_result == expected_result
