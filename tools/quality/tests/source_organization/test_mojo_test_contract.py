"""Mojo literal naming/BDD firing controls within the existing test checker."""

from pathlib import Path

import pytest
from kamerton_quality.test_contracts.mojo_test_contract import mojo_test_contract_findings

_CONTROL = """def test_should_retain_result_when_input_is_valid() raises:
    # Given: one admitted input.
    var result = 1
    # When: the operation completes.
    result += 1
    # Then: the exact result is retained.
    assert_equal(result, 2)
"""


def test_should_pass_test_form_when_mojo_control_has_literal_sections(tmp_path: Path) -> None:
    # Given: a readable Mojo test with three actual comment sections.
    path = tmp_path / "control.mojo"
    path.write_text(_CONTROL)
    # When: the existing literal law is applied to its parsed function body.
    findings = mojo_test_contract_findings((path,))
    # Then: the positive control is clean and nonempty.
    assert findings == ()


def test_should_ignore_combined_label_when_it_is_inside_a_literal(tmp_path: Path) -> None:
    # Given: A valid test plus an apparent combined label inside a multiline string.
    path = tmp_path / "control.mojo"
    path.write_text(
        _CONTROL.replace(
            "    var result = 1",
            '    var text = """\n    # Given/When/Then: not a comment.\n    """\n'
            "    var result = 1",
        )
    )
    # When: The existing comment-token observer reads the body.
    findings = mojo_test_contract_findings((path,))
    # Then: A string cannot add an invalid real section label.
    assert findings == ()


def test_should_count_trailing_section_when_comment_stays_inside_mojo_test(
    tmp_path: Path,
) -> None:
    # Given: verification is delegated to a helper before an indented Then comment.
    path = tmp_path / "control.mojo"
    source = _CONTROL.replace(
        "    # Then: the exact result is retained.\n    assert_equal(result, 2)",
        "    assert_equal(result, 2)\n    # Then: the helper verified the exact result.",
    )
    path.write_text(source)
    # When: the literal observer checks the complete physical comment body.
    findings = mojo_test_contract_findings((path,))
    # Then: a real body comment is included, never a forged missing section.
    assert findings == ()


@pytest.mark.parametrize(
    "suffix",
    [
        pytest.param("# Then: outside the test.\n", id="dedented-comment"),
        pytest.param(
            "def helper():\n    # Then: inside another function.\n    pass\n",
            id="next-function-comment",
        ),
        pytest.param('var text = "# Then: fake outside literal"\n', id="next-literal"),
    ],
)
def test_should_refuse_borrowed_section_when_then_comment_is_outside_test(
    tmp_path: Path, suffix: str
) -> None:
    # Given: the test has no Then label, followed by an unrelated apparent label.
    path = tmp_path / "control.mojo"
    source = _CONTROL.replace("    # Then: the exact result is retained.\n", "")
    path.write_text(source + "\n" + suffix)
    # When: the same literal observer reaches the next physical boundary.
    findings = mojo_test_contract_findings((path,))
    # Then: another suite, dedented comment or literal cannot satisfy the test.
    assert len(findings) == 1
    assert findings[0].endswith("TEST_GIVEN_WHEN_THEN")


@pytest.mark.parametrize(
    ("old", "new", "rule"),
    [
        ("test_should_retain_result_when_input_is_valid", "test_bad_name", "TEST_NAME"),
        ("# Given: one admitted input.", "# Given:", "TEST_GIVEN_WHEN_THEN"),
        ("# When: the operation completes.", 'var text = "# When: fake"', "TEST_GIVEN_WHEN_THEN"),
        ("# Then: the exact result is retained.", "# Then: ...", "TEST_GIVEN_WHEN_THEN"),
        (
            "# Given: one admitted input.",
            "# Given: one admitted input.\n    # Given/When/Then: combined shell label.",
            "TEST_GIVEN_WHEN_THEN",
        ),
    ],
    ids=["name", "empty-given", "literal-when", "punctuation-then", "combined-label"],
)
def test_should_fire_existing_test_rule_when_mojo_literal_contract_is_mutated(
    tmp_path: Path,
    old: str,
    new: str,
    rule: str,
) -> None:
    # Given: one named test-form mutation, including a fake label in a literal.
    path = tmp_path / "control.mojo"
    path.write_text(_CONTROL.replace(old, new))
    # When: the same parser and comment-token observer are used.
    findings = mojo_test_contract_findings((path,))
    # Then: the exact existing rule fires, without a fake section from a string.
    assert any(item.endswith(rule) for item in findings)
