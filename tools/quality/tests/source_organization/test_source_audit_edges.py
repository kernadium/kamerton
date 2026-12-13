"""Branch controls for Python source-audit lexical and AST helpers."""

from __future__ import annotations

import ast
from collections.abc import Callable
from pathlib import Path

import pytest
from kamerton_quality.csharp.audit import audit_csharp_file
from kamerton_quality.csharp.code_lines import csharp_code_line_numbers
from kamerton_quality.gate_registry import SourceBudgets
from kamerton_quality.source_audit.mojo_source_spans import mojo_code_line_numbers
from kamerton_quality.source_audit.source_audit import (
    SourceFinding,
    audit_python_file,
    audit_python_roots,
    python_source_paths,
)
from kamerton_quality.source_audit.source_audit_lexical import (
    csharp_test_contract_findings,
    mask_non_code,
    section_label_lines,
    stable_test_shape,
)
from kamerton_quality.source_audit.source_audit_rust_lexical import rust_code_line_numbers
from kamerton_quality.source_audit.source_audit_spans import (
    python_code_line_numbers,
    python_source_spans,
)
from kamerton_quality.test_contracts.cpp_test_contract import cpp_code_line_numbers

_BUDGETS = SourceBudgets(450, 80, 300, 10)
_BRANCH_COMPLEXITY = 2
_CONTROL_FLOW_COMPLEXITY = 6


@pytest.mark.parametrize(
    "counter,source,expected",
    (
        pytest.param(
            python_code_line_numbers,
            '"""module\nguide\n"""\nfrom alpha import (\n    beta,\n)\n'
            'class Example:\n    """type"""\n    def read(self):\n'
            '        """method\n        guide\n        """\n        import os\n'
            '        text = """used\n\n# payload\n        """\n        return text\n',
            (7, 9, 14, 15, 16, 17, 18),
            id="python-docstrings-imports-used-payload",
        ),
        pytest.param(
            python_code_line_numbers,
            'import os; value_name = "é"; import sys\n',
            (1,),
            id="python-mixed-unicode-columns",
        ),
        pytest.param(
            python_code_line_numbers,
            '"é"; import os\n',
            (),
            id="python-unicode-docstring-before-import",
        ),
        pytest.param(
            python_code_line_numbers,
            'text = f""" \n \n{value_name}\n"""\n',
            (1, 2, 3, 4),
            id="python-interpolated-whitespace-payload",
        ),
        pytest.param(
            rust_code_line_numbers,
            '// docs\n#[doc = r#"documentation\n\n"#]\npub(crate) use crate::{\n    item,\n};\n'
            "#[derive(Clone)]\nfn sample() {\n/* outer /* nested */ comment */\n"
            'let text = r#"used\n\n// payload\n"#;\n}\n',
            (8, 9, 11, 12, 13, 14, 15),
            id="rust-doc-attribute-use-tree-raw-payload",
        ),
        pytest.param(
            csharp_code_line_numbers,
            "global using\n    static System.Math;\nusing Alias =\n    System.String;\n"
            'extern alias Other;\nclass Example {\nstring text = """\n\n// payload\n""";\n'
            "void Run() {\nusing var resource = Open();\nusing (var stream = Open()) { }\n}\n}\n",
            (6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
            id="csharp-imports-not-resources",
        ),
        pytest.param(
            cpp_code_line_numbers,
            "#include \\\n <vector>\nexport import\n sample; int value_name = 1;\n"
            "#define IMPORT_TEXT \\\n import token;\n#pragma once\n"
            'const char* text = R"tag(\n\n// payload\n)tag";\n',
            (4, 5, 6, 7, 8, 9, 10, 11),
            id="cpp-continued-include-not-macro-payload",
        ),
        pytest.param(
            mojo_code_line_numbers,
            '"""module"""\nfrom alpha import (\n    item,\n)\nstruct Example:\n'
            '    """type"""\n    def read(self):\n        """method"""\n'
            '        import alpha; var result = """used\n\n# payload\n        """\n'
            "        return result\n",
            (5, 7, 9, 10, 11, 12, 13),
            id="mojo-docstrings-imports-mixed-payload",
        ),
    ),
)
def test_should_count_only_code_when_documentation_and_multiline_imports_neighbor_literals(
    counter: Callable[[str], tuple[int, ...]], source: str, expected: tuple[int, ...]
) -> None:
    # Given: Real language syntax distinguishes documentation/imports from used literal data.
    # When: The existing language owner's code-position counter reads the source.
    observed = counter(source)
    # Then: Mixed lines and every used payload line remain at their original physical positions.
    assert observed == expected


def test_should_keep_physical_spans_when_code_only_python_sizes_ignore_teaching_padding(
    tmp_path: Path,
) -> None:
    # Given: One class/method with docstrings, imports and hundreds of teaching comments.
    source = (
        'import os\nclass Readable:\n    """type"""\n    def read(self):\n'
        '        """method"""\n        import sys\n'
        + "        # explanation\n\n" * 250
        + "        return 1\n"
    )
    path = tmp_path / "example.py"
    path.write_text(source)
    before = python_source_spans(path)
    # When: The unchanged ceilings count three class lines and two method lines, not padding.
    clean = audit_python_file(path, SourceBudgets(3, 2, 3, 10))
    path.write_text(
        source.replace("        return 1\n", "        value_name = 1\n        return value_name\n")
    )
    mutated = audit_python_file(path, SourceBudgets(3, 2, 3, 10))
    # Then: Physical spans stay available, while one extra real statement fires every size law.
    assert clean == []
    assert all(span.line_count > _BUDGETS.source_lines for span in before)
    assert {finding.rule_id for finding in mutated} == {
        "SOURCE_MODULE_SIZE",
        "SOURCE_CLASS_SIZE",
        "SOURCE_FUNCTION_SIZE",
    }


def test_should_render_relative_location_when_finding_is_rendered(tmp_path: Path) -> None:
    # Given: A source finding located beneath the rendering root.
    source = tmp_path / "nested/source.py"
    finding = SourceFinding(source, 7, "RULE", "message")

    # When: The finding is rendered relative to that root.
    rendered = finding.render(tmp_path)

    # Then: The output contains the relative path, line, rule, and message.
    assert rendered.startswith("nested/source.py:7: RULE: message. ")
    assert all(part in rendered for part in ("Why:", "Fix", "non-waivable"))


@pytest.mark.parametrize(
    "serialized",
    [
        "def f():\n    return 1\n",
        "async def a():\n    return 1\n",
        "class C:\n    pass\n",
        "def readable_name(x):\n    return x\n",
        "value_name = object()\nvalue_name.x = 1\n",
    ],
    ids=["function", "async-function", "class", "argument", "attribute"],
)
def test_should_reject_each_identifier_kind_when_name_is_single_character(
    tmp_path: Path, serialized: str
) -> None:
    # Given: Python source using a single-character name in one identifier role.
    source = tmp_path / "single.py"
    source.write_text(serialized, encoding="utf-8")

    # When: The Python source auditor evaluates the file.
    findings = audit_python_file(source, _BUDGETS)

    # Then: The single-character identifier rule rejects the name.
    assert "SOURCE_SINGLE_CHARACTER_IDENTIFIER" in {finding.rule_id for finding in findings}


def test_should_return_unique_regular_python_files_when_roots_overlap(tmp_path: Path) -> None:
    # Given: Overlapping roots containing one regular Python file and one symlink.
    source_root = tmp_path / "source"
    source_root.mkdir()
    source = source_root / "module.py"
    source.write_text("value_name = 1\n")
    (source_root / "notes.txt").write_text("not Python\n")
    (source_root / "linked.py").symlink_to(source)

    # When: Python source discovery scans all supplied roots.
    paths = python_source_paths((tmp_path / "missing", source_root, source_root))

    # Then: Discovery returns the regular Python file exactly once.
    assert paths == (source,)


def test_should_report_every_budget_kind_when_source_exceeds_small_limits(
    tmp_path: Path,
) -> None:
    # Given: Python source exceeding small limits for every audited budget.
    source = tmp_path / "large.py"
    source.write_text(
        "class ReadableClass:\n"
        "    def readable_method(self, values):\n"
        "        if values:\n"
        "            return values\n"
        "        return []\n",
        encoding="utf-8",
    )
    budgets = SourceBudgets(2, 2, 2, 1)

    # When: The source auditor applies the small budgets.
    findings = audit_python_file(source, budgets)

    # Then: Every configured source-budget rule reports the violation.
    assert {finding.rule_id for finding in findings} == {
        "SOURCE_CLASS_SIZE",
        "SOURCE_COMPLEXITY",
        "SOURCE_FUNCTION_SIZE",
        "SOURCE_MODULE_SIZE",
    }


@pytest.mark.parametrize(
    ("serialized", "expected"),
    [
        ("if True print('bad')\n", "SOURCE_PYTHON_SYNTAX"),
        ("value_name = 1  # noqa\n", "SOURCE_SUPPRESSION_FORBIDDEN"),
        ("'unterminated", "SOURCE_PYTHON_SYNTAX"),
    ],
    ids=["syntax", "suppression", "token-error"],
)
def test_should_report_invalid_or_suppressed_source_when_file_is_audited(
    tmp_path: Path, serialized: str, expected: str
) -> None:
    # Given: Python source containing the selected syntax or suppression defect.
    source = tmp_path / "invalid.py"
    source.write_text(serialized, encoding="utf-8")

    # When: The source auditor evaluates the defective file.
    findings = audit_python_file(source, _BUDGETS)

    # Then: The matching syntax or suppression rule reports the defect.
    assert expected in {finding.rule_id for finding in findings}


@pytest.mark.parametrize(
    "relative",
    ("tests/test_contract.py", "witnesses/contract_helper.py"),
    ids=("test", "witness"),
)
def test_should_accept_type_ignore_when_marked_negative_control_is_in_test_or_witness(
    tmp_path: Path, relative: str
) -> None:
    # Given: A test or witness negative control with a coded and explained type ignore.
    source = tmp_path / relative
    source.parent.mkdir()
    source.write_text(
        "value_name = missing_name  # type: ignore[name-defined]  "
        "# negative control: fixture has no binding\n",
        encoding="utf-8",
    )
    # When: The source auditor validates the suppression context.
    findings = audit_python_file(source, _BUDGETS)
    # Then: The qualified negative-control suppression is admitted.
    assert "SOURCE_SUPPRESSION_FORBIDDEN" not in {finding.rule_id for finding in findings}


@pytest.mark.parametrize(
    ("relative", "suppression"),
    (
        ("tests/test_regular.py", "value_name = 1  # noqa\n"),
        (
            "tests/test_regular.py",
            "value_name = missing_name  # noqa: F821 -- negative control: fixture\n",
        ),
        ("tests/test_regular.py", "value_name = 1  # type: ignore -- reason\n"),
        ("tests/test_regular.py", "value_name = 1  # type: ignore[name-defined]\n"),
        (
            "tests/test_regular.py",
            "value_name = 1  # type: ignore[name-defined] -- fixture reason\n",
        ),
        (
            "tests/test_regular.py",
            "value_name = 1  # type: ignore[name-defined]  # negative control:\n",
        ),
        ("tests/test_regular.py", "value_name = 1  # pragma: no cover -- reason\n"),
        (
            "src/module.py",
            "value_name = missing_name  # type: ignore[name-defined]  "
            "# negative control: production is not a negative-control location\n",
        ),
    ),
    ids=(
        "bare-noqa",
        "coded-noqa",
        "codeless-type",
        "reasonless-type",
        "unmarked-type",
        "empty-reason",
        "coverage",
        "production-location",
    ),
)
def test_should_reject_suppression_when_marker_code_reason_or_location_is_missing(
    tmp_path: Path, relative: str, suppression: str
) -> None:
    # Given: A suppression missing its required marker, code, reason, or test location.
    source = tmp_path / relative
    source.parent.mkdir()
    source.write_text(suppression, encoding="utf-8")
    # When: The source auditor validates the incomplete suppression.
    findings = audit_python_file(source, _BUDGETS)
    # Then: The forbidden-suppression rule rejects the source.
    assert "SOURCE_SUPPRESSION_FORBIDDEN" in {finding.rule_id for finding in findings}


def test_should_sort_findings_when_multiple_roots_are_audited(tmp_path: Path) -> None:
    # Given: Two source roots containing findings with different path names.
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "zeta.py").write_text("z = 1\n")
    (second / "alpha.py").write_text("a = 1\n")

    # When: The multi-root source audit collects the findings.
    findings = audit_python_roots((first, second), _BUDGETS)

    # Then: Findings retain deterministic root and path ordering.
    assert tuple(finding.path.name for finding in findings) == ("zeta.py", "alpha.py")


def test_should_preserve_offsets_when_literals_and_comments_are_masked() -> None:
    # Given: Python source containing single-line and multiline literals plus a comment.
    source = 'value_name = "text"  # comment\nother_name = """multi\nline"""\n'

    # When: Lexical masking removes non-code tokens.
    masked = mask_non_code(source)

    # Then: Masking preserves offsets and newlines while retaining code tokens.
    assert len(masked) == len(source)
    assert masked.count("\n") == source.count("\n")
    assert "text" not in masked
    assert "comment" not in masked
    assert "value_name" in masked


def test_should_return_original_source_when_mask_tokenization_fails() -> None:
    # Given: Python source whose unterminated literal cannot be tokenized.
    source = "'unterminated"

    # When: Lexical masking attempts to process the invalid source.
    masked = mask_non_code(source)

    # Then: The safe fallback returns the original source unchanged.
    assert masked == source


def test_should_select_ordered_labels_when_comments_are_inside_range() -> None:
    # Given: Source containing section labels both inside and outside the selected line range.
    source = (
        "# Outside\n# Given: state\n# Context\nvalue_name = '# When'\n"
        "# When: action\n# Then: result\n# Given: outside range\n"
    )

    # When: Section-label extraction scans the bounded range.
    labels = section_label_lines(source, 2, 6)

    # Then: The first in-range Given, When, and Then labels are returned in order.
    assert labels == ("Given", "When", "Then")


def test_should_return_no_labels_when_label_tokenization_fails() -> None:
    # Given: An unterminated string preceding a section-like comment.
    source = "'''unterminated\n# Given: unreachable description\n"

    # When: Section-label extraction encounters the tokenization failure.
    labels = section_label_lines(source, 1, 2)

    # Then: The safe fallback returns no section labels.
    assert labels == ()


def test_should_ignore_constant_values_when_test_shape_is_stabilized() -> None:
    # Given: Two assertion bodies differing only in literal values.
    first = ast.parse("assert value_name == 1").body
    second = ast.parse("assert value_name == 999").body

    # When: Stable test shapes are derived for both bodies.
    first_shape = stable_test_shape(first)
    second_shape = stable_test_shape(second)

    # Then: Literal normalization yields identical structural shapes.
    assert first_shape == second_shape
    assert "999" not in second_shape


def test_should_count_control_flow_but_not_nested_bodies_when_spans_are_built(
    tmp_path: Path,
) -> None:
    # Given: Python functions containing outer, nested, synchronous, and asynchronous control flow.
    source = tmp_path / "spans.py"
    source.write_text(
        "def outer_function(values):\n"
        "    if values:\n"
        "        pass\n"
        "    for value_name in values:\n"
        "        pass\n"
        "    while values:\n"
        "        break\n"
        "    try:\n"
        "        pass\n"
        "    except ValueError:\n"
        "        pass\n"
        "    except TypeError:\n"
        "        pass\n"
        "    def nested_function():\n"
        "        if True:\n"
        "            pass\n"
        "    async def nested_async_function():\n"
        "        pass\n"
        "    class NestedClass:\n"
        "        pass\n"
        "async def asynchronous_function(values):\n"
        "    async for value_name in values:\n"
        "        pass\n",
        encoding="utf-8",
    )

    # When: Source spans and their complexity values are derived.
    spans = python_source_spans(source)
    by_name = {span.name: span for span in spans}

    # Then: Each span counts only its own control-flow body.
    assert by_name["outer_function"].complexity == _CONTROL_FLOW_COMPLEXITY
    assert by_name["nested_function"].complexity == _BRANCH_COMPLEXITY
    assert by_name["asynchronous_function"].complexity == _BRANCH_COMPLEXITY
    assert by_name["NestedClass"].kind == "class"


def test_should_fire_function_budget_when_valid_csharp_control_is_expanded(
    tmp_path: Path,
) -> None:
    # Given: A valid C# function control and an expansion beyond the function budget.
    source = tmp_path / "Readable.cs"
    source.write_text(
        "internal static class Readable\n"
        "{\n"
        "    internal static int Increment(int value)\n"
        "    {\n"
        "        return value + 1;\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    control = audit_csharp_file(source, _BUDGETS)
    statements = "".join("        value += 1;\n" for _ in range(81))

    # When: The expanded function replaces the control and is audited.
    source.write_text(
        "internal static class Readable\n"
        "{\n"
        "    internal static int Increment(int value)\n"
        "    {\n"
        f"{statements}"
        "        return value;\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    mutation = audit_csharp_file(source, _BUDGETS)

    # Then: Only the function-size rule fires for the expansion.
    assert control == []
    assert {finding.rule_id for finding in mutation} == {"SOURCE_FUNCTION_SIZE"}


def test_should_fire_parameter_identity_when_csharp_theory_label_is_removed(
    tmp_path: Path,
) -> None:
    # Given: A valid labeled C# theory and its clean checker result.
    test_path = tmp_path / "ValueTests.cs"
    control = """
        using Xunit;
        internal sealed class ValueTests
        {
            [Theory]
            [InlineData(1, Label = "one")]
            public void ShouldPreserveValueWhenRowRuns(int value)
            {
                // Given: a labeled value row
                int expected = 1;
                // When: the row value is observed
                int observed = value;
                // Then: the row value matches the expectation
                Assert.Equal(expected, observed);
            }
        }
        """
    test_path.write_text(control, encoding="utf-8")
    control_findings = csharp_test_contract_findings((test_path,))

    # When: The inline-data label is removed and the checker reruns.
    test_path.write_text(control.replace(', Label = "one"', ""), encoding="utf-8")
    mutation_findings = csharp_test_contract_findings((test_path,))

    # Then: The parameter-identity rule rejects the unlabeled theory row.
    assert control_findings == ()
    assert any("TEST_PARAMETER_IDS" in finding for finding in mutation_findings)
