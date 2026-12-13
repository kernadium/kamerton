"""Behavior tests for Python source budgets and shell rejection."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_quality.csharp.audit import audit_csharp_controls, audit_csharp_file
from kamerton_quality.gate_registry import SourceBudgets
from kamerton_quality.shell_tripwire import audit_shell_execution
from kamerton_quality.source_audit.source_audit import audit_python_file
from kamerton_quality.source_audit.source_audit_lexical import (
    csharp_test_contract_findings,
    python_test_contract_findings,
)
from kamerton_quality.test_contracts.mutation_spec_test_contract import (
    CSHARP_TEST_CONTROL_SOURCE,
    CSHARP_TEST_MUTATION_SOURCES,
)

_BUDGETS = SourceBudgets(450, 80, 300, 10)


def test_should_pass_when_source_stays_inside_budgets(tmp_path: Path) -> None:
    # Given: A readable Python source file within every configured budget.
    source = tmp_path / "good.py"
    source.write_text(
        "def readable_name(value_name: int) -> int:\n    return value_name + 1\n", encoding="utf-8"
    )
    # When: The source auditor evaluates the file.
    findings = audit_python_file(source, _BUDGETS)
    # Then: The budget-compliant source produces no findings.
    assert findings == []


@pytest.mark.parametrize(
    ("control_marker", "mutation_marker"),
    (
        pytest.param("# Given: one input value", "# Given", id="bare-given"),
        pytest.param("# When: the input is observed", "# When", id="bare-when"),
        pytest.param("# Then: the observation matches", "# Then", id="bare-then"),
        pytest.param("# Given: one input value", "# Given: ...", id="punctuation-given"),
        pytest.param("# When: the input is observed", "# When: ---", id="punctuation-when"),
        pytest.param("# Then: the observation matches", "# Then: ???", id="punctuation-then"),
        pytest.param("# Given: one input value", "# Given: ___", id="underscore-given"),
    ),
)
def test_should_fire_section_rule_when_python_description_is_missing(
    tmp_path: Path, control_marker: str, mutation_marker: str
) -> None:
    # Given: a valid Python test and one bare or punctuation-only section mutation
    test_path = tmp_path / "test_control.py"
    control = (
        "def test_should_pass_when_control_runs():\n"
        "    # Given: one input value\n"
        "    value = 1\n"
        "    # When: the input is observed\n"
        "    observed = value\n"
        "    # Then: the observation matches\n"
        "    assert observed == value\n"
    )
    test_path.write_text(control, encoding="utf-8")
    control_findings = python_test_contract_findings((test_path,))

    # When: the selected description is removed and the checker reruns
    test_path.write_text(control.replace(control_marker, mutation_marker), encoding="utf-8")
    mutation_findings = python_test_contract_findings((test_path,))

    # Then: the control passes and the description defect fires exactly one section rule
    assert control_findings == ()
    assert len(mutation_findings) == 1
    assert "TEST_GIVEN_WHEN_THEN" in mutation_findings[0]


@pytest.mark.parametrize("prefix", ("def", "async def"), ids=("sync", "async"))
def test_should_audit_module_level_bdd_functions_when_pytest_collects_should_names(
    tmp_path: Path,
    prefix: str,
) -> None:
    # Given: a module-level BDD test with the same should_* spelling collected by Triton pytest
    path = tmp_path / "test_module.py"
    control = (
        f"{prefix} should_observe_the_value():\n"
        "    # Given: one source value\n"
        "    value = 1\n"
        "    # When: the source is observed\n"
        "    actual = value\n"
        "    # Then: the observation matches\n"
        "    assert actual == value\n"
    )
    path.write_text(control, encoding="utf-8")
    assert python_test_contract_findings((path,)) == ()
    # When: the Given description is removed without changing the collected function spelling
    path.write_text(control.replace("# Given: one source value", "# Given"), encoding="utf-8")
    findings = python_test_contract_findings((path,))
    # Then: the module-level real test produces exactly the section-form finding
    assert len(findings) == 1 and "TEST_GIVEN_WHEN_THEN" in findings[0]


def test_should_accept_unicode_descriptions_when_python_sections_are_scanned(
    tmp_path: Path,
) -> None:
    # Given: a Python test whose section descriptions use letters and digits from multiple scripts
    test_path = tmp_path / "test_unicode.py"
    test_path.write_text(
        "def test_should_pass_when_unicode_descriptions_exist():\n"
        "    # Given: 输入值\n"
        "    value = 1\n"
        "    # When: шаг ٢ выполняется\n"
        "    observed = value\n"
        "    # Then: résultat совпадает\n"
        "    assert observed == value\n",
        encoding="utf-8",
    )

    # When: the Python test-contract checker scans the file
    findings = python_test_contract_findings((test_path,))

    # Then: Unicode letters and digits satisfy the descriptive-label contract
    assert findings == ()


def test_should_report_rule_when_single_character_name_exists(tmp_path: Path) -> None:
    # Given: A Python source file declaring a single-character name.
    source = tmp_path / "bad.py"
    source.write_text("x = 1\n", encoding="utf-8")
    # When: The source auditor evaluates the identifier.
    findings = audit_python_file(source, _BUDGETS)
    # Then: Only the single-character identifier rule fires.
    assert {finding.rule_id for finding in findings} == {"SOURCE_SINGLE_CHARACTER_IDENTIFIER"}


def test_should_reject_shell_true_when_subprocess_is_direct(tmp_path: Path) -> None:
    # Given: Python source that invokes subprocess directly with shell execution enabled.
    source = tmp_path / "bad.py"
    source.write_text("import subprocess\nsubprocess.run([], shell=True)\n", encoding="utf-8")
    # When: The shell-execution audit scans the source.
    findings = audit_shell_execution(tmp_path, (source,))
    # Then: The forbidden Python shell rule rejects the invocation.
    assert [finding.rule_id for finding in findings] == ["SHELL_PYTHON_FORBIDDEN"]


@pytest.mark.parametrize(
    ("first_value", "second_value"),
    (
        pytest.param("1", "2", id="numeric"),
        pytest.param("true", "false", id="boolean"),
        pytest.param("true", "null", id="null"),
        pytest.param('"alpha"', '"beta"', id="string"),
        pytest.param("'a'", "'b'", id="character"),
        pytest.param('"""alpha"""', '"""beta"""', id="raw-string"),
    ),
)
def test_should_fire_duplication_when_csharp_facts_differ_only_by_literals(
    tmp_path: Path, first_value: str, second_value: str
) -> None:
    # Given: One valid C# fact and a literal-only duplicate candidate.
    test_path = tmp_path / "LiteralTests.cs"
    template = """
    [Fact]
    public void ShouldReturnCASEWhenCASECaseRuns()
    {
        // Given: one literal expected value
        object? expected = VALUE;
        // When: the same literal value is observed
        object? observed = VALUE;
        // Then: the observed value equals the expectation
        Assert.Equal(expected, observed);
    }
    """
    first = template.replace("CASE", "First").replace("VALUE", first_value)
    second = template.replace("CASE", "Second").replace("VALUE", second_value)
    test_path.write_text(first, encoding="utf-8")
    control_findings = csharp_test_contract_findings((test_path,))

    # When: The duplicate fact is added and the test-contract checker reruns.
    test_path.write_text(first + second, encoding="utf-8")
    mutation_findings = csharp_test_contract_findings((test_path,))

    # Then: The control passes and exactly one duplication finding fires.
    assert control_findings == ()
    assert sum("TEST_DUPLICATION" in finding for finding in mutation_findings) == 1


def test_should_fire_complexity_when_csharp_switch_expression_gains_arm(tmp_path: Path) -> None:
    # Given: A C# switch expression at the configured complexity limit.
    source = tmp_path / "Classifier.cs"
    control = """
    internal static class Classifier
    {
        internal static string Classify(int value)
        {
            return value switch
            {
                0 => "zero", 1 => "one", 2 => "two",
                3 => "three", 4 => "four", 5 => "five",
                6 => "six", 7 => "seven", 8 => "eight",
                _ => "other",
            };
        }
    }
    """
    source.write_text(control, encoding="utf-8")
    control_findings = audit_csharp_file(source, _BUDGETS)

    # When: One additional switch arm is introduced and audited.
    source.write_text(
        control.replace('_ => "other"', '9 => "nine", _ => "other"'), encoding="utf-8"
    )
    mutation_findings = audit_csharp_file(source, _BUDGETS)

    # Then: Only the source-complexity rule fires for the mutation.
    assert control_findings == []
    assert {finding.rule_id for finding in mutation_findings} == {"SOURCE_COMPLEXITY"}


@pytest.mark.parametrize(
    ("relative", "mutation"),
    (
        pytest.param(
            "src/dotnet/Fixture/Fixture.csproj",
            "<Project><PropertyGroup><NoWarn>CS0618</NoWarn></PropertyGroup></Project>",
            id="project-nowarn",
        ),
        pytest.param(
            "Directory.Build.props",
            "<Project><PropertyGroup><WarningsNotAsErrors>CS0618</WarningsNotAsErrors>"
            "</PropertyGroup></Project>",
            id="build-warning-exception",
        ),
        pytest.param(
            ".editorconfig",
            "[*.cs]\ndotnet_diagnostic.CA1000.severity = silent\n",
            id="diagnostic-silent",
        ),
        pytest.param(
            ".editorconfig",
            "[*.cs]\ndotnet_analyzer_diagnostic.severity = none\n",
            id="analyzer-global-none",
        ),
        pytest.param(
            ".editorconfig",
            "[*.cs]\ndotnet_analyzer_diagnostic.category-Style.severity = silent\n",
            id="analyzer-category-silent",
        ),
        pytest.param(
            "src/dotnet/Fixture/.editorconfig",
            "[*.cs]\ndotnet_analyzer_diagnostic.severity = none\n",
            id="nested-analyzer-global-none",
        ),
    ),
)
def test_should_fire_suppression_rule_when_csharp_control_disables_diagnostic(
    tmp_path: Path, relative: str, mutation: str
) -> None:
    # Given: A valid C# control file and one diagnostic-suppression mutation.
    component = Path("src/dotnet")
    (tmp_path / component).mkdir(parents=True)
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    control = (
        "[*.cs]\ndotnet_analyzer_diagnostic.severity = warning\n"
        if path.name == ".editorconfig"
        else "<Project />"
    )
    path.write_text(control, encoding="utf-8")
    control_findings = audit_csharp_controls(tmp_path, component)

    # When: The suppression is introduced and C# controls are audited again.
    path.write_text(mutation, encoding="utf-8")
    mutation_findings = audit_csharp_controls(tmp_path, component)

    # Then: Only the forbidden-suppression rule reports the mutated file.
    assert control_findings == ()
    assert [(finding.path, finding.rule_id) for finding in mutation_findings] == [
        (path, "SOURCE_SUPPRESSION_FORBIDDEN")
    ]


def test_should_accept_labeled_inline_data_when_csharp_theory_is_checked(
    tmp_path: Path,
) -> None:
    # Given: A C# theory whose inline-data row has a literal label.
    test_path = tmp_path / "ControlTests.cs"
    test_path.write_text(CSHARP_TEST_CONTROL_SOURCE, encoding="utf-8")

    # When: The C# test-contract checker audits the theory.
    findings = csharp_test_contract_findings((test_path,))

    # Then: The labeled inline-data control produces no findings.
    assert findings == ()


def test_should_fire_parameter_identity_when_csharp_inline_labels_repeat(
    tmp_path: Path,
) -> None:
    # Given: A C# theory control with two distinct inline-data labels.
    test_path = tmp_path / "ControlTests.cs"
    control = CSHARP_TEST_CONTROL_SOURCE.replace(
        '    [InlineData(1, Label = "one")]',
        '    [InlineData(1, Label = "one")]\n    [InlineData(1, Label = "two")]',
    )
    test_path.write_text(control, encoding="utf-8")
    control_findings = csharp_test_contract_findings((test_path,))

    # When: The second label is duplicated and the checker reruns.
    test_path.write_text(control.replace('Label = "two"', 'Label = "one"'), encoding="utf-8")
    mutation_findings = csharp_test_contract_findings((test_path,))

    # Then: The parameter-identity rule rejects the repeated label.
    assert control_findings == ()
    assert len(mutation_findings) == 1
    assert "TEST_PARAMETER_IDS" in mutation_findings[0]


@pytest.mark.parametrize(
    ("attributes", "member_source"),
    (
        pytest.param(
            "    [MemberData(nameof(Rows))]",
            "    public static TheoryData<int> Rows => new() { 1 };",
            id="unlabeled-member-data-only",
        ),
        pytest.param(
            '    [InlineData(1, Label = "one")]\n    [MemberData(nameof(Rows))]',
            "    public static TheoryData<int> Rows => new() { 2 };",
            id="labeled-inline-and-unlabeled-member-data",
        ),
    ),
)
def test_should_reject_unlabeled_member_data_when_csharp_theory_is_checked(
    tmp_path: Path, attributes: str, member_source: str
) -> None:
    # Given: A labeled MemberData control and an unlabeled MemberData mutation.
    test_path = tmp_path / "MemberValueTests.cs"
    control = CSHARP_TEST_CONTROL_SOURCE.replace(
        "{\n    [Theory]",
        "{\n"
        "    public static TheoryData<int> Rows =>\n"
        '        new() { new TheoryDataRow<int>(2) { Label = "two" } };\n\n'
        "    [Theory]",
    ).replace('    [InlineData(1, Label = "one")]', attributes)
    test_path.write_text(control, encoding="utf-8")
    control_findings = csharp_test_contract_findings((test_path,))

    # When: The MemberData row drops its explicit case label and the checker reruns.
    mutated = CSHARP_TEST_CONTROL_SOURCE.replace(
        "{\n    [Theory]",
        f"{{\n{member_source}\n\n    [Theory]",
    ).replace('    [InlineData(1, Label = "one")]', attributes)
    test_path.write_text(mutated, encoding="utf-8")
    findings = csharp_test_contract_findings((test_path,))

    # Then: Labeled MemberData passes and unlabeled MemberData is rejected.
    assert control_findings == ()
    assert len(findings) == 1
    assert "TEST_PARAMETER_IDS" in findings[0]


@pytest.mark.parametrize(
    "mutation_source",
    (
        pytest.param(CSHARP_TEST_MUTATION_SOURCES["TEST_GIVEN_WHEN_THEN"], id="punctuation-only"),
        pytest.param(
            CSHARP_TEST_CONTROL_SOURCE.replace(": a labeled value row", ":")
            .replace(": the row value is observed", ":")
            .replace(": the row value matches the expectation", ":"),
            id="empty",
        ),
    ),
)
def test_should_fire_section_rule_when_csharp_description_is_missing(
    tmp_path: Path, mutation_source: str
) -> None:
    # Given: A valid C# test control and one missing or bare section description.
    test_path = tmp_path / "ControlTests.cs"
    test_path.write_text(CSHARP_TEST_CONTROL_SOURCE, encoding="utf-8")
    control_findings = csharp_test_contract_findings((test_path,))

    # When: The section mutation replaces the control and the checker reruns.
    test_path.write_text(mutation_source, encoding="utf-8")
    mutation_findings = csharp_test_contract_findings((test_path,))

    # Then: The Given-When-Then contract rule rejects the description defect.
    assert control_findings == ()
    assert len(mutation_findings) == 1
    assert "TEST_GIVEN_WHEN_THEN" in mutation_findings[0]
