"""Tests for labeled and unlabeled C# MemberData and ClassData theory contracts."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_quality.source_audit.source_audit_lexical import csharp_test_contract_findings


def _theory_file(
    *,
    attributes: str,
    members: str = "",
    extra_types: str = "",
    parameters: str = "int value",
    namespace: str = "",
) -> str:
    namespace_line = f"namespace {namespace};\n\n" if namespace else ""
    body_members = f"{members}\n\n" if members else ""
    extra_section = f"{extra_types}\n\n" if extra_types else ""
    return (
        "using System.Collections;\n"
        "using System.Collections.Generic;\n"
        "using Xunit;\n\n"
        f"{namespace_line}{extra_section}internal sealed class SampleTests\n"
        f"{{\n{body_members}{attributes}\n"
        f"    public void ShouldPreserveValueWhenRowRuns({parameters})\n"
        "    {\n"
        "        // Given: a labeled theory row\n"
        "        int expected = 1;\n"
        "        // When: the row value is observed\n"
        "        int observed = value;\n"
        "        // Then: the observed value matches the expectation\n"
        "        Assert.Equal(expected, observed);\n"
        "    }\n}\n"
    )


def _theory_data_class(name: str, ctor_body: str, *, base: str = "TheoryData<int>") -> str:
    return (
        f"internal sealed class {name} : {base}\n{{\n"
        f"    public {name}()\n    {{\n{ctor_body}\n    }}\n}}"
    )


def _method_line(source: str) -> int:
    for line_number, line in enumerate(source.splitlines(), start=1):
        if "public void ShouldPreserveValueWhenRowRuns" in line:
            return line_number
    raise AssertionError("theory method declaration missing from fixture")


@pytest.mark.parametrize(
    ("attributes", "members", "parameters"),
    (
        pytest.param(
            "    [Theory]\n    [MemberData(nameof(Rows))]",
            "    public static TheoryData<int> Rows =>\n"
            '        new() { new TheoryDataRow<int>(1) { Label = "one" }, '
            'new TheoryDataRow<int>(2) { Label = "two" } };',
            "int value",
            id="property-collection-initializer",
        ),
        pytest.param(
            '    [Theory]\n    [MemberData("Rows")]',
            "    public static TheoryData<int, string> Rows => [\n"
            '        new TheoryDataRow<int, string>(1, "a") { Label = "alpha" },\n'
            '        new TheoryDataRow<int, string>(2, "{ Label = \\"decoy\\" };") '
            '{ Timeout = 500, Label = @"beta" }, ];',
            "int value, string text",
            id="collection-expression-multi-generic",
        ),
        pytest.param(
            "    [Theory, MemberData(nameof(Rows))]",
            "    public static readonly TheoryData<int> Rows = new(\n"
            '        new TheoryDataRow<int>(1) { Label = "ctor-one" }, '
            'new TheoryDataRow<int>(2) { Label = "ctor-two" });',
            "int value",
            id="readonly-field-params-ctor",
        ),
        pytest.param(
            "    [Theory]\n    [MemberData(nameof(Rows))]",
            "    public static TheoryData<int> Rows { get; } = "
            '[new TheoryDataRow<int>(1) { Label = "auto-one" }];',
            "int value",
            id="auto-property-initializer",
        ),
        pytest.param(
            "    [Theory]\n    [MemberData(nameof(Rows))]",
            "    public static TheoryData<int> Rows { get { "
            'return new() { new TheoryDataRow<int>(1) { Label = "getter-one" } }; } }',
            "int value",
            id="block-property-getter",
        ),
        pytest.param(
            "    [Theory]\n    [MemberData(nameof(Rows))]",
            "    public static IEnumerable<ITheoryDataRow> Rows() {\n"
            '        yield return new TheoryDataRow<int>(1) { Label = "yield-one" };\n'
            '        yield return new TheoryDataRow<int>(2) { Label = "yield-two" }; }',
            "int value",
            id="method-yield-return",
        ),
        pytest.param(
            "    [Theory]\n    [MemberData(nameof(Rows))]",
            "    public static TheoryData<int> Rows() {\n"
            "        TheoryData<int> rows = new();\n"
            '        rows.Add(new TheoryDataRow<int>(1) { Label = "builder-one" });\n'
            '        rows.Add(new TheoryDataRow<int>(2) { Label = "builder-two" });\n'
            "        return rows; }",
            "int value",
            id="method-local-builder",
        ),
        pytest.param(
            "    [Theory]\n    [MemberData(nameof(Rows))]",
            "    public static TheoryDataRow<int>[] Rows =>\n"
            '        [new(1) { Label = "typed-one" }, new(2) { Label = "typed-two" }];',
            "int value",
            id="explicit-theory-data-row-array-target-typed-new",
        ),
    ),
)
def test_should_accept_labeled_member_data_when_every_row_declares_a_unique_label(
    tmp_path: Path, attributes: str, members: str, parameters: str
) -> None:
    # Given: A C# theory using MemberData where every row carries a unique literal label.
    test_path = tmp_path / "MemberDataTests.cs"
    source = _theory_file(attributes=attributes, members=members, parameters=parameters)
    test_path.write_text(source, encoding="utf-8")

    # When: The C# test-contract checker audits the file.
    findings = csharp_test_contract_findings((test_path,))

    # Then: Every labeled MemberData shape passes without findings.
    assert findings == ()


@pytest.mark.parametrize(
    ("attributes", "members", "extra_types"),
    (
        pytest.param(
            "    [Theory]\n    [ClassData(typeof(SampleRows))]",
            "",
            _theory_data_class(
                "SampleRows",
                '        Add(new TheoryDataRow<int>(1) { Label = "ctor-add-one" });\n'
                '        this.Add(new TheoryDataRow<int>(2) { Label = "ctor-add-two" });',
            ),
            id="theory-data-subclass-ctor-add",
        ),
        pytest.param(
            "    [Theory]\n    [ClassData<SampleRows>]",
            "",
            "internal sealed class SampleRows() : TheoryData<int>(\n"
            '    new TheoryDataRow<int>(1) { Label = "primary-one" }, '
            'new TheoryDataRow<int>(2) { Label = "primary-two" });',
            id="generic-class-data-primary-ctor",
        ),
        pytest.param(
            "    [Theory]\n    [ClassData(typeof(EnumerableRows))]",
            "",
            "internal sealed class EnumerableRows : IEnumerable<ITheoryDataRow> {\n"
            "    public IEnumerator<ITheoryDataRow> GetEnumerator() {\n"
            '        yield return new TheoryDataRow<int>(1) { Label = "enum-one" };\n'
            '        yield return new TheoryDataRow<int>(2) { Label = "enum-two" }; }\n'
            "    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator(); }",
            id="enumerable-class-data-yield",
        ),
        pytest.param(
            "    [Theory]\n    [ClassData(typeof(NestedRows))]",
            "    private sealed class NestedRows : TheoryData<int> { public NestedRows() {\n"
            '        base.Add(new TheoryDataRow<int>(1) { Label = "nested-one" }); } }',
            "",
            id="nested-class-data",
        ),
    ),
)
def test_should_accept_labeled_class_data_when_every_row_declares_a_unique_label(
    tmp_path: Path, attributes: str, members: str, extra_types: str
) -> None:
    # Given: A C# theory using ClassData where every row carries a unique literal label.
    test_path = tmp_path / "ClassDataTests.cs"
    source = _theory_file(attributes=attributes, members=members, extra_types=extra_types)
    test_path.write_text(source, encoding="utf-8")

    # When: The C# test-contract checker audits the file.
    findings = csharp_test_contract_findings((test_path,))

    # Then: Every labeled ClassData shape passes without findings.
    assert findings == ()


def test_should_accept_cross_file_and_mixed_data_sources_when_all_labels_are_unique(
    tmp_path: Path,
) -> None:
    # Given: Shared MemberData and ClassData types in another file plus local InlineData.
    shared_path = tmp_path / "SharedRows.cs"
    shared_path.write_text(
        "using Xunit;\nnamespace Kamerton.Tests.Shared;\n"
        "internal static class SharedCases {\n"
        "    public static TheoryData<int> Extra => "
        '[new TheoryDataRow<int>(2) { Label = "shared-member" }]; }\n'
        + _theory_data_class(
            "SharedClassRows",
            '        Add(new TheoryDataRow<int>(3) { Label = "shared-class" });',
        )
        + "\n",
        encoding="utf-8",
    )
    test_path = tmp_path / "MixedTests.cs"
    test_path.write_text(
        _theory_file(
            namespace="Kamerton.Tests.Shared",
            attributes=(
                '    [Trait("Category", "Unit")]\n'
                "    [Theory]\n"
                '    [InlineData(1, Label = "inline-one")]\n'
                "    [MemberData(nameof(SharedCases.Extra), MemberType = typeof(SharedCases))]\n"
                "    [ClassData(typeof(SharedClassRows))]"
            ),
        ),
        encoding="utf-8",
    )

    # When: The checker audits both files together.
    findings = csharp_test_contract_findings((shared_path, test_path))

    # Then: Cross-file resolution succeeds and unique labels across all three sources pass.
    assert findings == ()


def test_should_accept_partial_class_member_data_when_rows_live_in_sibling_file(
    tmp_path: Path,
) -> None:
    # Given: A partial test class split across two files with labeled MemberData in the second.
    data_path = tmp_path / "PartialTests.Data.cs"
    data_path.write_text(
        "using Xunit;\nnamespace Kamerton.Tests.Partial;\n"
        "internal sealed partial class PartialTests {\n"
        "    public static TheoryData<int> Rows => "
        '[new TheoryDataRow<int>(1) { Label = "partial-one" }]; }\n',
        encoding="utf-8",
    )
    test_path = tmp_path / "PartialTests.cs"
    test_path.write_text(
        _theory_file(
            namespace="Kamerton.Tests.Partial",
            attributes="    [Theory]\n    [MemberData(nameof(Rows))]",
        ).replace(
            "internal sealed class SampleTests", "internal sealed partial class PartialTests"
        ),
        encoding="utf-8",
    )

    # When: Both partial files are audited together.
    findings = csharp_test_contract_findings((data_path, test_path))

    # Then: The labeled partial-class MemberData source passes without findings.
    assert findings == ()


def test_should_reject_ambiguous_class_data_when_two_namespaces_define_same_name(
    tmp_path: Path,
) -> None:
    # Given: Two distinct namespaces each define a ClassData type with the same simple name.
    first_path = tmp_path / "FirstRows.cs"
    first_path.write_text(
        "using Xunit;\nnamespace Kamerton.Tests.Alpha;\n"
        "internal sealed class SharedRows() : TheoryData<int>("
        'new TheoryDataRow<int>(1) { Label = "alpha" });\n',
        encoding="utf-8",
    )
    second_path = tmp_path / "SecondRows.cs"
    second_path.write_text(
        "using Xunit;\nnamespace Kamerton.Tests.Beta;\n"
        "internal sealed class SharedRows() : TheoryData<int>("
        'new TheoryDataRow<int>(2) { Label = "beta" });\n',
        encoding="utf-8",
    )
    test_path = tmp_path / "ConsumerTests.cs"
    source = _theory_file(
        namespace="Kamerton.Tests.Gamma",
        attributes="    [Theory]\n    [ClassData(typeof(SharedRows))]",
    )
    test_path.write_text(source, encoding="utf-8")

    # When: The checker audits all three files together.
    findings = csharp_test_contract_findings((first_path, second_path, test_path))

    # Then: Ambiguous cross-namespace ClassData resolution fails closed.
    assert findings == (f"{test_path}:{_method_line(source)}: TEST_PARAMETER_IDS",)


@pytest.mark.parametrize(
    ("attributes", "members", "extra_types"),
    (
        pytest.param(
            "    [Theory]\n    [MemberData(nameof(Rows))]",
            "    public static TheoryData<int> Rows => new() { 1, 2 };",
            "",
            id="raw-unlabeled-values",
        ),
        pytest.param(
            "    [Theory]\n    [MemberData(nameof(Rows))]",
            "    public static TheoryData<int> Rows => new() {\n"
            '        new TheoryDataRow<int>(1) { Label = "one" }, new TheoryDataRow<int>(2) };',
            "",
            id="mixed-labeled-and-unlabeled-row",
        ),
        pytest.param(
            "    [Theory]\n    [MemberData(nameof(Rows))]",
            "    public static TheoryData<string> Rows => new() {\n"
            '        new TheoryDataRow<string>("a") { Label = "one" }, "unlabeled-trailing" };',
            "",
            id="unlabeled-trailing-string-literal-row",
        ),
        pytest.param(
            "    [Theory]\n    [MemberData(nameof(Rows))]",
            "    public static TheoryData<int> Rows =>\n"
            '        [new TheoryDataRow<int>(1) { Label = "   " }];',
            "",
            id="whitespace-label",
        ),
        pytest.param(
            "    [Theory]\n    [MemberData(nameof(Rows))]",
            "    public static TheoryData<int> Rows => "
            '[new TheoryDataRow<int>(1) { Label = $"row-{1}" }];',
            "",
            id="interpolated-label",
        ),
        pytest.param(
            "    [Theory]\n    [MemberData(nameof(Rows))]",
            "    public static TheoryData<int> Rows => [\n"
            '        new TheoryDataRow<int>(1) { Label = "dup" }, '
            'new TheoryDataRow<int>(2) { Label = "dup" }];',
            "",
            id="duplicate-label-within-member-data",
        ),
        pytest.param(
            '    [Theory]\n    [InlineData(1, Label = "dup")]\n    [MemberData(nameof(Rows))]',
            "    public static TheoryData<int> Rows =>\n"
            '        [new TheoryDataRow<int>(2) { Label = "dup" }];',
            "",
            id="duplicate-label-across-inline-and-member-data",
        ),
        pytest.param(
            '    [Theory]\n    [MemberData(nameof(Rows), Label = "blanket")]',
            "    public static TheoryData<int> Rows => [new TheoryDataRow<int>(1)];",
            "",
            id="attribute-level-label-cannot-replace-row-labels",
        ),
        pytest.param(
            "    [Theory]\n    [MemberData(nameof(Rows))]",
            "    public static TheoryData<Payload> Rows =>\n"
            '        [new TheoryDataRow<Payload>(new Payload { Label = "spoof" })];',
            "internal sealed class Payload { public string Label { get; init; } = string.Empty; }",
            id="spoofed-label-inside-ctor-argument",
        ),
        pytest.param(
            "    [Theory]\n    [MemberData(nameof(Rows))]",
            '    public static TheoryData<Payload> Rows => [new() { Label = "spoof" }];',
            "internal sealed class Payload { public string Label { get; init; } = string.Empty; }",
            id="target-typed-new-ambiguous-in-theory-data",
        ),
        pytest.param(
            "    [Theory]\n    [MemberData(nameof(Rows))]",
            "    public static TheoryData<int> Rows => new();",
            "",
            id="empty-member-data",
        ),
        pytest.param(
            "    [Theory]\n    [MemberData(nameof(Rows))]",
            "    public static IEnumerable<ITheoryDataRow> Rows() {\n"
            "        foreach (int item in new[] { 1, 2 }) {\n"
            '            yield return new TheoryDataRow<int>(item) { Label = "loop" }; } }',
            "",
            id="loop-based-member-data-fails-closed",
        ),
        pytest.param(
            "    [Theory]\n    [MemberData(nameof(Rows), 1)]",
            "    public static TheoryData<int> Rows(int seed) =>\n"
            '        [new TheoryDataRow<int>(seed) { Label = "seeded" }];',
            "",
            id="parameterized-member-data-fails-closed",
        ),
        pytest.param(
            "    [Theory]\n    [MemberData(nameof(MissingRows))]",
            "",
            "",
            id="missing-member-data",
        ),
    ),
)
def test_should_reject_unlabeled_or_unverifiable_member_data_when_audited(
    tmp_path: Path, attributes: str, members: str, extra_types: str
) -> None:
    # Given: A C# theory with an unlabeled, duplicate, or unverifiable MemberData source.
    test_path = tmp_path / "InvalidMemberDataTests.cs"
    source = _theory_file(attributes=attributes, members=members, extra_types=extra_types)
    test_path.write_text(source, encoding="utf-8")

    # When: The C# test-contract checker audits the file.
    findings = csharp_test_contract_findings((test_path,))

    # Then: The exact theory method line fails with TEST_PARAMETER_IDS.
    assert findings == (f"{test_path}:{_method_line(source)}: TEST_PARAMETER_IDS",)


@pytest.mark.parametrize(
    ("attributes", "extra_types"),
    (
        pytest.param(
            "    [Theory]\n    [ClassData(typeof(UnlabeledRows))]",
            _theory_data_class("UnlabeledRows", "        Add(1);"),
            id="class-data-unlabeled-add",
        ),
        pytest.param(
            "    [Theory]\n    [ClassData(typeof(ObjectArrayRows))]",
            "internal sealed class ObjectArrayRows : IEnumerable<object[]> {\n"
            "    public IEnumerator<object[]> GetEnumerator() {\n"
            "        yield return new object[] { 1 }; }\n"
            "    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator(); }",
            id="class-data-object-array-enumerable",
        ),
        pytest.param(
            '    [Theory]\n    [InlineData(1, Label = "one")]\n'
            "    [ClassData(typeof(UnlabeledRows))]",
            _theory_data_class("UnlabeledRows", "        Add(new TheoryDataRow<int>(2));"),
            id="labeled-inline-cannot-mask-unlabeled-class-data",
        ),
        pytest.param(
            '    [Theory]\n    [InlineData(1, Label = "one")]\n    [CustomData]',
            "",
            id="unrecognized-attribute-on-theory-fails-closed",
        ),
        pytest.param(
            '    [Theory]\n    [InlineData(1, "Label = \\"spoof\\"")]',
            "",
            id="label-text-inside-positional-string-is-rejected",
        ),
        pytest.param(
            "    [Theory]\n    [ClassData<BadPrimaryRows>]",
            "internal sealed class BadPrimaryRows(int seed) : TheoryData<int>(\n"
            '    new TheoryDataRow<int>(seed) { Label = "seeded" });',
            id="class-data-non-empty-primary-ctor",
        ),
        pytest.param(
            "    [Theory]\n    [ClassData(typeof(MissingClassRows))]",
            "",
            id="missing-class-data-type",
        ),
    ),
)
def test_should_reject_unlabeled_class_data_and_unknown_sources_when_audited(
    tmp_path: Path, attributes: str, extra_types: str
) -> None:
    # Given: A C# theory with unlabeled ClassData, spoofed InlineData, or an unknown attribute.
    test_path = tmp_path / "InvalidClassDataTests.cs"
    source = _theory_file(attributes=attributes, extra_types=extra_types)
    test_path.write_text(source, encoding="utf-8")

    # When: The C# test-contract checker audits the file.
    findings = csharp_test_contract_findings((test_path,))

    # Then: The exact theory method line fails with TEST_PARAMETER_IDS.
    assert findings == (f"{test_path}:{_method_line(source)}: TEST_PARAMETER_IDS",)
